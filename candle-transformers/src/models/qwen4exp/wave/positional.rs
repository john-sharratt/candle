//! The QSA index of each attention layer, kept per sequence and reset, cut, spliced and injected as pages.
//!
//! The index is the indexer's own projection of hidden states, so it is carried with the sequence rather than rebuilt from K/V. Every attention layer indexes one stream, so a cut is made on all of them together or not at all. Each operation says what it refuses. What is injected is what a seal made (`seals`).

use super::*;

/// The carried per-sequence state, and what persisting it costs.
///
/// This model carries four classes outside the paged K/V, and they divide on
/// one question — **is it cheaper to store or to rebuild?**
///
/// * **GDN recurrence** — an accumulated sum with no per-token decomposition.
///   Not derivable from anything; must be stored. [`RecurrentStateStore`]
///   already exports and imports it, geometry-checked against a schedule hash,
///   and is shared with the hybrid lineage.
/// * **PLE** — a `(conv_kernel − 1) × ngram_size` row convolution history plus
///   the last `ngram_size − 1` token ids. Kilobytes: stored, in the snapshot's
///   opaque auxiliary blob.
/// * **QSA index** — `n_blocks × head_dim` keys per attention layer, which at
///   128K tokens and ratio 4 is ~16 MiB a layer and ~192 MiB a sequence. That
///   is not a per-turn snapshot. The keys are the indexer's own projection of
///   each layer's hidden states, not a function of K, so they cannot be rebuilt
///   from resident K/V: the live tail is stored in the seal's auxiliary blob
///   (`IndexCache::read_live`, restored by [`Self::restore_aux_state`]) and the injected
///   pages ahead of it come back with the projection that injects their K/V. An
///   index dropped any other way costs a re-prefill of its context.
/// * **Draft seeds** — one residual row per sequence, and only meaningful
///   inside the wave that produced it. Neither stored nor rebuilt: a resumed
///   sequence simply drafts nothing until its first wave seeds it, which costs
///   one step of speculation and no correctness.
impl Qwen4ExpBatched {
    /// Drop `seq`'s index — the slot's K/V was truncated to nothing.
    ///
    /// The pages it held stay resident until `seq` resets again or is released
    /// (see the `retired` field), so the rebuild that follows a reset finds the
    /// pieces it re-injects already placed.
    pub fn reset_positional_state(&self, seq: usize) -> Result<()> {
        let mut dropped: Vec<Arc<ResidentPage>> = Vec::new();
        if let Ok(mut map) = self.index.write() {
            if let Some(caches) = map.get_mut(&seq) {
                for c in caches.iter_mut() {
                    dropped.extend(c.reset());
                }
            }
        }
        if let Ok(mut retired) = self.retired.write() {
            retired.insert(seq, dropped);
        }
        Ok(())
    }

    /// The largest position at or before `tokens` that every one of `seq`'s
    /// index caches can be cut back to (see [`IndexCache::cut_floor`]).
    pub fn positional_cut_floor(&self, seq: usize, tokens: usize) -> Result<usize> {
        let map = self
            .index
            .read()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        Ok(map.get(&seq).map_or(tokens, |caches| {
            caches
                .iter()
                .map(|c| c.cut_floor(tokens))
                .min()
                .unwrap_or(tokens)
        }))
    }

    /// Cut `seq`'s index back to `tokens` — the slot's K/V was truncated to a
    /// piece boundary there, and what follows is about to be re-injected. The
    /// pages above the cut are retired like a reset's (see the `retired` field).
    pub fn truncate_positional_state(&self, seq: usize, tokens: usize) -> Result<()> {
        let mut dropped: Vec<Arc<ResidentPage>> = Vec::new();
        {
            let mut map = self
                .index
                .write()
                .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
            if let Some(caches) = map.get_mut(&seq) {
                for c in caches.iter_mut() {
                    dropped.extend(c.truncate_to(tokens)?);
                }
            }
        }
        if let Ok(mut retired) = self.retired.write() {
            retired.insert(seq, dropped);
        }
        Ok(())
    }

    /// Splice `seq`'s index: on every layer, replace `[from, to)` with `pieces`
    /// and move the pages after it ([`IndexCache::splice_pages`]). Every layer
    /// is asked first, so a refusal changes none of them; the pages taken out
    /// are retired with the cut's (see the `retired` field).
    ///
    /// A layer takes a piece's page where the piece has one for it and skips it
    /// where it has none, as [`Self::push_positional_state`] does; a gap moves
    /// every layer, as [`Self::push_positional_gap`] does.
    #[cfg(feature = "cuda")]
    pub fn splice_positional_state(
        &self,
        seq: usize,
        from: usize,
        to: usize,
        pieces: &[PositionalPiece],
    ) -> Result<()> {
        let cfg = &self.model.cfg;
        let want = cfg.kv_layers().total();
        let ratios = self.attention_ratios();
        // Resolved before the lock is taken, every page piece in one launch.
        let paged: Vec<(&[u8], PieceKey)> = pieces
            .iter()
            .filter_map(|p| match p {
                PositionalPiece::Page { bytes, key } => Some((&bytes[..], *key)),
                PositionalPiece::Gap(_) => None,
            })
            .collect();
        let mut placed = self.resident_pages_of(&paged, |_| true)?.into_iter();
        let resolved: Vec<Option<Vec<Option<Arc<ResidentPage>>>>> = pieces
            .iter()
            .map(|p| match p {
                PositionalPiece::Page { .. } => placed.next(),
                PositionalPiece::Gap(_) => None,
            })
            .collect();
        let mut taken: Vec<Arc<ResidentPage>> = Vec::new();
        {
            let mut map = self
                .index
                .write()
                .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
            let caches = map.entry(seq).or_default();
            if caches.is_empty() {
                for _ in 0..want {
                    caches.push(IndexCache::new(cfg.indexer.head_dim, &self.model.device)?);
                }
            }
            for c in caches.iter() {
                c.check_splice(from, to)?;
            }
            for (li, (c, &ratio)) in caches.iter_mut().zip(ratios.iter()).enumerate() {
                let layer: Vec<SplicePiece> = pieces
                    .iter()
                    .zip(&resolved)
                    .filter_map(|(piece, pages)| match (piece, pages) {
                        (PositionalPiece::Gap(tokens), _) => Some(SplicePiece::Gap(*tokens)),
                        (PositionalPiece::Page { .. }, Some(layers)) => {
                            layers.get(li).cloned().flatten().map(SplicePiece::Page)
                        }
                        (PositionalPiece::Page { .. }, None) => None,
                    })
                    .collect();
                taken.extend(c.splice_pages(from, to, layer, ratio)?);
            }
        }
        if let Ok(mut retired) = self.retired.write() {
            retired.entry(seq).or_default().extend(taken);
        }
        Ok(())
    }

    /// Close `seq`'s index on a page boundary, on every attention layer.
    ///
    /// Called at a reasoning boundary during decode, so a turn's
    /// `<think>…</think>` occupies whole pages and can be dropped exactly when
    /// the turn is projected as history. Every layer closes together — they
    /// index one stream, so a cut on some of them would leave the rest
    /// addressing different blocks for the same position.
    ///
    /// Returns the tokens the closed page covers — `0` when the tail was already
    /// empty, which is the common case and a legitimate no-op.
    #[cfg(feature = "cuda")]
    pub fn close_positional_page(&self, seq: usize) -> Result<usize> {
        let cfg = &self.model.cfg;
        let ratios = self.attention_ratios();
        let indexers = self.attention_indexers();
        let mut map = self
            .index
            .write()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        let Some(caches) = map.get_mut(&seq) else {
            return Ok(0);
        };
        // Every layer indexes the same stream, so they close the same width;
        // taken from whichever is walked last.
        let mut closed = 0usize;
        for ((c, &ratio), w) in caches.iter_mut().zip(ratios.iter()).zip(indexers.iter()) {
            if ratio == 0 {
                continue;
            }
            closed = c.close_tail_into_page(w, ratio, cfg.rms_norm_eps)?;
        }
        Ok(closed)
    }

    /// [`Self::resident_pages_of`] for one piece.
    #[cfg(feature = "cuda")]
    pub(super) fn resident_pages(
        &self,
        blob: &[u8],
        key: &PieceKey,
        wanted: impl Fn(usize) -> bool,
    ) -> Result<Vec<Option<Arc<ResidentPage>>>> {
        let mut out = self.resident_pages_of(&[(blob, *key)], wanted)?;
        Ok(out.pop().expect("one piece asked, one answered"))
    }

    /// The resident pages of each `(blob, key)` piece at the KV layers `wanted`
    /// names, one per KV layer (`None` where the layer indexes nothing or is
    /// not wanted): the ones already standing when any slot or pool still
    /// holds them, the rest decoded and placed now — every missing layer of
    /// every piece in one launch, into slots of the index tenant. A piece named
    /// twice is placed once. A piece pooled at its sampled layers and then
    /// placed in a slot shares the sampled layers' rows and places the others.
    #[cfg(feature = "cuda")]
    pub(super) fn resident_pages_of(
        &self,
        pieces: &[(&[u8], PieceKey)],
        wanted: impl Fn(usize) -> bool,
    ) -> Result<Vec<Vec<Option<Arc<ResidentPage>>>>> {
        let cfg = &self.model.cfg;
        let want = cfg.kv_layers().total();
        let ratios = self.attention_ratios();
        let mut out: Vec<Vec<Option<Arc<ResidentPage>>>> = vec![vec![None; want]; pieces.len()];
        // `(piece, layer)` to place, each `(key, layer)` once; and the
        // `(piece, layer, job)` that a repeat of a key takes from that job.
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        let mut repeats: Vec<(usize, usize, usize)> = Vec::new();
        let mut first: HashMap<(PieceKey, usize), usize> = HashMap::new();
        for (p, (_, key)) in pieces.iter().enumerate() {
            for (kv, &r) in ratios.iter().enumerate() {
                if r == 0 || !wanted(kv) {
                    continue;
                }
                if let Some(page) = self.pages.layer(key, kv) {
                    out[p][kv] = Some(page);
                } else if let Some(&j) = first.get(&(*key, kv)) {
                    repeats.push((p, kv, j));
                } else {
                    first.insert((*key, kv), jobs.len());
                    jobs.push((p, kv));
                }
            }
        }
        if jobs.is_empty() {
            return Ok(out);
        }
        let _place = span("qsa:page:decode_place");
        // Only the layers to place are decoded: a container holds every layer,
        // and the pool places the sampled few.
        let mut sections: HashMap<usize, Vec<&[u8]>> = HashMap::new();
        for &(p, _) in &jobs {
            if sections.contains_key(&p) {
                continue;
            }
            let (_, layers) = paged_index::aux_parts(pieces[p].0)?;
            if layers.len() != want {
                candle::bail!(
                    "qwen4exp: an injected piece carries {} index pages but this checkpoint \
                     has {want} KV layers — the layers it does not cover would select against \
                     an empty candidate set",
                    layers.len()
                );
            }
            sections.insert(p, layers);
        }
        // Placed from the pages' own bytes, read in place. They may be the
        // index page cache's pinned memory, which the copies read
        // asynchronously, so the stream is waited for — once, for every copy —
        // before the pieces are let go: the caller's borrow then covers them.
        let planes: Vec<(KeyPlanes<'_>, usize)> = jobs
            .iter()
            .map(|&(p, kv)| paged_index::page_planes(sections[&p][kv]))
            .collect::<Result<_>>()?;
        let placed = ResidentPage::place_planes(&planes, cfg.indexer.head_dim, &self.model.device)?;
        self.model.device.synchronize()?;
        let mut by_piece: HashMap<usize, Vec<(usize, Arc<ResidentPage>)>> = HashMap::new();
        for (&(p, kv), page) in jobs.iter().zip(placed) {
            page.placed_from(pieces[p].1);
            out[p][kv] = Some(Arc::clone(&page));
            by_piece.entry(p).or_default().push((kv, page));
        }
        for (p, placed) in &by_piece {
            self.pages.insert(pieces[*p].1, want, placed);
        }
        for (p, kv, j) in repeats {
            let (from, _) = jobs[j];
            out[p][kv] = out[from][kv].clone();
        }
        Ok(out)
    }

    /// Device bytes pushing `blob` would newly place: each attention layer's
    /// rows not already resident (the registry shares a placed page across
    /// slots and pools), in whole `PAGE_BLOCKS` slots — the chunks
    /// [`ResidentPage::place_host`] claims.
    pub fn positional_lift_bytes(&self, blob: &[u8], key: &PieceKey) -> Result<usize> {
        self.positional_lift_bytes_at(blob, key, |_| true)
    }

    /// [`Self::positional_lift_bytes`] for the KV layers `wanted` names alone.
    pub(super) fn positional_lift_bytes_at(
        &self,
        blob: &[u8],
        key: &PieceKey,
        wanted: impl Fn(usize) -> bool,
    ) -> Result<usize> {
        let ratios = self.attention_ratios();
        let missing: Vec<usize> = (0..ratios.len())
            .filter(|&kv| ratios[kv] > 0 && wanted(kv) && self.pages.layer(key, kv).is_none())
            .collect();
        if missing.is_empty() {
            return Ok(0);
        }
        let d = self.model.cfg.indexer.head_dim;
        // Sized from the sections' headers: nothing is decoded to count it.
        let (_, sections) = paged_index::aux_parts(blob)?;
        let slot = candle_nn::kv_cache::slot_stride(super::super::index_keys::key_page_bytes(d));
        let mut bytes = 0usize;
        for section in missing.iter().filter_map(|&kv| sections.get(kv)) {
            let rows = paged_index::section_rows(section)?;
            bytes += rows.div_ceil(super::super::index_keys::PAGE_BLOCKS) * slot;
        }
        Ok(bytes)
    }

    /// The tokens `blob`'s page covers at each selecting KV layer, read from
    /// its headers: how far pushing it moves each layer's index.
    pub fn positional_page_tokens(&self, blob: &[u8]) -> Result<Vec<usize>> {
        let ratios = self.attention_ratios();
        let (_, sections) = paged_index::aux_parts(blob)?;
        ratios
            .iter()
            .zip(sections)
            .filter(|(&ratio, _)| ratio > 0)
            .map(|(&ratio, section)| paged_index::section_tokens(section, ratio))
            .collect()
    }

    /// Hold each `(blob, key)`'s pages at the sampled layers in `seq`'s pool —
    /// pieces the pool admits with no K/V in the slot
    /// (`docs/hit_driven_projection.md` §7.2) — every missing page of all of
    /// them placed in one launch. Placed once per card and shared: a piece
    /// another sequence pools or places is not placed again.
    #[cfg(feature = "cuda")]
    pub fn pool_positional_states(&self, seq: usize, pages: &[(&[u8], PieceKey)]) -> Result<()> {
        let sampled = self.hit_kv.clone();
        let placed = self.resident_pages_of(pages, |kv| sampled.contains(&kv))?;
        for ((_, key), layers) in pages.iter().zip(placed) {
            self.pooled
                .hold(seq, *key, layers.into_iter().flatten().collect())?;
        }
        Ok(())
    }

    /// Let go of `seq`'s pooled pieces not in `keep`: the pool dropped them,
    /// and their rows go back to the tenant once nothing else holds them.
    pub fn retain_pooled(&self, seq: usize, keep: &[PieceKey]) -> Result<()> {
        self.pooled.retain(seq, keep)
    }

    /// The pieces `seq`'s pool holds.
    pub fn pooled_keys(&self, seq: usize) -> Vec<PieceKey> {
        self.pooled.keys(seq)
    }

    /// Install a sealed page per attention layer ahead of `seq`'s live tail.
    /// `key` is the page's [`PieceKey`], taken by the caller.
    #[cfg(feature = "cuda")]
    pub fn push_positional_state(&self, seq: usize, blob: &[u8], key: &PieceKey) -> Result<()> {
        // Resolved before the lock is taken: a placement is a launch.
        let layers = self.resident_pages(blob, key, |_| true)?;
        self.push_placed(seq, layers)
    }

    /// [`Self::push_positional_state`] for `pages` one after another, those not
    /// resident placed in one launch.
    #[cfg(feature = "cuda")]
    pub fn push_positional_states(&self, seq: usize, pages: &[(&[u8], PieceKey)]) -> Result<()> {
        for layers in self.resident_pages_of(pages, |_| true)? {
            self.push_placed(seq, layers)?;
        }
        Ok(())
    }

    /// Install one piece's resident pages, one a KV layer, ahead of `seq`'s live
    /// tail.
    #[cfg(feature = "cuda")]
    fn push_placed(&self, seq: usize, layers: Vec<Option<Arc<ResidentPage>>>) -> Result<()> {
        let cfg = &self.model.cfg;
        let want = cfg.kv_layers().total();
        let ratios = self.attention_ratios();
        let mut map = self
            .index
            .write()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        let caches = map.entry(seq).or_default();
        if caches.is_empty() {
            for _ in 0..want {
                caches.push(IndexCache::new(cfg.indexer.head_dim, &self.model.device)?);
            }
        }
        let mut pushed = 0usize;
        let mut had_open_tail = None;
        for ((c, &ratio), page) in caches.iter_mut().zip(ratios.iter()).zip(layers) {
            let Some(page) = page else { continue };
            if had_open_tail.is_none() {
                let (blocks, open) = c.seal_shape();
                had_open_tail = Some(blocks * ratio + open);
            }
            pushed = page.tokens(ratio);
            // Abutting the last placement. The base is where the scorer rotates
            // the page's rows to, so this is the one line that decides where the
            // piece's rows actually sit — and, since it is recorded rather than
            // accumulated, a preceding piece that carried no rows moves it and
            // nothing else.
            let base = c.next_base();
            c.push_page(page, base, ratio)?;
        }
        // **Only the pathological case is reported.** A page installed onto an
        // empty tail is the ordinary path and happens once per injected piece —
        // 1902 times in one startup sweep, which is noise, not evidence. A page
        // installed while the tail still holds live rows is the opposite: the
        // page lands *after* rows that chronologically precede it, so every
        // position past it resolves through the wrong block.
        if had_open_tail.is_some_and(|t| t > 0) {
            tracing::warn!(
                seq_id = seq,
                pushed,
                open_tail = had_open_tail.unwrap_or(0),
                "index: an injected page landed on a live tail — its rows sit before \
                 rows that precede them, so positions past it resolve through the wrong \
                 block"
            );
        }
        Ok(())
    }

    /// Account for injected K/V that carries no index rows, on every layer.
    ///
    /// Every layer indexes one stream, so they all move the same distance —
    /// moving some of them would leave the rest addressing different blocks for
    /// the same position, which is the divergence this exists to prevent.
    ///
    /// All this does is advance where the next page opens. It used to have to do
    /// more: positions were the running sum of the page widths, so a span that
    /// contributed none slid every later page's implied start earlier by its
    /// width, and a zero-row page had to stand in to keep the sum honest.
    /// Positions are recorded now, so an unindexed span is simply not indexed.
    ///
    /// A hole may follow tokens this sequence forwarded itself — a reserved
    /// range of the system prompt, which a prompt prefilled live crosses as it
    /// goes (`docs/placed_section_layout.md` §3.1). Those rows close into a page
    /// of their own on every selecting layer first ([`IndexCache::hole`]), so
    /// the tail opens past the hole with nothing live behind it.
    pub fn push_positional_gap(&self, seq: usize, tokens: usize) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let cfg = &self.model.cfg;
        let want = cfg.kv_layers().total();
        #[cfg(feature = "cuda")]
        let (ratios, indexers) = (self.attention_ratios(), self.attention_indexers());
        let mut map = self
            .index
            .write()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        let caches = map.entry(seq).or_default();
        if caches.is_empty() {
            for _ in 0..want {
                caches.push(IndexCache::new(cfg.indexer.head_dim, &self.model.device)?);
            }
        }
        #[cfg(feature = "cuda")]
        for ((c, &ratio), w) in caches.iter_mut().zip(ratios.iter()).zip(indexers.iter()) {
            match ratio {
                0 => c.skip_to(c.next_base() + tokens)?,
                _ => c.hole(w, ratio, cfg.rms_norm_eps, tokens)?,
            }
        }
        #[cfg(not(feature = "cuda"))]
        for c in caches.iter_mut() {
            let to = c.next_base() + tokens;
            c.skip_to(to)?;
        }
        Ok(())
    }
}
