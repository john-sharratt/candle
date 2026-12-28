//! Captures each turn's per-token signatures from the Q values on the device
//! (`docs/provenance_selection_v2.md` §9.1), and reads a live window's Q as the
//! scan's probe rows (§3.2).
//!
//! The capture kernel writes each token's part at each signed layer; a block the
//! gap converted gives the parts it saved before its convert. The parts are
//! assembled on the host with each token's id into its record. A token is
//! placed by its chunk's real-token window, so partial-chunk padding never
//! contributes. Removing a reasoning span from a record run shifts the indices
//! after it, which is safe because the only positional reader reads the user
//! span that lies before it.

use super::*;
use crate::provenance::three_phase::run::question_queries;

/// The token id a record carries when the turn's tokens and its captured
/// records do not line up: no token, rather than a wrong one.
pub(super) const UNKNOWN_TOKEN: u32 = u32::MAX;

/// Every real token's record from a scope's captured parts, in token order:
/// each block of `parts` placed by its real-token window in `layout`, the
/// `i`-th real token taking `tokens[i]` as its id — or [`UNKNOWN_TOKEN`] every
/// one, when `tokens` is not exactly as long as the run.
pub(super) fn records_of(
    parts: &ProvSigParts,
    layout: &[(u16, u16, usize)],
    tokens: &[u32],
) -> Vec<SigRecord> {
    if parts.n_tables != SIG_LAYERS {
        return Vec::new();
    }
    let chunk = candle_nn::CHUNK_SIZE;
    let mut layer_parts: Vec<[LayerPart; SIG_LAYERS]> = Vec::new();
    for (block_pos, &block_idx) in parts.block_indices.iter().enumerate() {
        let Some(&(offset, len, _cum)) = layout.get(block_idx) else {
            continue; // no metadata — its tokens cannot be placed
        };
        for t in offset as usize..(offset as usize + len as usize).min(chunk) {
            layer_parts.push(std::array::from_fn(|l| {
                let b: &[u8; SIG_PART_BYTES] = parts
                    .part(l, block_pos, t)
                    .try_into()
                    .expect("a part is SIG_PART_BYTES");
                LayerPart::from_bytes(b)
            }));
        }
    }
    let aligned = tokens.len() == layer_parts.len();
    if !aligned && !tokens.is_empty() {
        warn_misaligned_tokens(layer_parts.len(), tokens.len());
    }
    layer_parts
        .iter()
        .enumerate()
        .map(|(i, p)| assemble(p, if aligned { tokens[i] } else { UNKNOWN_TOKEN }))
        .collect()
}

/// One warning per process for a capture whose tokens do not line up with its
/// records — a property of a code path, the same every time it is taken.
fn warn_misaligned_tokens(records: usize, tokens: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            records,
            tokens,
            "signature capture: the turn's tokens do not line up with its records; \
             they are stored with no token id"
        );
    });
}

/// A turn's per-token signature run with `span` removed.
///
/// The run is 1:1 with the turn's real-token grid, so `span` is a grid range.
/// Removing it leaves the run 1:1 with the **windowed** turn — which is what a
/// projection of that turn actually injects — and shifts every index after the
/// hole.
///
/// **That shift is safe here and would not be everywhere**, so it is worth
/// saying why. Exactly one consumer indexes this run positionally:
/// `Substrate::user_sig_span`, which reads the layout's `User` segments. On a
/// dialogue turn the user body lies wholly before the assistant body, hence
/// wholly before the reasoning, so the hole is past everything it addresses. The
/// one shape with a `User` segment *after* the assistant body is a code_read
/// tool exchange, and that returns from `build_turn_layout` before the thinking
/// split — it has no `Thinking` segment, so `span` is `None` and this is never
/// called for it. The other consumer, the belief gallery, scores each signature
/// independently and reads no index at all.
///
/// A free function so the range arithmetic is testable without a scheduler.
pub(super) fn sigs_without_span<T>(sigs: Vec<T>, span: std::ops::Range<usize>) -> Vec<T> {
    let end = span.end.min(sigs.len());
    if span.start >= end {
        return sigs;
    }
    sigs.into_iter()
        .enumerate()
        .filter_map(|(i, s)| (!(span.start..end).contains(&i)).then_some(s))
        .collect()
}

impl Scheduler {
    /// Digest a sealed turn's hot K/V content — see
    /// [`SchedulerRequest::ReadTurnKvDigest`].
    ///
    /// Gathers with the SAME machinery the cold write uses
    /// ([`crate::persistence::thread::build_grid`] → per-chunk
    /// [`crate::persistence::record::ChunkPayload`]), so what is hashed is
    /// exactly what a tier migration would persist: offsets, band formats,
    /// palette maps, outer scales, and the raw arena bytes.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(super) fn handle_read_turn_kv_digest(
        &mut self,
        sequence_id: SequenceId,
        timeline: TimelineId,
        index: TurnIndex,
    ) -> Result<Option<ContentHash>, ConversationError> {
        let Some(conversation) = self.slot_conversations.get(&sequence_id) else {
            return Err(ConversationError::Channel(format!(
                "ReadTurnKvDigest: unknown sequence {sequence_id}"
            )));
        };
        let Some(sealed) = conversation.read().turn_sealed_of(timeline, index) else {
            return Ok(None);
        };
        let backings = self.session.backings();
        let grid = crate::persistence::thread::build_grid(&sealed, backings, self.model.device())
            .map_err(ConversationError::Model)?;
        let mut h = ContentHasher::new();
        for layer in 0..grid.n_layers() {
            h.update(&(layer as u32).to_le_bytes());
            for chunk in grid.layer(layer) {
                h.update(&chunk.token_count.to_le_bytes());
                h.update(&chunk.payload.offset.to_le_bytes());
                h.update(&chunk.payload.k_formats);
                h.update(&chunk.payload.v_formats);
                h.update(&chunk.payload.k_pal);
                h.update(&chunk.payload.v_pal);
                for s in &chunk.payload.k_scale {
                    h.update(&s.to_le_bytes());
                }
                for s in &chunk.payload.v_scale {
                    h.update(&s.to_le_bytes());
                }
                h.update(&chunk.payload.kv_bytes);
            }
        }
        Ok(Some(h.finish()))
    }

    /// Calls the R16 dump path for each layer and returns results in the
    /// same order as `layer_indices`.  Each element is
    /// `(layer_idx, Vec<(block_idx, k_flat, v_flat, q_flat)>)`.
    pub(super) fn handle_extract_raw_kvq(
        &self,
        seq_idx: usize,
        layer_indices: &[usize],
        block_range: Option<(usize, usize)>,
    ) -> Result<Vec<(usize, Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)>)>, ConversationError> {
        layer_indices
            .iter()
            .map(|&layer_idx| {
                let blocks = self
                    .session
                    .gather_r16_kv_for_provenance(seq_idx, layer_idx, block_range)
                    .map_err(ConversationError::Model)?;
                Ok((layer_idx, blocks))
            })
            .collect()
    }

    /// The turn's signatures over blocks `range`, one [`SigRecord`] per REAL
    /// token in token order, the `i`-th carrying `tokens[i]` — the turn's token
    /// ids, 1:1 with its K/V grid. Each chunk's real-token window `[offset,
    /// offset+len)` from [`provenance_chunk_layout`] — the exact slots
    /// attention reads — is walked, so interior partial chunks contribute only
    /// their real tokens, never their padding. A block the gap quantized
    /// contributes the parts the gap captured before its convert; a block with
    /// neither R16 Q nor saved parts contributes nothing. Empty when the model
    /// signs nothing.
    pub(super) fn gather_sigs(
        &self,
        seq_id: SequenceId,
        range: (usize, usize),
        tokens: &[u32],
    ) -> Vec<SigRecord> {
        if range.1 <= range.0 || self.session.sig_capture().is_none() {
            return Vec::new();
        }
        let seq_off = self.session.sequence_offset(seq_id.0).unwrap_or(0);
        let layout = self.session.provenance_chunk_layout(seq_id.0, seq_off);
        use std::sync::atomic::Ordering::Relaxed;
        let t_res = Instant::now();
        let resolved = self
            .session
            .resolve_provenance_sources(seq_id.0, Some(range));
        PROV_RESOLVE_US.fetch_add(t_res.elapsed().as_micros() as u64, Relaxed);
        let sources = match resolved {
            Ok(Some(s)) => s,
            Ok(None) => return Vec::new(),
            Err(e) => {
                tracing::warn!("signature capture: resolving the blocks failed: {e}");
                return Vec::new();
            }
        };
        let t_run = Instant::now();
        let parts = self.session.capture_sig_parts(&sources);
        PROV_KERNEL_US.fetch_add(t_run.elapsed().as_micros() as u64, Relaxed);
        match parts {
            Ok(parts) => {
                let t_asm = Instant::now();
                let sigs = records_of(&parts, &layout, tokens);
                PROV_ASSEMBLE_US.fetch_add(t_asm.elapsed().as_micros() as u64, Relaxed);
                PROV_CAPTURES.fetch_add(1, Relaxed);
                sigs
            }
            Err(e) => {
                tracing::warn!("signature capture: the capture failed: {e}");
                Vec::new()
            }
        }
    }

    /// A live window's probe rows over blocks `range`, one per REAL token in
    /// token order (`docs/provenance_selection_v2.md` §3.2): the Q at the
    /// signed layers as int8, read in place from a block's R16 bands while it
    /// has them, and a converted block's stored values from the parts the gap
    /// saved. Empty when the model signs nothing.
    pub(super) fn gather_probe_rows(
        &self,
        seq_id: SequenceId,
        range: (usize, usize),
    ) -> Vec<ProbeRows> {
        let Some(params) = self.sig_params.as_ref() else {
            return Vec::new();
        };
        let Device::Cuda(dev) = self.model.device() else {
            return Vec::new();
        };
        if range.1 <= range.0 {
            return Vec::new();
        }
        let seq_off = self.session.sequence_offset(seq_id.0).unwrap_or(0);
        let layout = self.session.provenance_chunk_layout(seq_id.0, seq_off);
        let sources = match self
            .session
            .resolve_provenance_sources(seq_id.0, Some(range))
        {
            Ok(Some(s)) => s,
            _ => return Vec::new(),
        };
        // Blocks whose Q every signed layer still holds are read live; the
        // rest go through their records.
        let n_blocks = sources.blocks.len();
        let live: Vec<bool> = (0..n_blocks)
            .map(|b| {
                sources
                    .layers
                    .iter()
                    .all(|l| matches!(l[b], ProvSource::Q(_)))
            })
            .collect();
        let live_blocks: Vec<usize> = (0..n_blocks).filter(|&b| live[b]).collect();
        let mut jobs = Vec::new();
        let mut job_block = Vec::new();
        for (pos, &b) in live_blocks.iter().enumerate() {
            for (l, layer) in sources.layers.iter().enumerate() {
                if let ProvSource::Q(ptrs) = &layer[b] {
                    jobs.push(CaptureJob {
                        layer: l,
                        q_ptrs: ptrs.clone(),
                    });
                    job_block.push(pos);
                }
            }
        }
        let live_rows = match probe_rows_of(
            dev,
            params,
            &jobs,
            &job_block,
            live_blocks.len(),
            ProbeValue::Q,
        ) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!("probe rows: reading the live Q failed: {e}");
                return Vec::new();
            }
        };
        let stored = if live.iter().all(|&l| l) {
            None
        } else {
            match self.session.capture_sig_parts(&sources) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!("probe rows: capturing the converted blocks failed: {e}");
                    return Vec::new();
                }
            }
        };
        let chunk = candle_nn::CHUNK_SIZE;
        let mut out = Vec::new();
        let mut live_pos = 0usize;
        for (b, &block_idx) in sources.blocks.iter().enumerate() {
            let Some(&(offset, len, _)) = layout.get(block_idx) else {
                if live[b] {
                    live_pos += 1;
                }
                continue;
            };
            let window = offset as usize..(offset as usize + len as usize).min(chunk);
            if live[b] {
                for t in window {
                    out.push(live_rows[live_pos * chunk + t].clone());
                }
                live_pos += 1;
            } else if let Some(parts) = &stored {
                for t in window {
                    let layer_parts: [LayerPart; SIG_LAYERS] = std::array::from_fn(|l| {
                        let bytes: &[u8; SIG_PART_BYTES] = parts
                            .part(l, b, t)
                            .try_into()
                            .expect("a part is SIG_PART_BYTES");
                        LayerPart::from_bytes(bytes)
                    });
                    out.push(stored_rows(params, &assemble(&layer_parts, UNKNOWN_TOKEN)));
                }
            }
        }
        out
    }

    /// Every real token's raw R16 Q and K over blocks `range`, one band each a
    /// token laid `[layer][kv head][dim]` over the first `n_layers` layers, in
    /// token order. A token is placed by its chunk's real-token window
    /// ([`provenance_chunk_layout`]), so partial-chunk padding contributes
    /// nothing; a block missing from any layer's gather contributes nothing.
    /// Empty when the blocks hold no R16.
    fn raw_bands(
        &self,
        seq_id: SequenceId,
        range: (usize, usize),
        n_layers: usize,
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let n_kv_head = self.session.n_kv_head();
        let head_dim = self.session.head_dim();
        let seq_off = self.session.sequence_offset(seq_id.0).unwrap_or(0);
        let layout = self.session.provenance_chunk_layout(seq_id.0, seq_off);
        let layers: Vec<usize> = (0..n_layers).collect();
        let dump =
            match self
                .session
                .gather_r16_kv_provenance_layers(seq_id.0, &layers, Some(range))
            {
                Ok(d) if !d.is_empty() && !d[0].is_empty() => d,
                _ => return Vec::new(),
            };
        let chunk = candle_nn::CHUNK_SIZE;
        let band_len = n_layers * n_kv_head * head_dim;
        let n_blocks = dump[0].len();
        let mut out = Vec::with_capacity(n_blocks * chunk);
        for bi in 0..n_blocks {
            // Absolute chunk index of this gathered block → its real-token window.
            let block_idx = dump[0][bi].0;
            let Some(&(offset, len, _cum)) = layout.get(block_idx) else {
                continue; // no metadata for this chunk — skip (cannot place its tokens)
            };
            let offset = offset as usize;
            for j in 0..len as usize {
                let t = offset + j; // physical slot of real token j
                if t >= chunk {
                    break;
                }
                let mut q = Vec::with_capacity(band_len);
                let mut k = Vec::with_capacity(band_len);
                let mut ok = true;
                for layer in &dump {
                    if bi >= layer.len() {
                        ok = false;
                        break;
                    }
                    // K and Q share the R16 dump's `[head][palette][token][sub]`
                    // layout, so one de-interleave reads either.
                    let (_, k_flat, _, q_flat) = &layer[bi];
                    for h in 0..n_kv_head {
                        q.extend_from_slice(&extract_q_vector_r16(
                            q_flat, t, h, n_kv_head, head_dim, chunk,
                        ));
                        k.extend_from_slice(&extract_q_vector_r16(
                            k_flat, t, h, n_kv_head, head_dim, chunk,
                        ));
                    }
                }
                if ok && q.len() == band_len && k.len() == band_len {
                    out.push((q, k));
                }
            }
        }
        out
    }

    /// The index queries `seq` kept of the question of `n` tokens that ends
    /// `after` tokens before the newest it has read ([`question_queries`]): none
    /// for a slot nothing is counted for, or one read too shallow for the model
    /// to select in, whose question phase 3 then orders by phase 2's score.
    pub(super) fn gather_index_queries(
        &self,
        seq: SequenceId,
        n: usize,
        after: usize,
    ) -> Vec<LayerQueries> {
        match self.model.index_queries(seq.0) {
            Ok(kept) => {
                let queries = question_queries(&kept, n, after);
                if queries.is_empty() {
                    let held = kept
                        .first()
                        .and_then(|k| Some((k.positions.first()?, k.positions.last()?)));
                    tracing::warn!(
                        seq = seq.0,
                        layers = kept.len(),
                        ?held,
                        n,
                        after,
                        "no index queries of the question were kept: phase 3 does not read for it"
                    );
                }
                queries
            }
            Err(e) => {
                tracing::error!(seq = seq.0, error = %e, "a question's index queries were not read");
                Vec::new()
            }
        }
    }

    /// The real tokens `seq_id` holds from block `from` on.
    pub(super) fn tokens_from_block(&self, seq_id: SequenceId, from: usize) -> usize {
        let offset = self.session.sequence_offset(seq_id.0).unwrap_or(0);
        self.session
            .provenance_chunk_layout(seq_id.0, offset)
            .iter()
            .skip(from)
            .map(|&(_, len, _)| len as usize)
            .sum()
    }

    /// An ephemeral probe turn's raw Q and K over blocks `range`: every real
    /// token's R16 Q and K at every capture layer ([`ProbeBand`]s). `None`
    /// when the blocks hold no R16 to read them from.
    pub(super) fn gather_probe_qk(
        &self,
        seq_id: SequenceId,
        range: (usize, usize),
    ) -> Option<(ProbeBand, ProbeBand)> {
        let layers = self.prov_capture_layers.min(self.session.num_layers());
        let bands = self.raw_bands(seq_id, range, layers);
        if bands.is_empty() {
            return None;
        }
        let band = |values: Vec<f32>| ProbeBand {
            layers,
            n_kv_head: self.session.n_kv_head(),
            head_dim: self.session.head_dim(),
            values,
        };
        let (q, k): (Vec<Vec<f32>>, Vec<Vec<f32>>) = bands.into_iter().unzip();
        Some((band(q.concat()), band(k.concat())))
    }
}
