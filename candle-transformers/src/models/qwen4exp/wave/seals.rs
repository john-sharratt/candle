//! Seals of the QSA index: a section's page, a turn's pages, and the rows of a span.
//!
//! A sealed piece is self-contained: it ends on a block boundary, its last block short
//! where its tokens end inside one, and it keeps its own block widths, which lets it be
//! placed at any offset in any conversation. The scorer carries each page's widths and so
//! can express a short block, where a block pooled across two pieces is not correctable
//! at all.
//!
//! **Every seal launches first and waits once.** The short blocks of every layer and the
//! reads of every layer's pages are queued together ([`HostReads`]), for as many
//! sequences as are sealed together, and the records are put together from the landed
//! bytes. A wait per layer and page is a wait for the stream each, on the scheduler's
//! thread, at the end of every turn.
//!
//! The index lock is held from the first read named to the last byte landed, so no
//! compaction and no other holder moves a page while a copy out of it is queued.

use super::*;

use crate::models::qwen4exp::host_reads::HostReads;
use crate::models::qwen4exp::seal_read::{LayerRead, ShortBlocks};

/// Where the record of one piece of a turn's span comes from.
enum PieceRead {
    /// A record this model made before, still kept (`seal_memo`).
    Kept(Vec<u8>),
    /// Read off the card, a layer at a time.
    Read {
        layers: Vec<LayerRead>,
        /// Whether it is a closed page, whose record the memo keeps.
        closed: bool,
    },
}

/// The record of `layers`, from the landed bytes.
fn record(layers: &[LayerRead], landed: &[u8]) -> Result<Vec<u8>> {
    let pages: Vec<SealedIndex> = layers.iter().map(|l| l.sealed(landed)).collect();
    paged_index::encode_aux(&[], &pages)
}

/// The one answer of a seal asked for one sequence.
fn only<T>(mut answers: Vec<Result<T>>) -> Result<T> {
    answers.pop().expect("one sequence asked, one answered")
}

impl Qwen4ExpBatched {
    /// [`Self::seal_positional_states`] for one sequence.
    pub fn seal_positional_state(&self, seq: usize) -> Result<Option<Vec<u8>>> {
        only(self.seal_positional_states(&[seq])?)
    }

    /// Close each of `seqs`' index on a block boundary and hand back its page, every
    /// layer of every sequence behind one wait.
    ///
    /// The flush is what makes the piece self-contained: a section's tokens do
    /// not end on a block boundary, so `T mod ratio` rows sit carried, and a
    /// page without them would leave those tokens indexed by a block the *next*
    /// section completes. The flushed block summarises fewer than `ratio`
    /// tokens and is deliberately not what a continuous run would have produced
    /// for that span.
    pub fn seal_positional_states(&self, seqs: &[usize]) -> Result<Vec<Result<Option<Vec<u8>>>>> {
        let mut map = self
            .index
            .write()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        let mut reads = HostReads::default();
        let mut named = Vec::with_capacity(seqs.len());
        for &seq in seqs {
            let live_slots = map.len();
            named.push(match map.get_mut(&seq) {
                Some(caches) => self.close_and_read(caches, &mut reads).map(Some),
                None => {
                    // Named, not silent. A slot with no index caches at seal time seals
                    // a piece with no page, and the caller has no way to tell that from
                    // "this model keeps no per-position state" — which is the confusion
                    // that let an unindexed system prompt through.
                    tracing::warn!(
                        seq,
                        live_slots,
                        "qsa seal: slot has no index caches, so this piece seals with no page — \
                         nothing ever appended to it, or its state was reset since",
                    );
                    Ok(None)
                }
            });
        }
        let landed = reads.land()?;
        Ok(named
            .into_iter()
            .map(|layers| {
                layers?
                    .map(|layers| record(&layers, &landed))
                    .transpose()
            })
            .collect())
    }

    /// Flush every layer of `caches` in place and name what it then holds.
    fn close_and_read(
        &self,
        caches: &mut [IndexCache],
        reads: &mut HostReads,
    ) -> Result<Vec<LayerRead>> {
        let eps = self.model.cfg.rms_norm_eps;
        let ratios = self.attention_ratios();
        let indexers = self.attention_indexers();
        caches
            .iter_mut()
            .zip(ratios.iter())
            .zip(indexers.iter())
            .map(|((c, &ratio), w)| {
                if ratio == 0 {
                    return c.read_live(1, reads);
                }
                // Sealing is not a forward: no phase is open to carve from. The
                // flush consumes the carried rows, so the page IS the whole piece
                // and there is no open block to carry with it.
                let cells = c.flush_open_block(w, eps)?;
                c.read_live(cells.unwrap_or(ratio), reads)
            })
            .collect()
    }

    /// Name the live tail of every layer of `caches` as a seal closes it, leaving the
    /// caches as they are: the sequence goes on decoding.
    fn read_tail(
        &self,
        caches: &[IndexCache],
        shorts: &mut ShortBlocks,
        reads: &mut HostReads,
    ) -> Result<Vec<LayerRead>> {
        let eps = self.model.cfg.rms_norm_eps;
        let ratios = self.attention_ratios();
        let indexers = self.attention_indexers();
        caches
            .iter()
            .zip(ratios.iter())
            .zip(indexers.iter())
            .map(|((c, &ratio), w)| match ratio {
                0 => c.read_live(1, reads),
                _ => c.read_closed(w, ratio, eps, shorts, reads),
            })
            .collect()
    }

    /// The page covering `seq`'s tokens from `start_pos` onward.
    ///
    /// **Taken beside the live state, because this slot keeps decoding.** A section is
    /// ingested on a throwaway slot, so closing its cache in place costs
    /// nothing; a conversation turn is sealed on the slot that produced it and
    /// the flush would leave the live cache with a short block mid-sequence,
    /// which every later position would then be addressed through
    /// ([`IndexCache::read_closed`]).
    ///
    /// `start_pos` is where the turn's own K/V begins. Rows below it belong to
    /// what the projection injected ahead of this turn and are already pages of
    /// their own; carrying them again would place the same block at two
    /// positions.
    pub fn seal_positional_range(&self, seq: usize, start_pos: usize) -> Result<Option<Vec<u8>>> {
        let ratios = self.attention_ratios();
        let map = self
            .index
            .read()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        let Some(caches) = map.get(&seq) else {
            return Ok(None);
        };
        let mut reads = HostReads::default();
        let layers = self.read_tail(caches, &mut ShortBlocks::default(), &mut reads)?;
        // **Two row spaces, and they are not the same one.**
        // `candidates_at` counts blocks over the WHOLE sequence — the
        // injected pages ahead of this turn and the live tail together —
        // while the tail's rows are the tail alone. Subtracting the page span
        // converts the global block index into an offset into the tail,
        // which is where a turn's own rows live. Without it the offset
        // overshoots by exactly the number of rows the projection injected,
        // and the narrow is refused.
        //
        // Saturating below the pages; refused above the tail. A `start_pos`
        // that lands inside the injected pages has no offset in tail row
        // space, and silently clamping it would hand back a page describing
        // a different span than the caller asked for — rows for the wrong
        // positions, which selects fluently against the wrong context. Said
        // plainly here instead, naming the sequence and the span.
        let mut firsts = Vec::with_capacity(layers.len());
        for ((c, &ratio), layer) in caches.iter().zip(ratios.iter()).zip(&layers) {
            let first = match (ratio, start_pos) {
                (0, _) | (_, 0) => 0,
                _ => c
                    .candidates_at(start_pos - 1, ratio)
                    .saturating_sub(c.page_row_span()),
            };
            let n = layer.keys.n_rows();
            if first > n {
                candle::bail!(
                    "qsa seal: seq {seq} asked for the rows from position {start_pos}, which \
                     is row {first} of a {n}-row live tail — the span starts inside the \
                     injected pages, whose rows this cannot return. Seal the span from the \
                     sequence that forwarded it, where it is the tail."
                );
            }
            firsts.push(first);
        }
        let landed = reads.land()?;
        let pages: Vec<SealedIndex> = layers
            .iter()
            .zip(firsts)
            .map(|(layer, first)| {
                let mut sealed = layer.sealed(&landed);
                if first > 0 {
                    sealed.keys = sealed.keys.from_row(first);
                }
                sealed
            })
            .collect();
        Ok(Some(paged_index::encode_aux(&[], &pages)?))
    }

    /// [`Self::seal_positional_tail_spans`] for one span.
    pub fn seal_positional_tail_span(
        &self,
        seq: usize,
        tokens: usize,
    ) -> Result<Vec<(usize, Vec<u8>)>> {
        only(self.seal_positional_tail_spans(&[(seq, tokens)])?)
    }

    /// Seal the rows for the last `tokens` tokens of each `(seq, tokens)`, wherever they
    /// live, every layer of every page of every sequence behind one wait.
    ///
    /// **Why this is not [`Self::seal_positional_range`].** That one returns
    /// live-tail rows only, which is right for a span the sequence forwarded
    /// and still holds. A turn's rows do not stay there: a reprojection
    /// re-injects the turn's user half from cache and pushes it as a *page*, so
    /// after one reprojection the turn is split — its opening tokens sit in a
    /// page and only its decoded tail sits in the live rows. Sealing the tail
    /// alone then drops exactly the user's message, and the model decodes a
    /// turn whose question it cannot attend to; measured, it invents a
    /// different question and answers that instead.
    ///
    /// Returns one blob per source page in ascending order, with the live tail
    /// last. They are pushed in that order, which preserves each piece's own
    /// ragged width — merging them into one page would re-pool rows across
    /// boundaries the pieces ended at.
    ///
    /// Each blob carries the tokens it covers. The caller cannot read a page — the bytes
    /// are this model's — so the width is the only handle it has on where a page sits in
    /// the span, and it needs one: the projection drops the pages covering a turn's
    /// reasoning, and the page COUNT is not stable (a mid-decode reprojection closes an
    /// extra one). Position is.
    pub fn seal_positional_tail_spans(
        &self,
        spans: &[(usize, usize)],
    ) -> Result<Vec<Result<Vec<(usize, Vec<u8>)>>>> {
        let map = self
            .index
            .read()
            .map_err(|_| candle::Error::Msg("qwen4exp: index lock poisoned".into()))?;
        let mut reads = HostReads::default();
        let mut shorts = ShortBlocks::default();
        let named: Vec<Result<Vec<(usize, PieceRead)>>> = spans
            .iter()
            .map(|&(seq, tokens)| match map.get(&seq) {
                Some(caches) if tokens > 0 => {
                    self.read_tail_span(seq, caches, tokens, &mut shorts, &mut reads)
                }
                _ => Ok(Vec::new()),
            })
            .collect();
        let landed = reads.land()?;
        Ok(named
            .into_iter()
            .map(|pieces| {
                pieces?
                    .into_iter()
                    .map(|(width, piece)| Ok((width, self.piece_record(piece, &landed)?)))
                    .collect()
            })
            .collect())
    }

    /// One piece's record, a closed page's kept for the next seal of it.
    ///
    /// A live tail's is not: it is made another way than a closed page's, so the page it
    /// is placed as is read back once, by the next seal, whose record is kept.
    fn piece_record(&self, piece: PieceRead, landed: &[u8]) -> Result<Vec<u8>> {
        match piece {
            PieceRead::Kept(made) => Ok(made),
            PieceRead::Read { layers, closed } => {
                let made = record(&layers, landed)?;
                if closed {
                    self.seal_memo.put(&made);
                }
                Ok(made)
            }
        }
    }

    /// Name the pieces covering the last `tokens` tokens of `seq`, whose index is
    /// `caches`: whole trailing pages, then the live tail.
    fn read_tail_span(
        &self,
        seq: usize,
        caches: &[IndexCache],
        tokens: usize,
        shorts: &mut ShortBlocks,
        reads: &mut HostReads,
    ) -> Result<Vec<(usize, PieceRead)>> {
        let ratios = self.attention_ratios();
        // The page structure is the same on every layer — they index one stream
        // — so the walk is decided once, on the first live cache.
        let Some((probe, &probe_ratio)) = caches.iter().zip(ratios.iter()).find(|(_, r)| **r > 0)
        else {
            return Ok(Vec::new());
        };
        let (blocks, open) = probe.seal_shape();
        let tail_tokens = blocks * probe_ratio + open;
        // Whole trailing pages, until the span is covered — but never a page
        // that would reach back past the span's own start. The decision is
        // [`paged_index::tail_span_pages`], a free function so the boundary
        // arithmetic is pinned by unit tests rather than by a live daemon; see
        // its notes for the regression that shaped it.
        let widths: Vec<usize> = (0..probe.page_count())
            .map(|i| probe.page_at(i).map_or(0, |(_, w)| w))
            .collect();
        let (first_page, covered) = paged_index::tail_span_pages(&widths, tail_tokens, tokens);
        if covered != tokens {
            // **This is an alarm, not a mode.** The walk's refusal of an
            // over-wide page is a backstop: a unit's rows begin on a page
            // boundary because the scheduler closes one when the unit's K/V
            // anchor is taken (`Scheduler::begin_unit`), so reaching here means
            // some path opened a unit without passing that boundary. The
            // shortfall is the width of what this turn shares a page with.
            //
            // The AVAILABLE page widths, not just the taken ones, and the width
            // of the page the walk stopped at. Without those two the caller can
            // see only that the span does not line up, which is the question
            // rather than the answer: the refused page's width is what names the
            // piece this turn's rows share a page with.
            let refused = first_page.checked_sub(1).map(|i| widths[i]);
            tracing::warn!(
                seq,
                tokens,
                covered,
                tail_tokens,
                first_page,
                refused_page_width = ?refused,
                all_page_widths = ?widths,
                "qsa seal: a turn's pages cover {} token(s) {} the turn — its rows do not \
                 begin on a page boundary, so a unit began without one being closed",
                covered.abs_diff(tokens),
                if covered > tokens {
                    "more than"
                } else {
                    "less than"
                },
            );
        }

        let mut pieces: Vec<(usize, PieceRead)> = Vec::new();
        for pi in first_page..probe.page_count() {
            // Two descriptions of the same page travel together from here: the
            // width, which the caller uses to place the page in the span, and
            // the rows the blob carries, which only this model can read. They
            // are the one thing nothing downstream can cross-check — so they are
            // checked here, where both are in hand.
            let mut width: Option<usize> = None;
            let mut pages = Vec::with_capacity(caches.len());
            for c in caches.iter() {
                let (p, w) = c
                    .page_at(pi)
                    .ok_or_else(|| candle::Error::Msg(format!("qsa seal: page {pi} vanished")))?;
                // Every layer indexes one stream, so a page spans the same
                // tokens on all of them. A layer that disagrees would ship rows
                // for a different span than the width the caller places them by,
                // and the projection would window out the wrong tokens on that
                // layer alone — visible only as degraded retrieval.
                match width {
                    None => width = Some(w),
                    Some(first) if first != w => candle::bail!(
                        "qsa seal: page {pi} is {first} token(s) wide on the first layer and {w} \
                         on another — the layers have diverged and the seal cannot say which \
                         span this page covers"
                    ),
                    Some(_) => {}
                }
                pages.push(p);
            }
            let width = width.unwrap_or(0);
            // A page every layer of which was placed from one record a seal
            // made is that record: its rows are the record's and never change,
            // and a seal reads them back to exactly those bytes.
            let source = pages.first().and_then(|p| p.source());
            let kept = source
                .filter(|k| pages.iter().all(|p| p.source() == Some(*k)))
                .and_then(|k| self.seal_memo.get(k));
            if let Some(record) = kept {
                pieces.push((width, PieceRead::Kept(record.to_vec())));
                continue;
            }
            // A closed page's rows are un-rotated and immutable, so the
            // record is the page's rows as they stand. A page is already
            // closed; only the live tail carries an open block.
            let layers = pages
                .iter()
                .map(|p| {
                    Ok(LayerRead {
                        keys: p.read_rows(reads)?,
                        last_cells: p.last_cells(),
                        open: Default::default(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let closed = true;
            pieces.push((width, PieceRead::Read { layers, closed }));
        }

        if tail_tokens > 0 {
            let layers = self.read_tail(caches, shorts, reads)?;
            let closed = false;
            pieces.push((tail_tokens, PieceRead::Read { layers, closed }));
        }
        Ok(pieces)
    }
}
