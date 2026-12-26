//! Knots and twigs read live inside their sections (`docs/knots_and_twigs.md`).
//!
//! One run holds the prompt, then the range as it stands on the slot: each
//! section's stored rows, and in the places of its anchors rows computed there
//! and then, over everything laid ahead of them. So an anchor attends to the
//! sealed bodies ahead of it and to the live anchors among them, as a prefill of
//! the whole range would have it, and only the anchors are computed.
//!
//! What is laid and what is read is the measurement's to choose
//! ([`AnchorRead`]). Each anchor is a pass of its own and the range is read whole
//! whenever a section enters, which a measurement can wait for and a
//! conversation cannot.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use candle_nn::kv_cache::SealedSequence;
use candle_transformers::models::piece_key::PieceKey;

use super::super::*;
use super::anchor_spans::{fences, live_chunks};
use super::build::{sealed_of, HeadFrom, HeadRoot, Placed, Unmade};
use super::overlay::{cut, headed};
use super::prefill::Made;
use super::store::PlacedHeads;

/// Which sections' headers are read live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Knots {
    /// The header of the section that leads each file in the range.
    File,
    /// Every section's.
    Section,
}

/// What is read live of a range, and over what.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnchorRead {
    pub knots: Knots,
    /// The fences of the parts, those of at least this many tokens; none of
    /// them when absent.
    pub twigs: Option<u16>,
    /// The stored rows between the anchors stand ahead of the next one.
    pub bodies: bool,
}

/// One section on the run: its stored rows, its tokens, its index page and the
/// chunks computed live.
struct Laid {
    stored: Arc<Vec<SealedSequence>>,
    ids: Arc<Vec<u32>>,
    page: Vec<u8>,
    live: Vec<Range<usize>>,
}

impl Laid {
    /// The tokens before chunk `chunk`.
    fn token_at(&self, chunk: usize) -> usize {
        self.stored.first().map_or(0, |s| {
            s.chunks[..chunk]
                .iter()
                .map(|c| usize::from(c.token_count))
                .sum()
        })
    }

    fn tokens_of(&self, chunks: &Range<usize>) -> Range<usize> {
        self.token_at(chunks.start)..self.token_at(chunks.end)
    }

    fn chunks(&self) -> usize {
        self.stored.first().map_or(0, |s| s.chunks.len())
    }
}

impl Scheduler {
    /// Read the anchors of `placed`, a whole range in order, as `read` has them
    /// and name each section's rows in `heads`; how many passes it took. A
    /// section whose rows are held is laid under them.
    pub(super) fn read_anchored(
        &mut self,
        conversation: &Conversation,
        root: &HeadRoot,
        read: AnchorRead,
        placed: &[Placed],
        heads: &mut PlacedHeads,
    ) -> Result<usize, Unmade> {
        let ids: Vec<SectionId> = placed.iter().map(|p| p.id).collect();
        self.bring_hot(conversation, &ids)?;
        let mut run = self.new_run(conversation, root)?;
        let mut led: HashSet<Arc<str>> = HashSet::new();
        let mut passes = 0;
        let outcome = placed.iter().try_for_each(|p| {
            let knot = match read.knots {
                Knots::Section => true,
                Knots::File => led.insert(Arc::clone(&p.path)),
            };
            let laid = self.laid(conversation, p, knot, read)?;
            if laid.live.is_empty() {
                run.chain.read(p.stream, None);
                return match read.bodies {
                    true => self.lay(run.seq, &laid, &laid.stored, 0..laid.chunks()),
                    false => Ok(()),
                };
            }
            let key = run.chain.read(p.stream, p.held);
            if !self.section_heads.holds(key) {
                let made = self.compute(run.seq, root, read, &laid)?;
                passes += laid.live.len();
                let at: Vec<usize> = laid.live.iter().flat_map(|r| r.clone()).collect();
                self.keep_heads(
                    root.level,
                    vec![Made {
                        key,
                        rows: made,
                        at,
                    }],
                )?;
            } else {
                let over = self
                    .section_heads
                    .over(key, &laid.stored)
                    .map_err(|e| Unmade::Fault(ConversationError::Channel(e)))?;
                match read.bodies {
                    true => self.lay(run.seq, &laid, &over, 0..laid.chunks())?,
                    false => {
                        for part in laid.live.clone() {
                            self.lay(run.seq, &laid, &over, part)?;
                        }
                    }
                }
            }
            heads.insert(p.id, key);
            Ok(())
        });
        self.release_runs(Some(run));
        outcome.map(|()| passes)
    }

    /// Section `p` as the run lays it, its header live when it is a `knot`.
    fn laid(
        &self,
        conversation: &Conversation,
        p: &Placed,
        knot: bool,
        read: AnchorRead,
    ) -> Result<Laid, Unmade> {
        let fail = |why: &str| {
            Unmade::Fault(ConversationError::Channel(format!(
                "section {} {why}",
                p.id.raw()
            )))
        };
        let stored = sealed_of(conversation, p.id)?;
        let ids = conversation.read().section_tokens_of(p.id);
        let widths: Vec<usize> = stored
            .first()
            .ok_or_else(|| fail("has no K/V"))?
            .chunks
            .iter()
            .map(|c| usize::from(c.token_count))
            .collect();
        let mut spans: Vec<Range<usize>> = Vec::new();
        if knot && p.head > 0 {
            spans.push(0..p.head);
        }
        if let Some(least) = read.twigs {
            let words: Vec<String> = ids
                .iter()
                .map(|&t| self.tokenizer.id_to_token(t).unwrap_or_default())
                .collect();
            spans.extend(fences(&words, usize::from(least)));
        }
        let page = self
            .section_positional
            .get(p.stream)
            .ok_or_else(|| fail("has no index page"))?
            .bytes()
            .to_vec();
        Ok(Laid {
            live: live_chunks(&widths, &spans, CHUNK_SIZE),
            stored,
            ids,
            page,
        })
    }

    /// Lay chunks `chunks` of `rows` — section `laid`'s, every layer — at the
    /// run's end, with the part of its index page that covers them.
    fn lay(
        &mut self,
        seq: SequenceId,
        laid: &Laid,
        rows: &[SealedSequence],
        chunks: Range<usize>,
    ) -> Result<(), Unmade> {
        if chunks.is_empty() {
            return Ok(());
        }
        self.session.trim_empty_tail_chunks(seq.0)?;
        self.session.seal_writer_boundary(seq.0)?;
        // What was computed last is the index's live tail; a page goes on top of
        // pages.
        self.model.close_positional_page(seq.0)?;
        let part: Vec<SealedSequence> = rows.iter().map(|s| cut(s, chunks.clone())).collect();
        self.session.inject_sealed_at_tail(seq.0, &part)?;
        let page = self
            .model
            .positional_page_part(&laid.page, laid.tokens_of(&chunks))?;
        self.model
            .push_positional_state(seq.0, &page, &PieceKey::of(&page))?;
        Ok(())
    }

    /// Lay section `laid` with each of its live runs computed in its place, and
    /// answer their rows on the head's layers, one run after another.
    fn compute(
        &mut self,
        seq: SequenceId,
        root: &HeadRoot,
        read: AnchorRead,
        laid: &Laid,
    ) -> Result<Vec<SealedSequence>, Unmade> {
        let (kv_layers, _) = self.head_layers();
        let mut rows: Vec<Vec<SealedSequence>> = Vec::with_capacity(laid.live.len());
        let mut at = 0;
        for live in &laid.live {
            if read.bodies {
                self.lay(seq, laid, &laid.stored, at..live.start)?;
            }
            at = live.end;
            rows.push(self.compute_run(seq, root, laid, live.clone())?);
        }
        if read.bodies {
            self.lay(seq, laid, &laid.stored, at..laid.chunks())?;
        }
        Ok((0..kv_layers)
            .map(|layer| {
                let parts = || rows.iter().map(|r| &r[layer]);
                SealedSequence {
                    chunks: parts().flat_map(|s| s.chunks.iter().cloned()).collect(),
                    token_count: parts().map(|s| s.token_count).sum(),
                    ..rows[0][layer].clone()
                }
            })
            .collect())
    }

    /// One pass over the tokens of `laid`'s chunks `live` at the run's end; the
    /// rows it leaves.
    fn compute_run(
        &mut self,
        seq: SequenceId,
        root: &HeadRoot,
        laid: &Laid,
        live: Range<usize>,
    ) -> Result<Vec<SealedSequence>, Unmade> {
        let (kv_layers, layer_end) = self.head_layers();
        self.session.trim_empty_tail_chunks(seq.0)?;
        self.session.seal_writer_boundary(seq.0)?;
        let first = self.session.sequence_block_count(seq.0).unwrap_or(0);
        // The layers above the head's hold the stored rows.
        for (backing, rows) in self
            .session
            .backings()
            .iter()
            .zip(laid.stored.iter())
            .skip(kv_layers)
        {
            backing.inject_sealed_at_tail(seq.0, &cut(rows, live.clone()))?;
        }
        if root.from == HeadFrom::Prompt {
            if let Some(state) = &root.state {
                self.model.stage_recurrent(
                    seq.0,
                    state.schedule_hash,
                    Arc::clone(&state.layers),
                )?;
            }
        }
        let tokens = laid.tokens_of(&live);
        let ids = Tensor::new(&laid.ids[tokens.clone()], &Device::Cpu)?.unsqueeze(0)?;
        let mut residual = self.model.claim_residual(&self.session, tokens.len())?;
        self.model.forward_wave(
            &mut self.session,
            &[],
            &[],
            &[seq.0],
            &[ids],
            &[],
            &[],
            0,
            layer_end,
            Some(&mut residual),
        )?;
        self.session.advance_sequence(seq.0, tokens.len())?;
        self.session.trim_empty_tail_chunks(seq.0)?;
        self.session.seal_writer_boundary(seq.0)?;
        let blocks = first..first + live.len();
        let rows = self.rows_of(seq.0, blocks, kv_layers, tokens.len())?;
        // Refused here, where the section is named, rather than as it is laid
        // over.
        let at: Vec<usize> = live.collect();
        headed(&laid.stored, &rows, &at)
            .map_err(|e| Unmade::Fault(ConversationError::Channel(e)))?;
        Ok(rows)
    }
}
