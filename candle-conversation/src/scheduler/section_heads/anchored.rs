//! Knots and twigs read live inside their sections (`docs/knots_and_twigs.md`).
//!
//! One run holds the prompt, then the range as it stands on the slot: each
//! section's stored rows, its anchors' among them. The anchors are computed over
//! it side by side, each a row of one wave: a view of the run up to its own first
//! token, entering on the state the prompt leaves, which every row shares
//! (`ManagedModel::pass_through`). What they leave is laid over the stored rows
//! they stand in place of.
//!
//! So an anchor attends to everything laid ahead of it: the sealed bodies, the
//! live anchors of the sections read before, and of its own wave's anchors the
//! stored rows. The headers go in a wave ahead of the fences, so a fence attends
//! to its header as it reads now.
//!
//! What is laid and what is read is the measurement's to choose
//! ([`AnchorRead`]).

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use candle_nn::kv_cache::SealedSequence;
use candle_transformers::models::delta_net::TIMELINE_ROWS;
use candle_transformers::models::piece_key::PieceKey;

use super::super::*;
use super::anchor_spans::{fences, live_chunks};
use super::build::{sealed_of, HeadRoot, Placed, Unmade};
use super::chain::HeadKey;
use super::overlay::cut;
use super::prefill::Made;
use super::runs::Run;
use super::store::PlacedHeads;
use super::times::ReadPart;

/// The most anchors one wave computes: each is a sequence of its own while it
/// runs.
const WAVE_ANCHORS: usize = 64;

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
/// chunks computed live, those of its header first.
struct Laid {
    stored: Arc<Vec<SealedSequence>>,
    ids: Arc<Vec<u32>>,
    page: Vec<u8>,
    knot: Vec<Range<usize>>,
    twigs: Vec<Range<usize>>,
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

    /// Every live run of chunks, ascending.
    fn live(&self) -> Vec<Range<usize>> {
        let mut out: Vec<Range<usize>> = self.knot.iter().chain(&self.twigs).cloned().collect();
        out.sort_by_key(|r| r.start);
        out
    }

    /// The runs of chunks the run lays, in order, cut at every live one: all of
    /// the section, or its live runs alone.
    fn pieces(&self, bodies: bool) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut at = 0;
        for live in self.live() {
            if bodies && live.start > at {
                out.push(at..live.start);
            }
            at = live.end;
            out.push(live);
        }
        if bodies && at < self.chunks() {
            out.push(at..self.chunks());
        }
        out
    }
}

/// One anchor to compute: which section's, which of its chunks, and where on the
/// run they stand.
struct Anchor {
    section: usize,
    chunks: Range<usize>,
    block: usize,
    position: usize,
}

/// A section laid whose rows are to be made.
struct Making {
    laid: Laid,
    key: HeadKey,
    /// Each live run's rows as they are made, by its first chunk.
    rows: Vec<(Range<usize>, Vec<SealedSequence>)>,
}

impl Scheduler {
    /// Read the anchors of `placed`, a whole range in order, as `read` has them
    /// and name each section's rows in `heads`; how many anchors it computed. A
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
        let mut views: Vec<SequenceId> = Vec::new();
        let outcome = self.anchor_range(
            conversation,
            root,
            read,
            placed,
            &mut run,
            heads,
            &mut views,
        );
        self.release_views(views);
        // They hold the chunks they name, which nothing else would let go of.
        self.head_runs.tables.clear();
        self.release_runs(Some(run));
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn anchor_range(
        &mut self,
        conversation: &Conversation,
        root: &HeadRoot,
        read: AnchorRead,
        placed: &[Placed],
        run: &mut Run,
        heads: &mut PlacedHeads,
        views: &mut Vec<SequenceId>,
    ) -> Result<usize, Unmade> {
        let began = Instant::now();
        // Every piece's part of its section's index page, placed together once
        // the whole range is laid.
        let mut pages: Vec<Vec<u8>> = Vec::new();
        let mut led: HashSet<Arc<str>> = HashSet::new();
        let mut making: Vec<Making> = Vec::new();
        let (mut knots, mut twigs): (Vec<Anchor>, Vec<Anchor>) = (Vec::new(), Vec::new());
        for p in placed {
            let knot = match read.knots {
                Knots::Section => true,
                Knots::File => led.insert(Arc::clone(&p.path)),
            };
            let laid = self.laid(conversation, p, knot, read)?;
            let pieces = laid.pieces(read.bodies);
            pages.extend(self.pages_of(&laid, &pieces)?);
            if laid.live().is_empty() {
                run.chain.read(p.stream, None);
                self.lay(run.seq, &laid.stored, &pieces)?;
                continue;
            }
            let key = run.chain.read(p.stream, p.held);
            heads.insert(p.id, key);
            if self.section_heads.holds(key) {
                let over = self
                    .section_heads
                    .over(key, &laid.stored)
                    .map_err(|e| Unmade::Fault(ConversationError::Channel(e)))?;
                self.lay(run.seq, &over, &pieces)?;
                continue;
            }
            self.session.trim_empty_tail_chunks(run.seq.0)?;
            self.session.seal_writer_boundary(run.seq.0)?;
            let mut block = self.session.sequence_block_count(run.seq.0).unwrap_or(0);
            let mut position = self.session.sequence_position(run.seq.0).unwrap_or(0);
            for piece in &pieces {
                let anchor = Anchor {
                    section: making.len(),
                    chunks: piece.clone(),
                    block,
                    position,
                };
                if laid.knot.contains(piece) {
                    knots.push(anchor);
                } else if laid.twigs.contains(piece) {
                    twigs.push(anchor);
                }
                block += piece.len();
                position += laid.tokens_of(piece).len();
            }
            self.lay(run.seq, &laid.stored, &pieces)?;
            making.push(Making {
                laid,
                key,
                rows: Vec::new(),
            });
        }
        let keyed: Vec<(&[u8], PieceKey)> = pages
            .iter()
            .map(|p| (p.as_slice(), PieceKey::of(p)))
            .collect();
        self.model.push_positional_states(run.seq.0, &keyed)?;
        self.head_runs.times.since(ReadPart::Lay, began);
        let made = knots.len() + twigs.len();
        for anchors in [knots, twigs] {
            for wave in anchors.chunks(WAVE_ANCHORS) {
                self.anchor_wave(run.seq, &mut making, wave, views)?;
            }
        }
        let made_rows: Vec<Made> = making
            .into_iter()
            .map(|m| {
                let mut rows = m.rows;
                rows.sort_by_key(|(at, _)| at.start);
                Made {
                    key: m.key,
                    at: rows.iter().flat_map(|(at, _)| at.clone()).collect(),
                    rows: end_to_end(rows.into_iter().map(|(_, r)| r).collect()),
                }
            })
            .collect();
        let began = Instant::now();
        self.keep_heads(root.level, made_rows)?;
        self.head_runs.times.since(ReadPart::Keep, began);
        Ok(made)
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
        let runs = |spans: &[Range<usize>]| -> Vec<Range<usize>> {
            live_chunks(&widths, spans, CHUNK_SIZE)
                .into_iter()
                // A span this short would take the recurrence's timeline, which
                // rows passing through one state share: it stays as sealed.
                .filter(|r| widths[r.clone()].iter().sum::<usize>() > TIMELINE_ROWS)
                .collect()
        };
        let knots = match knot && p.head > 0 {
            true => runs(std::slice::from_ref(&(0..p.head))),
            false => Vec::new(),
        };
        let twigs = match read.twigs {
            Some(least) => {
                let words: Vec<String> = ids
                    .iter()
                    .map(|&t| self.tokenizer.id_to_token(t).unwrap_or_default())
                    .collect();
                runs(&fences(&words, usize::from(least)))
            }
            None => Vec::new(),
        };
        // A fence in a chunk the header holds is live with it.
        let taken = knots.last().map_or(0, |r| r.end);
        let twigs = twigs
            .into_iter()
            .map(|r| r.start.max(taken)..r.end)
            .filter(|r| r.start < r.end)
            .filter(|r| widths[r.clone()].iter().sum::<usize>() > TIMELINE_ROWS)
            .collect();
        let page = self
            .section_positional
            .get(p.stream)
            .ok_or_else(|| fail("has no index page"))?
            .bytes()
            .to_vec();
        Ok(Laid {
            knot: knots,
            twigs,
            stored,
            ids,
            page,
        })
    }

    /// Lay `pieces` of `rows`, a section's every layer, at the run's end.
    fn lay(
        &mut self,
        seq: SequenceId,
        rows: &[SealedSequence],
        pieces: &[Range<usize>],
    ) -> Result<(), Unmade> {
        // Pieces that meet are laid as one.
        let mut joined: Vec<Range<usize>> = Vec::new();
        for p in pieces {
            match joined.last_mut() {
                Some(last) if last.end == p.start => last.end = p.end,
                _ => joined.push(p.clone()),
            }
        }
        for chunks in joined {
            self.session.trim_empty_tail_chunks(seq.0)?;
            self.session.seal_writer_boundary(seq.0)?;
            let part: Vec<SealedSequence> = rows.iter().map(|s| cut(s, chunks.clone())).collect();
            self.session.inject_sealed_at_tail(seq.0, &part)?;
        }
        Ok(())
    }

    /// The parts of section `laid`'s index page that cover each of `pieces`.
    fn pages_of(&self, laid: &Laid, pieces: &[Range<usize>]) -> Result<Vec<Vec<u8>>, Unmade> {
        let tokens: Vec<Range<usize>> = pieces.iter().map(|p| laid.tokens_of(p)).collect();
        Ok(self.model.positional_page_parts(&laid.page, &tokens)?)
    }

    /// Compute `anchors` side by side over the run `seq`, and put what each leaves
    /// in its place there and in `making`. The views it makes are named in `views`
    /// until they are let go of, so a failure leaves none behind.
    fn anchor_wave(
        &mut self,
        seq: SequenceId,
        making: &mut [Making],
        anchors: &[Anchor],
        views: &mut Vec<SequenceId>,
    ) -> Result<(), Unmade> {
        let began = Instant::now();
        let (kv_layers, layer_end) = self.head_layers();
        let mut inputs = Vec::with_capacity(anchors.len());
        let mut widths = Vec::with_capacity(anchors.len());
        for a in anchors {
            let laid = &making[a.section].laid;
            // A view let go of leaves its slot tables: the next one writes only
            // what its range does not share with the last's.
            let tables = self.head_runs.tables.pop();
            let view = self
                .session
                .create_view_replacing(seq.0, &[(0, a.block)], tables)?
                .view_idx;
            views.push(SequenceId(view));
            self.model.pass_through(seq.0, view, seq.0)?;
            self.model.truncate_positional_state(view, a.position)?;
            self.seal_section_natively(SequenceId(view));
            // The layers above the head's hold the stored rows.
            for (backing, rows) in self
                .session
                .backings()
                .iter()
                .zip(laid.stored.iter())
                .skip(kv_layers)
            {
                backing.inject_sealed_at_tail(view, &cut(rows, a.chunks.clone()))?;
            }
            let ids = &laid.ids[laid.tokens_of(&a.chunks)];
            inputs.push(Tensor::new(ids, &Device::Cpu)?.unsqueeze(0)?);
            widths.push(ids.len());
        }
        let of_wave: Vec<usize> = views.iter().map(|v| v.0).collect();
        let mut residual = self
            .model
            .claim_residual(&self.session, widths.iter().sum())?;
        self.head_runs.times.since(ReadPart::Lay, began);
        let began = Instant::now();
        self.model.forward_wave(
            &mut self.session,
            &[],
            &[],
            &of_wave,
            &inputs,
            &[],
            &[],
            0,
            layer_end,
            Some(&mut residual),
        )?;
        self.head_runs.times.since(ReadPart::Forward, began);
        let began = Instant::now();
        for ((a, &view), &width) in anchors.iter().zip(&of_wave).zip(&widths) {
            self.session.advance_sequence(view, width)?;
            self.session.trim_empty_tail_chunks(view)?;
            self.session.seal_writer_boundary(view)?;
            let blocks = a.block..a.block + a.chunks.len();
            let rows = self.rows_of(view, blocks.clone(), kv_layers, width)?;
            for (backing, rows) in self.session.backings().iter().zip(&rows) {
                backing.splice_sequence_blocks(seq.0, blocks.start, blocks.end, rows)?;
            }
            making[a.section].rows.push((a.chunks.clone(), rows));
        }
        self.release_views(std::mem::take(views));
        self.head_runs.times.since(ReadPart::Splice, began);
        Ok(())
    }

    fn release_views(&mut self, views: Vec<SequenceId>) {
        for view in views {
            let _ = self.model.release_sequence(view.0);
            if let Ok(tables) = self.session.free_sequence_keeping_tables(view.0) {
                self.head_runs.tables.push(tables);
            }
        }
    }
}

/// `runs`, each a layer list of rows, as one layer list: every layer's one after
/// another.
fn end_to_end(runs: Vec<Vec<SealedSequence>>) -> Vec<SealedSequence> {
    let mut runs = runs.into_iter();
    let mut out = runs.next().unwrap_or_default();
    for run in runs {
        for (all, more) in out.iter_mut().zip(run) {
            all.token_count += more.token_count;
            all.chunks.extend(more.chunks);
        }
    }
    out
}
