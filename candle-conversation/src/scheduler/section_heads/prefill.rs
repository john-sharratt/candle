//! Computing the live rows of sections on a run (`docs/knots_and_twigs.md` §3.4).
//!
//! The run holds the prompt, then its sections in order. The next ones are laid at its
//! end, open chunks where their live tokens are, and one prefill writes them: the live
//! tokens packed as one text, the recurrent state running on through them, each row
//! standing where it is read (`BatchedInferenceSession::place_prefill`). Where the
//! sealed bodies stand between, the rows attend to them.
//!
//! A pass's rows are quantized together, whole chunks at a time, in one gap, and the
//! store holds each section's part. The run is given the store's.

use candle_nn::kv_cache::{CompressionPolicy, QuantFormat, SealedSequence};
use candle_transformers::models::prefill_utils::SharedRow;

use super::super::*;
use super::build::{sealed_of, Placed, Unmade};
use super::chain::HeadKey;
use super::overlay::{laid, part, pieces, whole, widths};
use super::runs::{Laid, Run};
use super::store::PlacedHeads;
use super::times::{ReadPart, ReadTimes};
use super::HeadRead;

/// One section riding a pass.
pub(super) struct Riding {
    pub(super) placed: Placed,
    pub(super) ids: Arc<Vec<u32>>,
    /// Its live tokens.
    spans: Vec<Range<usize>>,
    /// Where they stand among the pass's.
    live: Range<usize>,
}

/// A lane's sections laid on its run, their live places open.
pub(super) struct Boarded {
    pub(super) riding: Vec<Riding>,
    /// Where on the run they begin: its blocks, its tokens and its position.
    first: usize,
    token: usize,
    position: usize,
    /// The live tokens, packed: the pass's input.
    pub(super) ids: Vec<u32>,
}

#[cfg(test)]
impl Boarded {
    /// A pass of `ids` with no section, on an empty run.
    pub(super) fn of(ids: &[u32]) -> Self {
        Self {
            riding: Vec::new(),
            first: 0,
            token: 0,
            position: 0,
            ids: ids.to_vec(),
        }
    }
}

/// One run, the sections it is to read, and the heads it has named.
pub(super) struct Lane {
    pub(super) run: Run,
    pub(super) conversation: Conversation,
    pub(super) read_as: HeadRead,
    pub(super) sections: Vec<Placed>,
    pub(super) heads: PlacedHeads,
    /// How many of the sections it has read.
    pub(super) read: usize,
    /// A trunk is kept once this many are read, and no pass reads across it.
    pub(super) trunk: Option<usize>,
    pub(super) times: ReadTimes,
}

impl Scheduler {
    /// The next of `lane`'s sections the pass takes, before its `upto`th, `left` the
    /// tokens it has room for: the first of an empty pass (`first`) whatever its size.
    pub(super) fn board(
        &self,
        lane: &mut Lane,
        left: &mut usize,
        mut first: bool,
        upto: usize,
    ) -> Result<Vec<Riding>, Unmade> {
        let mut out: Vec<Riding> = Vec::new();
        let stop = lane.trunk.unwrap_or(usize::MAX).min(upto);
        while let Some(placed) = lane.sections[..stop].get(lane.read).cloned() {
            let ids = lane.conversation.read().section_tokens_of(placed.id);
            let stored = sealed_of(&lane.conversation, placed.id)?;
            let shape = stored.first().map(widths).unwrap_or_default();
            let spans = lane.read_as.spans(&shape, placed.head, || {
                ids.iter()
                    .map(|&t| self.tokenizer.id_to_token(t).unwrap_or_default())
                    .collect()
            });
            let tokens: usize = spans.iter().map(|s| s.len()).sum();
            if tokens > *left && !first {
                break;
            }
            first = false;
            *left = left.saturating_sub(tokens);
            lane.read += 1;
            let from = out.last().map_or(0, |r| r.live.end);
            out.push(Riding {
                placed,
                ids,
                spans,
                live: from..from + tokens,
            });
        }
        Ok(out)
    }

    /// Lay `riding` at the end of `lane`'s run ([`Self::lay_pass`]). What cannot be laid
    /// comes off again, unread: only a run that cannot be put back is a fault.
    pub(super) fn lay(&mut self, lane: &mut Lane, riding: Vec<Riding>) -> Result<Boarded, Unmade> {
        let began = Instant::now();
        let seq = lane.run.seq;
        self.close_run(seq)?;
        let first = self.session.sequence_block_count(seq.0).unwrap_or(0);
        let position = self.session.sequence_position(seq.0).unwrap_or(0);
        let sections = riding.len();
        let laid = self.lay_pass(lane, riding);
        if laid.is_err() {
            lane.read -= sections;
            if let Err(e) = self.take_off(seq, first, position) {
                return Err(Unmade::Fault(ConversationError::Channel(format!(
                    "a pass half laid did not come off its run: {}",
                    e.why()
                ))));
            }
        }
        lane.times.since(ReadPart::Lay, began);
        laid
    }

    /// Lay `riding` at the end of `lane`'s run, open chunks where their live tokens
    /// are, and give the run's next prefill its places.
    fn lay_pass(&mut self, lane: &Lane, riding: Vec<Riding>) -> Result<Boarded, Unmade> {
        let seq = lane.run.seq.0;
        let bodies = lane.read_as.bodies();
        let boarded = Boarded {
            first: self.session.sequence_block_count(seq).unwrap_or(0),
            token: self.session.sequence_offset(seq).unwrap_or(0),
            position: self.session.sequence_position(seq).unwrap_or(0),
            ids: riding
                .iter()
                .flat_map(|r| {
                    r.spans
                        .iter()
                        .flat_map(|s| r.ids[s.clone()].iter().copied())
                })
                .collect(),
            riding,
        };
        let open: Vec<SealedSequence> = self
            .session
            .backings()
            .iter()
            .map(|b| b.open_chunks(boarded.ids.len()))
            .collect::<candle::Result<_>>()?;
        let mut places: Vec<SharedRow> = Vec::new();
        let mut pages: Vec<Vec<u8>> = Vec::new();
        let mut at = 0;
        for r in &boarded.riding {
            let stored = sealed_of(&lane.conversation, r.placed.id)?;
            let layers = laid(&stored, &part(&open, &r.live), &r.spans, bodies).map_err(refused)?;
            let tokens = layers.first().map_or(0, |l| l.token_count);
            let mut packed = at;
            for s in &r.spans {
                let token = match bodies {
                    true => at + s.start,
                    false => packed,
                };
                packed += s.len();
                places.push(SharedRow {
                    token: boarded.token + token,
                    position: boarded.position + token,
                    len: s.len(),
                });
            }
            pages.extend(self.index_pages(&lane.conversation, &r.placed, &r.spans, bodies)?);
            if tokens > 0 {
                self.session.inject_sealed_at_tail(seq, &layers)?;
            }
            at += tokens;
        }
        let keyed: Vec<(&[u8], PieceKey)> = pages
            .iter()
            .map(|p| (p.as_slice(), PieceKey::of(p)))
            .collect();
        self.model.push_positional_states(seq, &keyed)?;
        if !places.is_empty() {
            // The slot's tables name where its next token would land.
            for backing in self.session.backings() {
                backing.push_empty_writer_chunk(seq)?;
            }
            self.session.place_prefill(seq, places)?;
        }
        Ok(boarded)
    }

    /// The parts of section `p`'s index page that go with what is laid of it, `spans` of
    /// it live.
    pub(super) fn index_pages(
        &self,
        conversation: &Conversation,
        p: &Placed,
        spans: &[Range<usize>],
        bodies: bool,
    ) -> Result<Vec<Vec<u8>>, Unmade> {
        let page = self
            .section_positional
            .get(p.stream, conversation)
            .ok_or_else(|| refused(format!("section {} has no index page", p.id.raw())))?;
        Ok(match bodies {
            true => vec![page.bytes().to_vec()],
            false => self.model.positional_page_parts(page.bytes(), spans)?,
        })
    }

    /// The layers of a section sealed as `stored` under the head held as `key`, as a run
    /// read as `read_as` lays them.
    pub(super) fn head_layers(
        &self,
        key: HeadKey,
        stored: &[SealedSequence],
        read_as: HeadRead,
    ) -> Result<Vec<SealedSequence>, Unmade> {
        self.section_heads
            .laid(key, stored, read_as.bodies())
            .map_err(refused)
    }

    /// Hold the live rows a pass wrote on `lane`'s run, and give the run the store's in
    /// place of its own.
    pub(super) fn keep_read(&mut self, lane: &mut Lane, b: Boarded) -> Result<(), Unmade> {
        let began = Instant::now();
        lane.times.pass(b.ids.len());
        let seq = lane.run.seq.0;
        let bodies = lane.read_as.bodies();
        self.close_run(lane.run.seq)?;
        // Which of the blocks laid are live, section by section. Read off the run and
        // not kept from the laying: a compaction since may have moved them.
        let of_pass = open_widths(b.ids.len());
        let mut cut: Vec<(usize, Arc<Vec<SealedSequence>>)> = Vec::with_capacity(b.riding.len());
        let mut live: Vec<bool> = Vec::new();
        for r in &b.riding {
            let stored = sealed_of(&lane.conversation, r.placed.id)?;
            let shape = stored.first().map(widths).unwrap_or_default();
            let at = pieces(&shape, &part_widths(&of_pass, &r.live), &r.spans).map_err(refused)?;
            let from = live.len();
            live.extend(at.iter().map(|p| p.live.is_some()).filter(|&l| bodies || l));
            cut.push((live.len() - from, stored));
        }
        let mut rows: Vec<SealedSequence> = Vec::with_capacity(self.session.num_layers());
        for backing in self.session.backings() {
            let mut laid = backing.record_turn_blocks(seq, b.first, b.first + live.len())?;
            let chunks = whole(
                std::mem::take(&mut laid.chunks)
                    .into_iter()
                    .zip(&live)
                    .filter(|(_, &l)| l)
                    .map(|(c, _)| c),
            );
            if chunks
                .iter()
                .map(|c| c.token_count)
                .ne(of_pass.iter().copied())
            {
                return Err(refused(format!(
                    "a pass of {} live tokens is not where it was laid",
                    b.ids.len()
                )));
            }
            laid.token_count = b.ids.len();
            laid.chunks = chunks;
            rows.push(laid);
        }
        lane.times.since(ReadPart::Keep, began);
        let began = Instant::now();
        let rows = self.quantized(rows)?;
        lane.times.since(ReadPart::Quantize, began);
        let began = Instant::now();
        let mut at = b.first;
        for (r, (blocks, stored)) in b.riding.into_iter().zip(cut) {
            let key = lane.run.chain.read(r.placed.stream, r.placed.held);
            if !self.section_heads.holds(key) {
                self.section_heads.insert(
                    key,
                    part(&rows, &r.live),
                    r.spans.clone(),
                    lane.read_as.has_twigs(),
                );
            }
            let layers = self.head_layers(key, &stored, lane.read_as)?;
            let tokens = layers.first().map_or(0, |l| l.token_count);
            let put = self
                .session
                .splice_sealed(seq, at, at + blocks, &layers)?
                .range;
            at = put.1;
            lane.run.laid.push(Laid {
                stream: r.placed.stream,
                blocks: put.1 - put.0,
                tokens,
            });
            lane.heads.insert(r.placed.id, key);
        }
        lane.times.since(ReadPart::Splice, began);
        Ok(())
    }

    /// Take `b` off `run`, its places never written.
    pub(super) fn take_back(&mut self, run: &Run, b: &Boarded) -> Result<(), Unmade> {
        self.take_off(run.seq, b.first, b.position)
    }

    /// Take off `seq` what was laid from block `first`, at `from`, on.
    fn take_off(&mut self, seq: SequenceId, first: usize, from: usize) -> Result<(), Unmade> {
        self.session.prefill_landed(seq.0);
        self.close_run(seq)?;
        let end = self.session.sequence_block_count(seq.0).unwrap_or(0);
        let position = self.session.sequence_position(seq.0).unwrap_or(0);
        self.cut_run(seq.0, first..end, from..position)
    }

    /// Close `seq`'s last chunk, so that what comes next starts one of its own.
    pub(super) fn close_run(&mut self, seq: SequenceId) -> Result<(), Unmade> {
        self.session.trim_empty_tail_chunks(seq.0)?;
        self.session.seal_writer_boundary(seq.0)?;
        Ok(())
    }

    /// Take the blocks `blocks` of `seq`, at the positions `positions`, off it, its
    /// index's part with them.
    pub(super) fn cut_run(
        &mut self,
        seq: usize,
        blocks: Range<usize>,
        positions: Range<usize>,
    ) -> Result<(), Unmade> {
        if blocks.is_empty() {
            return Ok(());
        }
        let of = &self.session.backings()[0];
        let none = SealedSequence {
            chunks: Vec::new(),
            token_count: 0,
            ..of.record_turn_blocks(seq, blocks.start, blocks.start)?
        };
        let layers = vec![none; self.session.num_layers()];
        self.session
            .splice_sealed(seq, blocks.start, blocks.end, &layers)?;
        self.model
            .splice_positional_state(seq, positions.start, positions.end, &[])?;
        Ok(())
    }

    /// Quantize one head whose rows the ground could not cover when they were made. A
    /// slot reads the rows it was laid out with until it is laid out again.
    pub(super) fn settle_native_head(&mut self) {
        let Some((key, rows)) = self.section_heads.native() else {
            return;
        };
        match self.quantized(rows) {
            Ok(rows) => self.section_heads.replace(key, rows),
            Err(e) => tracing::warn!(
                target: "candle_conversation::scheduler::section_heads",
                "a head's rows stay as they were written: {e}"
            ),
        }
    }

    /// `rows`, a pass's live rows, quantized, every layer in one gap waited for once. What
    /// the ground cannot cover stays native, read as any native chunk is.
    ///
    /// **Q8 on both sides, no format searched for**: a live row is held for as long as
    /// its section stays and a turn waits while it is made, so what it costs is its time
    /// and not its bytes. A prefill's own rows, and a section's sealed ones, are quantized
    /// by the policies they always are.
    fn quantized(
        &mut self,
        mut rows: Vec<SealedSequence>,
    ) -> Result<Vec<SealedSequence>, ConversationError> {
        if rows.first().is_none_or(|r| r.chunks.is_empty()) {
            return Ok(rows);
        }
        let policy = CompressionPolicy::new(0)
            .with_override_k_quant(Some(QuantFormat::Q8_0))
            .with_override_v_quant(Some(QuantFormat::Q8_0));
        let began = Instant::now();
        while let Some(done) = self
            .session
            .gap_quantize_sealed(&policy, &rows)
            .map_err(ConversationError::Model)?
        {
            self.kv_gap.sealed(&done.caught);
            self.kv_gap.residence(&done);
            rows = done.seqs;
            if done.installed == 0 || done.deferred > 0 {
                break;
            }
        }
        self.kv_gap.spent(began.elapsed());
        Ok(rows)
    }
}

/// The tokens each of the chunks opened for `tokens` holds.
fn open_widths(tokens: usize) -> Vec<u16> {
    (0..tokens)
        .step_by(CHUNK_SIZE)
        .map(|at| CHUNK_SIZE.min(tokens - at) as u16)
        .collect()
}

/// The widths of the slices [`part`] cuts `tokens` of chunks of `widths` into.
fn part_widths(widths: &[u16], tokens: &Range<usize>) -> Vec<u16> {
    let mut at = 0;
    let mut out = Vec::new();
    for &w in widths {
        let end = at + usize::from(w);
        let (from, to) = (tokens.start.max(at), tokens.end.min(end));
        if from < to {
            out.push((to - from) as u16);
        }
        at = end;
    }
    out
}

fn refused(why: String) -> Unmade {
    Unmade::Fault(ConversationError::Channel(why))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A pass fills one chunk after another**, and a section's part is cut where they
    /// end: 70 tokens are 32, 32 and 6, and those from 20 to 66 are 12, 32 and 2.
    #[test]
    fn a_pass_fills_one_chunk_after_another() {
        assert_eq!(open_widths(70), [32, 32, 6]);
        assert!(open_widths(0).is_empty());
        assert_eq!(part_widths(&open_widths(70), &(20..66)), [12, 32, 2]);
        assert!(part_widths(&open_widths(70), &(20..20)).is_empty());
    }
}
