//! Reading heads on a run.
//!
//! The heads follow one another on the run as one text: the prompt, then each
//! section's header, the recurrent state running on from one head to the next
//! (`docs/section_scaffold.md` §3.4). Computed each from the state the prompt
//! leaves, as if its section came first, a range's heads are read only beside
//! the question.
//!
//! The KV layers above the head's take each section's stored rows first, so the
//! least any layer holds, where a pass writes from, is the heads' own. A head
//! that ends inside a chunk ends its pass, and the next starts a chunk of its
//! own: every head keeps the chunk windows its section was sealed in.
//!
//! **Several runs read side by side.** The conversations that owe a layout at one
//! drain each bring a section or two, and a forward costs nearly the same for
//! two sections as for sixteen, so their runs ride one pass, each a row of it.
//!
//! Each pass's heads are quantized together, in one gap, into the store and the run given the store's
//! copies, so a kept run holds no rows of its own.

use candle_nn::kv_cache::{CompressionPolicy, SealedSequence};

use super::super::*;
use super::build::{sealed_of, Placed, Unmade};
use super::chain::HeadKey;
use super::overlay::{head_extent, joined, leading, parted};
use super::runs::Run;
use super::store::PlacedHeads;
use super::times::ReadPart;

/// One section riding a pass.
pub(super) struct Riding {
    pub(super) placed: Placed,
    pub(super) stored: Arc<Vec<SealedSequence>>,
    pub(super) ids: Arc<Vec<u32>>,
    pub(super) chunks: usize,
    pub(super) tokens: usize,
}

/// Rows computed for a section, to be held.
pub(super) struct Made {
    pub(super) key: HeadKey,
    /// The lowest KV layers' rows, layer by layer.
    pub(super) rows: Vec<SealedSequence>,
    /// The section's chunk each chunk of them stands for.
    pub(super) at: Vec<usize>,
}

/// One run, the sections it is to read, and the heads it has named.
pub(super) struct Lane {
    pub(super) run: Run,
    pub(super) conversation: Conversation,
    pub(super) level: u8,
    pub(super) sections: Vec<Placed>,
    pub(super) heads: PlacedHeads,
    /// How many of `sections` have ridden.
    pub(super) read: usize,
    /// The recurrent state every head starts from, each a pass of its own;
    /// `None` when it runs on from one to the next.
    pub(super) restart: Option<SharedState>,
}

impl Scheduler {
    /// Read every lane's sections, in each lane's order, naming each in the
    /// lane's heads once it is held.
    pub(super) fn read_lanes(&mut self, lanes: &mut [Lane]) -> Result<(), Unmade> {
        loop {
            let mut left = self.prefill_pass_budget();
            let mut riding: Vec<Vec<Riding>> = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                riding.push(self.board(lane, &mut left, riding.iter().all(Vec::is_empty))?);
            }
            if riding.iter().all(Vec::is_empty) {
                return Ok(());
            }
            self.read_pass(lanes, riding)?;
        }
    }

    /// The next of `lane`'s sections the pass takes, `left` the tokens it has
    /// room for: until one ends inside a chunk, one alone when each starts from
    /// the same state, and the first of an empty pass (`first`) whatever its size.
    pub(super) fn board(
        &self,
        lane: &mut Lane,
        left: &mut usize,
        mut first: bool,
    ) -> Result<Vec<Riding>, Unmade> {
        let mut out = Vec::new();
        while let Some(placed) = lane.sections.get(lane.read).cloned() {
            let stored = sealed_of(&lane.conversation, placed.id)?;
            let ids = lane.conversation.read().section_tokens_of(placed.id);
            let (chunks, tokens) = stored
                .first()
                .map_or((0, 0), |s| head_extent(s, placed.head));
            if tokens > *left && !first {
                break;
            }
            first = false;
            *left = left.saturating_sub(tokens);
            lane.read += 1;
            out.push(Riding {
                placed,
                stored,
                ids,
                chunks,
                tokens,
            });
            if tokens % CHUNK_SIZE != 0 || lane.restart.is_some() {
                break;
            }
        }
        Ok(out)
    }

    /// One pass over the sections each lane has `riding`.
    fn read_pass(&mut self, lanes: &mut [Lane], riding: Vec<Vec<Riding>>) -> Result<(), Unmade> {
        let began = Instant::now();
        let (kv_layers, layer_end) = self.head_layers();
        let mut firsts = Vec::with_capacity(lanes.len());
        let (mut seqs, mut inputs, mut widths) = (Vec::new(), Vec::new(), Vec::new());
        for (lane, riding) in lanes.iter().zip(&riding) {
            let seq = lane.run.seq.0;
            if riding.is_empty() {
                firsts.push(0);
                continue;
            }
            // What stands is not written into: the pass starts a chunk of its
            // own.
            self.session.trim_empty_tail_chunks(seq)?;
            self.session.seal_writer_boundary(seq)?;
            firsts.push(self.session.sequence_block_count(seq).unwrap_or(0));
            for r in riding {
                for (backing, rows) in self
                    .session
                    .backings()
                    .iter()
                    .zip(r.stored.iter())
                    .skip(kv_layers)
                {
                    backing.inject_sealed_at_tail(seq, &leading(rows, r.chunks, r.tokens))?;
                }
            }
            if let Some(state) = &lane.restart {
                self.model
                    .stage_recurrent(seq, state.schedule_hash, Arc::clone(&state.layers))?;
            }
            let ids: Vec<u32> = riding
                .iter()
                .flat_map(|r| r.ids[..r.tokens].iter().copied())
                .collect();
            inputs.push(Tensor::new(ids.as_slice(), &Device::Cpu).and_then(|t| t.unsqueeze(0))?);
            seqs.push(seq);
            widths.push(ids.len());
        }
        let mut residual = self
            .model
            .claim_residual(&self.session, widths.iter().sum())?;
        self.head_runs.times.since(ReadPart::Lay, began);
        let began = Instant::now();
        self.model.forward_wave(
            &mut self.session,
            &[],
            &[],
            &seqs,
            &inputs,
            &[],
            &[],
            0,
            layer_end,
            Some(&mut residual),
        )?;
        self.head_runs.times.since(ReadPart::Forward, began);
        for (&seq, &width) in seqs.iter().zip(&widths) {
            self.session.advance_sequence(seq, width)?;
            self.session.trim_empty_tail_chunks(seq)?;
            self.session.seal_writer_boundary(seq)?;
        }
        for ((lane, riding), first) in lanes.iter_mut().zip(riding).zip(firsts) {
            self.keep_read(lane, riding, first, kv_layers)?;
        }
        Ok(())
    }

    /// Hold the heads `lane`'s run read from block `first` on, and give the run
    /// the store's copies in place of its own rows.
    pub(super) fn keep_read(
        &mut self,
        lane: &mut Lane,
        riding: Vec<Riding>,
        first: usize,
        kv_layers: usize,
    ) -> Result<(), Unmade> {
        let began = Instant::now();
        let seq = lane.run.seq.0;
        let mut at = first;
        let mut read: Vec<(SectionId, HeadKey, Range<usize>)> = Vec::with_capacity(riding.len());
        let mut made: Vec<Made> = Vec::new();
        for r in riding {
            let blocks = at..at + r.chunks;
            at = blocks.end;
            let key = lane.run.chain.read(r.placed.stream, r.placed.held);
            if !self.section_heads.holds(key) && made.iter().all(|m| m.key != key) {
                made.push(Made {
                    key,
                    rows: self.rows_of(seq, blocks.clone(), kv_layers, r.tokens)?,
                    at: (0..r.chunks).collect(),
                });
            }
            read.push((r.placed.id, key, blocks));
        }
        self.keep_heads(lane.level, made)?;
        self.head_runs.times.since(ReadPart::Keep, began);
        let began = Instant::now();
        for (id, key, blocks) in read {
            let head = self.section_heads.get(key).unwrap_or_default();
            for (backing, rows) in self.session.backings().iter().zip(head) {
                backing.splice_sequence_blocks(seq, blocks.start, blocks.end, rows)?;
            }
            lane.heads.insert(id, key);
        }
        self.head_runs.times.since(ReadPart::Splice, began);
        Ok(())
    }

    /// The rows `seq` holds in `blocks` on the head's layers, which must be
    /// `tokens` on each.
    pub(super) fn rows_of(
        &self,
        seq: usize,
        blocks: Range<usize>,
        kv_layers: usize,
        tokens: usize,
    ) -> Result<Vec<SealedSequence>, Unmade> {
        self.session.backings()[..kv_layers]
            .iter()
            .enumerate()
            .map(|(layer, backing)| {
                let rows = backing.record_turn_blocks(seq, blocks.start, blocks.end)?;
                match rows.token_count == tokens {
                    true => Ok(rows),
                    false => Err(Unmade::Fault(ConversationError::Channel(format!(
                        "KV layer {layer}: a head's prefill left {} rows of {tokens}",
                        rows.token_count
                    )))),
                }
            })
            .collect()
    }

    /// Quantize `made` at `level`, every head and layer in one gap waited for
    /// once, and hold each under its key. What the ground cannot cover stays
    /// native, read as any native chunk is.
    pub(super) fn keep_heads(
        &mut self,
        level: u8,
        made: Vec<Made>,
    ) -> Result<(), ConversationError> {
        let policy = CompressionPolicy::new(level);
        let (places, heads): (Vec<(HeadKey, Vec<usize>)>, Vec<Vec<SealedSequence>>) =
            made.into_iter().map(|m| ((m.key, m.at), m.rows)).unzip();
        let Some(mut joined) = joined(&heads, self.session.num_layers()) else {
            return Ok(());
        };
        let began = Instant::now();
        while let Some(done) = self
            .session
            .gap_quantize_sealed(&policy, &joined)
            .map_err(ConversationError::Model)?
        {
            self.kv_gap.sealed(&done.caught);
            self.kv_gap.residence(&done);
            joined = done.seqs;
            if done.installed == 0 || done.deferred > 0 {
                break;
            }
        }
        self.kv_gap.spent(began.elapsed());
        for ((key, at), layers) in places.into_iter().zip(parted(&joined, &heads)) {
            self.section_heads.insert(key, layers, at);
        }
        Ok(())
    }
}
