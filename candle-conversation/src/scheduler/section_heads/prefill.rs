//! Reading heads on a run.
//!
//! The heads follow one another on the run as one text: the prompt, then each
//! section's first tokens, the recurrent state running on from one head to the
//! next as it would over the sections themselves. Computed each from the state
//! the prompt leaves, as if its section came first, a range's heads are read
//! only beside the question (`docs/section_heads.md` §2).
//!
//! The KV layers above the head's take each section's stored rows first, so the
//! least any layer holds, where a pass writes from, is the heads' own. A head
//! that ends inside a chunk ends its pass, and the next starts a chunk of its
//! own: every head keeps the chunk windows its section was sealed in.
//!
//! Each pass's heads are quantized into the store and the run given the store's
//! copies, so a kept run holds no rows of its own.

use candle_nn::kv_cache::{CompressionPolicy, SealedSequence};

use super::super::*;
use super::build::{sealed_of, Placed, Unmade};
use super::chain::HeadKey;
use super::overlay::{head_extent, leading};
use super::runs::Run;
use super::store::PlacedHeads;

/// One section riding the pass being put together.
struct Riding {
    placed: Placed,
    stored: Arc<Vec<SealedSequence>>,
    ids: Arc<Vec<u32>>,
    chunks: usize,
    tokens: usize,
}

impl Scheduler {
    /// Read the heads of `sections` on `run`, in order, naming each in `heads`
    /// once it is held.
    pub(super) fn read_heads(
        &mut self,
        run: &mut Run,
        conversation: &Conversation,
        level: u8,
        sections: &[Placed],
        heads: &mut PlacedHeads,
    ) -> Result<(), Unmade> {
        let budget = self.prefill_pass_budget();
        let mut riding: Vec<Riding> = Vec::new();
        for &placed in sections {
            let stored = sealed_of(conversation, placed.id)?;
            let ids = conversation.read().section_tokens_of(placed.id);
            let (chunks, tokens) = stored.first().map_or((0, 0), head_extent);
            let rows: usize = riding.iter().map(|r| r.tokens).sum();
            if rows + tokens > budget {
                self.read_pass(run, level, &mut riding, heads)?;
            }
            riding.push(Riding {
                placed,
                stored,
                ids,
                chunks,
                tokens,
            });
            if tokens % CHUNK_SIZE != 0 {
                self.read_pass(run, level, &mut riding, heads)?;
            }
        }
        self.read_pass(run, level, &mut riding, heads)
    }

    /// One pass over the heads `riding`, which it empties.
    fn read_pass(
        &mut self,
        run: &mut Run,
        level: u8,
        riding: &mut Vec<Riding>,
        heads: &mut PlacedHeads,
    ) -> Result<(), Unmade> {
        if riding.is_empty() {
            return Ok(());
        }
        let seq = run.seq.0;
        let (kv_layers, layer_end) = self.head_layers();
        // What stands is not written into: the pass starts a chunk of its own.
        self.session.trim_empty_tail_chunks(seq)?;
        self.session.seal_writer_boundary(seq)?;
        let first = self.session.sequence_block_count(seq).unwrap_or(0);
        for r in riding.iter() {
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
        let ids: Vec<u32> = riding
            .iter()
            .flat_map(|r| r.ids[..r.tokens].iter().copied())
            .collect();
        let mut residual = self.model.claim_residual(&self.session, ids.len())?;
        let input = Tensor::new(ids.as_slice(), &Device::Cpu).and_then(|t| t.unsqueeze(0))?;
        self.model.forward_wave(
            &mut self.session,
            &[],
            &[],
            &[seq],
            &[input],
            &[],
            &[],
            0,
            layer_end,
            Some(&mut residual),
        )?;
        self.session.advance_sequence(seq, ids.len())?;
        self.session.trim_empty_tail_chunks(seq)?;
        self.session.seal_writer_boundary(seq)?;

        // Where each head's chunks stand on the run, and the ones to keep.
        let mut at = first;
        let mut read: Vec<(SectionId, HeadKey, Range<usize>)> = Vec::with_capacity(riding.len());
        let mut made: Vec<(HeadKey, Vec<SealedSequence>)> = Vec::new();
        for r in riding.drain(..) {
            let blocks = at..at + r.chunks;
            at = blocks.end;
            let key = run.chain.read(r.placed.stream, r.placed.held);
            if !self.section_heads.holds(key) && made.iter().all(|(k, _)| *k != key) {
                made.push((key, self.rows_of(seq, blocks.clone(), kv_layers, r.tokens)?));
            }
            read.push((r.placed.id, key, blocks));
        }
        self.keep_heads(level, made)?;
        for (id, key, blocks) in read {
            let head = self.section_heads.get(key).unwrap_or_default();
            for (backing, rows) in self.session.backings().iter().zip(head) {
                backing.splice_sequence_blocks(seq, blocks.start, blocks.end, rows)?;
            }
            heads.insert(id, key);
        }
        Ok(())
    }

    /// The rows `seq` holds in `blocks` on the head's layers, which must be
    /// `tokens` on each.
    fn rows_of(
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

    /// Quantize `made` at `level`, one launch a layer, and hold each under its
    /// key.
    fn keep_heads(
        &mut self,
        level: u8,
        made: Vec<(HeadKey, Vec<SealedSequence>)>,
    ) -> Result<(), ConversationError> {
        let Some(layers) = made.first().map(|(_, l)| l.len()) else {
            return Ok(());
        };
        let policy = CompressionPolicy::new(level);
        let device = self.session.device().clone();
        let copy_stream = match &device {
            Device::Cuda(d) => d.cuda_stream(),
            _ => {
                return Err(ConversationError::Channel(
                    "section heads are quantized on a CUDA device".into(),
                ))
            }
        };
        let mut kept: Vec<Vec<SealedSequence>> =
            made.iter().map(|_| Vec::with_capacity(layers)).collect();
        for layer in 0..layers {
            let inputs: Vec<&SealedSequence> = made.iter().map(|(_, l)| &l[layer]).collect();
            let out = quantize_sealed_in_place(
                &self.session.backings()[layer],
                &inputs,
                &policy,
                &device,
                &copy_stream,
                &mut self.quantize_pinned_scratch,
            )
            .map_err(ConversationError::Model)?;
            for (head, rows) in kept.iter_mut().zip(out) {
                head.push(rows);
            }
        }
        copy_stream
            .synchronize()
            .map_err(|e| ConversationError::Channel(format!("section heads' quantize: {e}")))?;
        for ((key, _), layers) in made.into_iter().zip(kept) {
            self.section_heads.insert(key, layers);
        }
        Ok(())
    }
}
