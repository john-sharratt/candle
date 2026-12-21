//! A reading slot's first KV layer read as a fresh prefill writes it
//! (`docs/kv_placed_unmask.md` §10).
//!
//! Nothing attends below the first attention layer of a hybrid stack, so the
//! K its first KV layer holds for a token is a function of the tokens before
//! it alone, through the recurrent blocks under it. A placed section's stored
//! K there was computed behind the prefix it was sealed behind; a fresh prefill
//! of the slot's prompt computes it behind what the slot places before it. So
//! once a projection has assembled the slot, its prompt's tokens are run on a
//! scratch sequence through the layers up to and including the first attention
//! layer — a few of the stack's — and the slot's first KV layer is given that
//! pass's K in the dims that never rotate, over a float copy of its chunks
//! ([`ChunkedKvBacking::float_copy_with`]): the stored chunks every other reader
//! shares are never written, and every other layer is as stored.
//!
//! The pass covers the prompt up to its last placed section. A turn is placed
//! with its reasoning windowed out, so its rows are not its token ids in
//! order; a slot with a turn ahead of a placed section is left as stored.
//!
//! The pass's rows are kept on the slot ([`FreshRows`]): a reprojection whose
//! prompt the last pass covers runs none, and writes only the chunks that do
//! not hold the kept K — those the rebuild put back from the store, and those
//! at or past the first row whose prompt changed.
//!
//! [`ChunkedKvBacking::float_copy_with`]: candle_nn::kv_cache::ChunkedKvBacking::float_copy_with

use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use candle_nn::kv_cache::{ChunkValues, KvSide, SealedChunk, N_PALETTE};

use super::layer_zero_parts::pass_parts;
use super::layer_zero_rows::{chunks_to_write, FreshRows};
use super::layer_zero_writes::{layer_zero_writes, row_chunks, rows_per_head, SlotChunk};
use super::*;
use crate::reading_adapter::offset::flat_dims;

/// What the rewrite did to a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LayerZero {
    /// Prompt rows the slot's first KV layer was given.
    pub rows: usize,
    /// Whether the pass ran: `false` when the kept rows covered the prompt.
    pub ran: bool,
    /// The leading rows the prompt shares with the last pass's.
    pub agreed: usize,
    /// The slot's chunks written.
    pub written: usize,
    /// Writes the copy refused: chunks it could not convert, whose bands are
    /// another reader's.
    pub refused: usize,
    /// Where the time went, in milliseconds: the pass, reading the written
    /// chunks' stored K, the copy with its writes, and installing it.
    pub pass_ms: u64,
    pub read_ms: u64,
    pub copy_ms: u64,
    pub install_ms: u64,
}

/// A chunk's identity by its K bands: the same bands, the same key.
fn k_key(chunk: &SealedChunk, n_kv_head: usize) -> u64 {
    let mut h = DefaultHasher::new();
    for head in 0..n_kv_head {
        for p in 0..N_PALETTE {
            chunk.gids.k_gid_pal(head, p).raw().hash(&mut h);
        }
    }
    h.finish()
}

/// The prompt's tokens up to and including its last placed section, from
/// the pieces the assembly placed: glue its own ids, a section its stored
/// ids, a hole none. `None` when nothing is placed, or a turn or the user's
/// message stands ahead of the last section.
fn prompt_tokens(
    conversation: &Conversation,
    pieces: &[AssembledPiece],
    placed: &[PlacedPiece],
) -> Option<(Vec<u32>, Vec<usize>)> {
    let last = pieces
        .iter()
        .rposition(|p| matches!(p, AssembledPiece::Section(_)))?;
    let read = conversation.read();
    let mut tokens = Vec::new();
    let mut starts = Vec::new();
    for (piece, at) in pieces[..=last].iter().zip(placed) {
        let n = at.tokens as usize;
        match piece {
            AssembledPiece::Glue(ids) => tokens.extend_from_slice(&ids[..n.min(ids.len())]),
            AssembledPiece::Section(id) => {
                starts.push(tokens.len());
                let ids = read.section_tokens_of(*id);
                tokens.extend_from_slice(&ids[..n.min(ids.len())]);
            }
            AssembledPiece::Hole(_) => {}
            AssembledPiece::Turn { .. } | AssembledPiece::DeferredUser(_) => return None,
        }
    }
    // The first section reads behind what it was sealed behind; each after it
    // starts the pass's state over, as if it opened the prompt.
    starts.remove(0);
    Some((tokens, starts))
}

/// The first KV layer's K of `tokens` run fresh on a scratch sequence, from
/// an empty recurrent state, through model layers `[0, layer_end)`, in passes
/// of `pass` tokens: each chunk `[head][token][dim]`, in order.
///
/// Each pass's rows are read off the first KV layer as soon as its forward
/// returns. The scratch sequence never reaches the layers past the window, so
/// its offset is never advanced — a forward's entry clamps it to the K/V
/// every layer holds, which is none — and the next pass writes from the
/// layer's start again. What a row's K is does not depend on where it is
/// written, since the stored K is unrotated, but it does depend on the state
/// the passes carry: a model resets that at a wave entering at position 0,
/// so each pass after the first is told to keep it
/// ([`ManagedBatchedModel::keep_carried_state`]) — without that, every pass
/// read its tokens from an empty state, as if the prompt began there.
pub(in crate::scheduler) fn fresh_layer_zero(
    session: &mut BatchedInferenceSession,
    model: &mut Box<dyn ManagedBatchedModel + Send>,
    tokens: &[u32],
    restarts: &[usize],
    layer_end: usize,
    pass: usize,
) -> Result<Vec<ChunkValues>, ConversationError> {
    let seq = session
        .create_sequence()
        .map_err(ConversationError::Model)?;
    let run = (|| -> candle::Result<Vec<ChunkValues>> {
        // Claimed before the forward, as admission claims a turn's: a refusal
        // is this pass's alone.
        model.claim_carried_state(seq)?;
        let mut chunks = Vec::new();
        for (i, at) in pass_parts(tokens.len(), restarts, pass)
            .into_iter()
            .enumerate()
        {
            let part = &tokens[at.rows];
            if i > 0 {
                // Every pass enters at position 0, which a model takes for a
                // sequence starting over and resets its carried state for: the
                // index — describing rows this pass writes over — goes, and
                // the recurrent state and the PLE history are the last pass's,
                // kept unless this pass starts them over.
                model.reset_positional_state(seq)?;
                if !at.restart {
                    model.keep_carried_state(seq)?;
                }
            }
            let input = Tensor::new(part, &Device::Cpu)?.unsqueeze(0)?;
            let mut residual = model.claim_residual(session, part.len())?;
            model.forward_wave(
                session,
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
            let backing = &session.backings()[0];
            let sealed = backing.record_turn(seq)?;
            let written = backing.read_sealed_values(&sealed, KvSide::K)?;
            let rows: usize = written.iter().map(|c| c.tokens).sum();
            if rows != part.len() {
                candle::bail!(
                    "layer zero: a pass of {} tokens left {rows} rows on the first KV layer",
                    part.len()
                );
            }
            chunks.extend(written);
        }
        Ok(chunks)
    })();
    let _ = model.release_sequence(seq);
    let _ = session.free_sequence(seq);
    run.map_err(ConversationError::Model)
}

/// Give `ctx`'s slot, just assembled from `pieces` as `placed` records them,
/// its first KV layer's K as a fresh prefill of its prompt writes it, in the
/// dims that never rotate, from the rows `kept` holds when they cover its
/// prompt and from a pass that replaces them when they do not; `None` for a
/// model whose first KV layer has no recurrent block below it, or a slot the
/// rewrite leaves as stored ([`prompt_tokens`]).
pub(super) fn unmask_layer_zero(
    ctx: &mut ApplyContext<'_>,
    pieces: &[AssembledPiece],
    placed: &[PlacedPiece],
    kept: &mut Option<FreshRows>,
) -> Result<Option<LayerZero>, ConversationError> {
    let props = ctx.model.model_core_properties();
    if !ctx.model.carries_recurrent_state() || props.capture_first == 0 {
        return Ok(None);
    }
    let Some((tokens, restarts)) = prompt_tokens(ctx.conversation, pieces, placed) else {
        return Ok(None);
    };
    let rows = tokens.len();
    let (n_kv_head, head_dim) = {
        let backing = &ctx.session.backings()[0];
        (backing.n_kv_head(), backing.head_dim())
    };
    let flat = flat_dims(props.rotary_pairs, head_dim);
    let agreed = kept.as_ref().map_or(0, |k| k.agreement(&tokens));
    let parent = ctx.parent_id.0;
    let slot = ctx.session.backings()[0]
        .record_turn(parent)
        .map_err(ConversationError::Model)?;
    // Only the chunks holding the prompt's rows are read: one that holds none
    // — a hole's carrier, an empty writer — and what follows the prompt are
    // neither written nor always readable.
    let counts: Vec<usize> = slot.chunks.iter().map(|c| c.token_count.into()).collect();
    let Some(at) = row_chunks(&counts, rows) else {
        return Err(ConversationError::Channel(format!(
            "layer zero: the slot's chunks do not end at the prompt's {rows} rows"
        )));
    };
    let mut spans = Vec::with_capacity(at.len());
    let mut row = 0usize;
    for &i in &at {
        let c = &slot.chunks[i];
        let end = row + usize::from(c.token_count);
        let holds = kept.as_ref().is_some_and(|k| k.holds(k_key(c, n_kv_head)));
        spans.push((row, end, holds));
        row = end;
    }
    let pick = chunks_to_write(&spans, agreed);
    let mut done = LayerZero {
        rows,
        ran: false,
        agreed,
        written: 0,
        refused: 0,
        pass_ms: 0,
        read_ms: 0,
        copy_ms: 0,
        install_ms: 0,
    };
    if pick.is_empty() {
        return Ok(Some(done));
    }
    done.ran = !kept.as_ref().is_some_and(|k| k.covers(&tokens));
    if done.ran {
        let began = Instant::now();
        // Nothing of the slot has changed yet, so a pass that cannot run — its
        // scratch refused the ground for its state — leaves the slot as stored
        // and the turn reads it so.
        let pass = match fresh_layer_zero(
            ctx.session,
            ctx.model,
            &tokens,
            &restarts,
            props.capture_first + 1,
            ctx.max_prefill_pass_tokens,
        ) {
            Ok(pass) => pass,
            Err(e) => {
                tracing::warn!(
                    slot = ctx.parent_id.0,
                    rows,
                    error = %e,
                    "layer zero: the pass did not run, the slot's first KV layer is as stored"
                );
                return Ok(None);
            }
        };
        let pass = rows_per_head(&pass, n_kv_head, head_dim);
        let pass_rows = pass.first().map_or(0, |h| h.len() / head_dim.max(1));
        if pass_rows != rows {
            return Err(ConversationError::Channel(format!(
                "layer zero: the pass wrote {pass_rows} rows of the prompt's {rows}"
            )));
        }
        let next = FreshRows::new(tokens, &pass, &flat, head_dim);
        *kept = Some(match kept.take() {
            Some(old) => old.replaced_by(next),
            None => next,
        });
        done.pass_ms = began.elapsed().as_millis() as u64;
    }
    let Some(fresh) = kept.as_mut() else {
        return Ok(None);
    };
    let backing = &ctx.session.backings()[0];
    let began = Instant::now();
    let picked = SealedSequence {
        chunks: pick.iter().map(|&p| slot.chunks[at[p]].clone()).collect(),
        token_count: pick.iter().map(|&p| spans[p].1 - spans[p].0).sum(),
        ..slot.clone()
    };
    let slot_k = backing
        .read_sealed_values(&picked, KvSide::K)
        .map_err(ConversationError::Model)?;
    let chunks: Vec<SlotChunk> = pick
        .iter()
        .zip(slot_k)
        .map(|(&p, k)| SlotChunk {
            index: at[p],
            first_row: spans[p].0,
            k,
        })
        .collect();
    let writes = layer_zero_writes(&chunks, fresh, n_kv_head, head_dim);
    done.read_ms = began.elapsed().as_millis() as u64;
    let began = Instant::now();
    let (copy, refused) = backing
        .float_copy_with(&slot, &writes)
        .map_err(ConversationError::Model)?;
    done.copy_ms = began.elapsed().as_millis() as u64;
    let began = Instant::now();
    // The chunks holding the kept K from here: every one of the prompt's but a
    // write the copy refused, which still holds another reader's bands.
    let written: HashSet<usize> = writes.iter().map(|w| w.chunk).collect();
    fresh.set_holders(
        at.iter()
            .filter(|&&i| {
                !(written.contains(&i) && copy.chunks[i].gids.is_same_alloc(&slot.chunks[i].gids))
            })
            .map(|&i| k_key(&copy.chunks[i], n_kv_head))
            .collect(),
    );
    // The layer is rebuilt from the copy, chunk for chunk in the same windows,
    // and given back its holes: a rebuilt layer reads every position at its
    // token count until its leads are set, and every other layer — and the
    // index — reads past them.
    let (blocks, leads, pending) = backing
        .position_leads(parent)
        .map_err(ConversationError::Model)?;
    backing
        .truncate_sequence_to_blocks(parent, 0)
        .map_err(ConversationError::Model)?;
    backing
        .inject_sealed_at_tail(parent, &copy)
        .map_err(ConversationError::Model)?;
    backing
        .set_position_leads(parent, blocks, &leads, pending)
        .map_err(ConversationError::Model)?;
    done.install_ms = began.elapsed().as_millis() as u64;
    done.written = writes.len() - refused;
    done.refused = refused;
    Ok(Some(done))
}
