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
//! [`ChunkedKvBacking::float_copy_with`]: candle_nn::kv_cache::ChunkedKvBacking::float_copy_with

use candle_nn::kv_cache::{ChunkValues, KvSide};

use super::layer_zero_writes::{layer_zero_writes, row_chunks, rows_per_head};
use super::*;
use crate::reading_adapter::offset::flat_dims;

/// What the rewrite did to a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LayerZero {
    /// Prompt rows the pass ran.
    pub rows: usize,
    /// The slot's chunks written.
    pub written: usize,
    /// Writes the copy refused: chunks already float in the slot, which
    /// hold the pass's K from an earlier projection.
    pub refused: usize,
}

/// The prompt's tokens up to and including its last placed section, from
/// the pieces the assembly placed: glue its own ids, a section its stored
/// ids, a hole none. `None` when nothing is placed, or a turn or the user's
/// message stands ahead of the last section.
fn prompt_tokens(
    conversation: &Conversation,
    pieces: &[AssembledPiece],
    placed: &[PlacedPiece],
) -> Option<Vec<u32>> {
    let last = pieces
        .iter()
        .rposition(|p| matches!(p, AssembledPiece::Section(_)))?;
    let read = conversation.read();
    let mut tokens = Vec::new();
    for (piece, at) in pieces[..=last].iter().zip(placed) {
        let n = at.tokens as usize;
        match piece {
            AssembledPiece::Glue(ids) => tokens.extend_from_slice(&ids[..n.min(ids.len())]),
            AssembledPiece::Section(id) => {
                let ids = read.section_tokens_of(*id);
                tokens.extend_from_slice(&ids[..n.min(ids.len())]);
            }
            AssembledPiece::Hole(_) => {}
            AssembledPiece::Turn { .. } | AssembledPiece::DeferredUser(_) => return None,
        }
    }
    Some(tokens)
}

/// The first KV layer's K of `tokens` run fresh on a scratch sequence
/// through model layers `[0, layer_end)`, in passes of `pass` tokens: each
/// chunk `[head][token][dim]`, in order.
///
/// Each pass's rows are read off the first KV layer as soon as its forward
/// returns. The scratch sequence never reaches the layers past the window, so
/// its offset is never advanced — a forward's entry clamps it to the K/V
/// every layer holds, which is none — and the next pass writes from the
/// layer's start again. What a row's K is does not depend on where it is
/// written: the recurrent state the passes carry is the sequence's, and the
/// stored K is unrotated.
fn fresh_layer_zero(
    ctx: &mut ApplyContext<'_>,
    tokens: &[u32],
    layer_end: usize,
    pass: usize,
) -> Result<Vec<ChunkValues>, ConversationError> {
    let seq = ctx
        .session
        .create_sequence()
        .map_err(ConversationError::Model)?;
    let run = (|| -> candle::Result<Vec<ChunkValues>> {
        let mut chunks = Vec::new();
        for part in tokens.chunks(pass.max(1)) {
            let input = Tensor::new(part, &Device::Cpu)?.unsqueeze(0)?;
            let mut residual = ctx.model.claim_residual(ctx.session, part.len())?;
            ctx.model.forward_wave(
                ctx.session,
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
            let backing = &ctx.session.backings()[0];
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
    let _ = ctx.model.release_sequence(seq);
    let _ = ctx.session.free_sequence(seq);
    run.map_err(ConversationError::Model)
}

/// Give `ctx`'s slot, just assembled from `pieces` as `placed` records them,
/// its first KV layer's K as a fresh prefill of its prompt writes it, in the
/// dims that never rotate; `None` for a model whose first KV layer has no
/// recurrent block below it, or a slot the rewrite leaves as stored
/// ([`prompt_tokens`]).
pub(super) fn unmask_layer_zero(
    ctx: &mut ApplyContext<'_>,
    pieces: &[AssembledPiece],
    placed: &[PlacedPiece],
) -> Result<Option<LayerZero>, ConversationError> {
    let props = ctx.model.model_core_properties();
    if !ctx.model.carries_recurrent_state() || props.capture_first == 0 {
        return Ok(None);
    }
    let Some(tokens) = prompt_tokens(ctx.conversation, pieces, placed) else {
        return Ok(None);
    };
    let rows = tokens.len();
    let fresh = fresh_layer_zero(
        ctx,
        &tokens,
        props.capture_first + 1,
        ctx.max_prefill_pass_tokens,
    )?;
    let parent = ctx.parent_id.0;
    let backing = &ctx.session.backings()[0];
    let (n_kv_head, head_dim) = (backing.n_kv_head(), backing.head_dim());
    let fresh_rows = rows_per_head(&fresh, n_kv_head, head_dim);
    let pass_rows = fresh_rows.first().map_or(0, |h| h.len() / head_dim.max(1));
    if pass_rows != rows {
        return Err(ConversationError::Channel(format!(
            "layer zero: the pass wrote {pass_rows} rows of the prompt's {rows}"
        )));
    }
    let slot = backing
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
    let prompt = SealedSequence {
        chunks: at.iter().map(|&i| slot.chunks[i].clone()).collect(),
        token_count: rows,
        ..slot.clone()
    };
    let slot_k = backing
        .read_sealed_values(&prompt, KvSide::K)
        .map_err(ConversationError::Model)?;
    let flat = flat_dims(props.rotary_pairs, head_dim);
    let mut writes = layer_zero_writes(&slot_k, &fresh_rows, rows, &flat, head_dim);
    for w in &mut writes {
        w.chunk = at[w.chunk];
    }
    let (copy, refused) = backing
        .float_copy_with(&slot, &writes)
        .map_err(ConversationError::Model)?;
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
    Ok(Some(LayerZero {
        rows,
        written: writes.len() - refused,
        refused,
    }))
}
