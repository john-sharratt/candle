//! A reading slot's first KV layer corrected by the reading cascade
//! (`docs/kv_placed_unmask.md` §12), and the pass that writes it as a fresh
//! prefill would, which the cascade's calibration fits it to.
//!
//! Nothing attends below the first attention layer of a hybrid stack, so the
//! K its first KV layer holds for a token is a function of the tokens before
//! it alone, through the recurrent blocks under it. A placed section's stored
//! K there was computed behind the prefix it was sealed behind. Once a
//! projection has assembled the slot, every placed section but the first —
//! which was sealed behind what it is read behind — is corrected in prompt
//! order by the installed cascade ([`CascadeMap`]): a low-rank bilinear map of
//! each row's stored K, V and next-layer K and of its section's context, the
//! corrections before it read corrected. The rows are read off the slot, the
//! products run on the model's device, and the slot's first KV layer takes
//! the corrected K in the dims that never rotate over a float copy of its
//! chunks ([`ChunkedKvBacking::float_copy_with`]): the stored chunks every
//! other reader shares are never written, and every other layer is as
//! stored. With no cascade installed the slot is left as stored.
//!
//! A slot with a turn ahead of a placed section is left as stored: a turn is
//! placed with its reasoning windowed out, so its rows are not its ids in
//! order.
//!
//! [`ChunkedKvBacking::float_copy_with`]: candle_nn::kv_cache::ChunkedKvBacking::float_copy_with

use candle_nn::kv_cache::{ChunkValues, KvSide};

use super::layer_zero_writes::{corrected_writes, row_chunks, rows_per_head, SlotChunk};
use super::*;
use crate::reading_adapter::offset::flat_dims;
use crate::reading_adapter::runoff::{CascadeMap, DrawRows, PlacedRows, SectionAux};

/// What the correction did to a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LayerZero {
    /// Prompt rows the slot's first KV layer holds.
    pub rows: usize,
    /// Placed sections corrected.
    pub sections: usize,
    /// The slot's chunks written.
    pub written: usize,
    /// Writes the copy refused: chunks it could not convert, whose bands are
    /// another reader's.
    pub refused: usize,
    /// Where the time went, in milliseconds: reading the slot's rows, the
    /// cascade's products, the copy with its writes, and installing it.
    pub read_ms: u64,
    pub correct_ms: u64,
    pub copy_ms: u64,
    pub install_ms: u64,
}

/// The prompt's tokens up to and including its last placed section, and each
/// placed section's prompt rows `[start, end)`, from the pieces the assembly
/// placed: glue its own ids, a section its stored ids, a hole none. `None`
/// when nothing is placed, or a turn or the user's message stands ahead of
/// the last section.
fn prompt_sections(
    conversation: &Conversation,
    pieces: &[AssembledPiece],
    placed: &[PlacedPiece],
) -> Option<(Vec<u32>, Vec<(usize, usize)>)> {
    let last = pieces
        .iter()
        .rposition(|p| matches!(p, AssembledPiece::Section(_)))?;
    let read = conversation.read();
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    for (piece, at) in pieces[..=last].iter().zip(placed) {
        let n = at.tokens as usize;
        match piece {
            AssembledPiece::Glue(ids) => tokens.extend_from_slice(&ids[..n.min(ids.len())]),
            AssembledPiece::Section(id) => {
                let ids = read.section_tokens_of(*id);
                let start = tokens.len();
                tokens.extend_from_slice(&ids[..n.min(ids.len())]);
                spans.push((start, tokens.len()));
            }
            AssembledPiece::Hole(_) => {}
            AssembledPiece::Turn { .. } | AssembledPiece::DeferredUser(_) => return None,
        }
    }
    Some((tokens, spans))
}

/// The first KV layer's K of `tokens` run fresh on a scratch sequence, from
/// an empty recurrent state, through model layers `[0, layer_end)`, in passes
/// of `pass` tokens: each chunk `[head][token][dim]`, in order — the
/// reference the cascade's calibration fits it to.
///
/// Each pass's rows are read off the first KV layer as soon as its forward
/// returns. The scratch sequence never reaches the layers past the window, so
/// its offset is never advanced — a forward's entry clamps it to the K/V
/// every layer holds, which is none — and the next pass writes from the
/// layer's start again. What a row's K is does not depend on where it is
/// written, since the stored K is unrotated, but it does depend on the state
/// the passes carry: a model resets that at a wave entering at position 0,
/// so each pass after the first is told to keep it
/// ([`ManagedBatchedModel::keep_carried_state`]).
pub(in crate::scheduler) fn fresh_layer_zero(
    session: &mut BatchedInferenceSession,
    model: &mut Box<dyn ManagedBatchedModel + Send>,
    tokens: &[u32],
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
        for (i, part) in tokens.chunks(pass.max(1)).enumerate() {
            if i > 0 {
                // Every pass enters at position 0, which a model takes for a
                // sequence starting over and resets its carried state for: the
                // recurrent state and the PLE history this pass reads are the
                // last pass's, so they are kept, and the index — describing
                // rows this pass writes over — goes.
                model.reset_positional_state(seq)?;
                model.keep_carried_state(seq)?;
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

/// The prompt's rows of `side` on KV layer `layer` of slot `parent`, per head
/// `[row·d]`, and the chunks they lie in; `None` when the layer's chunks do
/// not end at the prompt's `rows`.
fn slot_rows(
    ctx: &ApplyContext<'_>,
    layer: usize,
    side: KvSide,
    rows: usize,
) -> Result<(Vec<Vec<f32>>, Vec<SlotChunk>), ConversationError> {
    let backing = &ctx.session.backings()[layer];
    let slot = backing
        .record_turn(ctx.parent_id.0)
        .map_err(ConversationError::Model)?;
    let counts: Vec<usize> = slot.chunks.iter().map(|c| c.token_count.into()).collect();
    let at = row_chunks(&counts, rows).ok_or_else(|| {
        ConversationError::Channel(format!(
            "layer zero: KV layer {layer}'s chunks do not end at the prompt's {rows} rows"
        ))
    })?;
    // Only the chunks holding the prompt's rows are read: one that holds none
    // — a hole's carrier, an empty writer — and what follows the prompt are
    // neither written nor always readable.
    let held = SealedSequence {
        chunks: at.iter().map(|&i| slot.chunks[i].clone()).collect(),
        token_count: rows,
        ..slot.clone()
    };
    let values = backing
        .read_sealed_values(&held, side)
        .map_err(ConversationError::Model)?;
    let mut chunks = Vec::with_capacity(at.len());
    let mut row = 0usize;
    for (&index, c) in at.iter().zip(&values) {
        chunks.push(SlotChunk {
            index,
            first_row: row,
            tokens: c.tokens,
        });
        row += c.tokens;
    }
    Ok((
        rows_per_head(&values, backing.n_kv_head(), backing.head_dim()),
        chunks,
    ))
}

/// Correct `ctx`'s slot, just assembled from `pieces` as `placed` records
/// them, by `cascade`: every placed section but the first given its corrected
/// first-KV-layer K in the dims that never rotate. `None` with no cascade,
/// for a model whose first KV layer has no recurrent block below it, or a
/// slot the correction leaves as stored ([`prompt_sections`]).
pub(super) fn correct_layer_zero(
    ctx: &mut ApplyContext<'_>,
    pieces: &[AssembledPiece],
    placed: &[PlacedPiece],
    cascade: Option<&CascadeMap>,
) -> Result<Option<LayerZero>, ConversationError> {
    let Some(map) = cascade else {
        return Ok(None);
    };
    let props = ctx.model.model_core_properties();
    if !ctx.model.carries_recurrent_state() || props.capture_first == 0 {
        return Ok(None);
    }
    let Some((tokens, spans)) = prompt_sections(ctx.conversation, pieces, placed) else {
        return Ok(None);
    };
    if spans.len() < 2 {
        return Ok(None);
    }
    let rows = tokens.len();
    let (n_kv_head, d) = {
        let backing = &ctx.session.backings()[0];
        (backing.n_kv_head(), backing.head_dim())
    };
    if (map.n_kv_head(), map.head_dim()) != (n_kv_head, d) {
        tracing::warn!(
            slot = ctx.parent_id.0,
            "layer zero: the installed cascade was fitted for {} heads of {}, the slot holds \
             {n_kv_head} of {d}; the slot's first KV layer is as stored",
            map.n_kv_head(),
            map.head_dim()
        );
        return Ok(None);
    }
    let began = Instant::now();
    let (k0, chunks) = slot_rows(ctx, 0, KvSide::K, rows)?;
    let aux_rows = if map.config().aux {
        Some((
            slot_rows(ctx, 0, KvSide::V, rows)?.0,
            slot_rows(ctx, 1, KvSide::K, rows)?.0,
        ))
    } else {
        None
    };
    let read_ms = began.elapsed().as_millis() as u64;
    let began = Instant::now();
    let section_of = |heads: &[Vec<f32>], (a, b): (usize, usize)| -> Vec<Vec<f32>> {
        heads.iter().map(|h| h[a * d..b * d].to_vec()).collect()
    };
    let placed_rows: Vec<PlacedRows> = spans
        .iter()
        .enumerate()
        .map(|(i, &span)| PlacedRows {
            start: span.0,
            rows: span.1 - span.0,
            corrected: i > 0,
            stored: section_of(&k0, span),
        })
        .collect();
    // The stored rows stand in as the reference: the correction reads none.
    let mut held: Vec<Vec<f32>> = vec![Vec::new(); n_kv_head];
    for &span in &spans[1..] {
        for (out, rows) in held.iter_mut().zip(section_of(&k0, span)) {
            out.extend(rows);
        }
    }
    let flat = flat_dims(props.rotary_pairs, d);
    let draw = DrawRows::new(n_kv_head, d, flat, tokens, placed_rows, &held)
        .map_err(|e| ConversationError::Channel(format!("layer zero: {e:#}")))?;
    let aux: Option<Vec<SectionAux>> = aux_rows.map(|(v0, k1)| {
        spans[1..]
            .iter()
            .map(|&span| SectionAux {
                v0: section_of(&v0, span),
                k1: section_of(&k1, span),
            })
            .collect()
    });
    let corrected = map
        .predict(&draw, aux.as_deref(), None, ctx.model.device())
        .map_err(|e| ConversationError::Channel(format!("layer zero: the cascade: {e:#}")))?;
    let mut prompt_k = k0;
    for (&(a, b), section) in spans[1..].iter().zip(&corrected) {
        for (out, rows) in prompt_k.iter_mut().zip(section) {
            out[a * d..b * d].copy_from_slice(rows);
        }
    }
    let correct_ms = began.elapsed().as_millis() as u64;
    let writes = corrected_writes(&chunks, &prompt_k, &spans[1..], d);
    let parent = ctx.parent_id.0;
    let backing = &ctx.session.backings()[0];
    let slot = backing
        .record_turn(parent)
        .map_err(ConversationError::Model)?;
    let began = Instant::now();
    let (copy, refused) = backing
        .float_copy_with(&slot, &writes)
        .map_err(ConversationError::Model)?;
    let copy_ms = began.elapsed().as_millis() as u64;
    let began = Instant::now();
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
        sections: spans.len() - 1,
        written: writes.len() - refused,
        refused,
        read_ms,
        correct_ms,
        copy_ms,
        install_ms: began.elapsed().as_millis() as u64,
    }))
}
