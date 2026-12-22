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

use std::sync::Arc;

use candle_nn::kv_cache::{ChunkValues, ChunkedKvBacking, KvSide, SealedChunk, N_PALETTE};

use super::layer_standalone::{prefill_alone, standalone_writes, LayerChunk};
use super::layer_zero_arm::{file_restarts, quantize_flat, row_depths, stitch_by_depth};
use super::layer_zero_parts::pass_parts;
use super::layer_zero_rows::{chunks_to_write, FreshRows};
use super::layer_zero_writes::{layer_zero_writes, row_chunks, rows_per_head, SlotChunk};
use super::*;
use crate::reading_adapter::arm::{ReadingArm, Restart};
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
    /// The writes laid over the layers the arm takes a standalone prefill's
    /// parts at, and how long those layers took, their prefills included.
    pub standalone_written: usize,
    pub standalone_ms: u64,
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
) -> Option<PromptRows> {
    let last = pieces
        .iter()
        .rposition(|p| matches!(p, AssembledPiece::Section(_)))?;
    let read = conversation.read();
    let mut rows = PromptRows::default();
    for (piece, at) in pieces[..=last].iter().zip(placed) {
        let n = at.tokens as usize;
        match piece {
            AssembledPiece::Glue(ids) => rows.tokens.extend_from_slice(&ids[..n.min(ids.len())]),
            AssembledPiece::Section(id) => {
                let ids = read.section_tokens_of(*id);
                let n = n.min(ids.len());
                rows.sections.push((*id, rows.tokens.len(), n));
                rows.tokens.extend_from_slice(&ids[..n]);
            }
            AssembledPiece::Hole(_) => {}
            AssembledPiece::Turn { .. } | AssembledPiece::DeferredUser(_) => return None,
        }
    }
    Some(rows)
}

/// A slot's prompt up to its last placed section: its tokens, and each
/// placed section's id, first row and rows placed.
#[derive(Default)]
struct PromptRows {
    tokens: Vec<u32>,
    sections: Vec<(SectionId, usize, usize)>,
}

impl PromptRows {
    fn starts(&self) -> Vec<usize> {
        self.sections.iter().map(|&(_, s, _)| s).collect()
    }

    /// Each prompt row's section, by its index in `sections`, and its row in
    /// it; `None` for glue.
    fn row_sections(&self) -> Vec<Option<(usize, usize)>> {
        let mut out = vec![None; self.tokens.len()];
        for (i, &(_, start, n)) in self.sections.iter().enumerate() {
            for o in 0..n {
                out[start + o] = Some((i, o));
            }
        }
        out
    }
}

/// The file a section's text opens naming (`file=<path>`), from its first
/// tokens; empty when it names none.
fn section_file(tokenizer: &tokenizers::Tokenizer, ids: &[u32]) -> String {
    let head = tokenizer
        .decode(&ids[..ids.len().min(64)], false)
        .unwrap_or_default();
    head.split("file=")
        .nth(1)
        .map(|rest| {
            rest.split(|c: char| c.is_whitespace() || c == '`' || c == '"')
                .next()
                .unwrap_or_default()
                .to_string()
        })
        .unwrap_or_default()
}

/// The first KV layer's pass under `arm`'s restarts and start state, per
/// head `[row·head_dim]`.
#[allow(clippy::too_many_arguments)]
fn arm_pass(
    session: &mut BatchedInferenceSession,
    model: &mut Box<dyn ManagedBatchedModel + Send>,
    tokens: &[u32],
    restarts: &[usize],
    from_prompt: bool,
    layer_end: usize,
    pass: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Vec<Vec<f32>>, ConversationError> {
    if !from_prompt || restarts.is_empty() {
        let chunks = fresh_layer_zero(session, model, tokens, restarts, layer_end, pass)?;
        return Ok(rows_per_head(&chunks, n_kv_head, head_dim));
    }
    // Every restart starts from the state the prompt ahead of the first leaves:
    // each segment run behind that prompt again, its own rows kept.
    let prompt = &tokens[..restarts[0]];
    let mut out = vec![Vec::new(); n_kv_head];
    let mut bounds = restarts.to_vec();
    bounds.push(tokens.len());
    if !prompt.is_empty() {
        let chunks = fresh_layer_zero(session, model, prompt, &[], layer_end, pass)?;
        for (h, rows) in rows_per_head(&chunks, n_kv_head, head_dim)
            .into_iter()
            .enumerate()
        {
            out[h].extend(rows);
        }
    }
    for w in bounds.windows(2) {
        let segment = &tokens[w[0]..w[1]];
        let mut run = prompt.to_vec();
        run.extend_from_slice(segment);
        let chunks = fresh_layer_zero(session, model, &run, &[], layer_end, pass)?;
        for (h, rows) in rows_per_head(&chunks, n_kv_head, head_dim)
            .into_iter()
            .enumerate()
        {
            out[h].extend_from_slice(&rows[prompt.len() * head_dim..]);
        }
    }
    Ok(out)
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
    let Some(prompt) = prompt_tokens(ctx.conversation, pieces, placed) else {
        return Ok(None);
    };
    let arm = ctx.reading_arm.clone();
    let (n_kv_head, head_dim) = {
        let backing = &ctx.session.backings()[0];
        (backing.n_kv_head(), backing.head_dim())
    };
    let flat = flat_dims(props.rotary_pairs, head_dim);
    let first = if arm.restart == Restart::Stored {
        None
    } else {
        first_layer(ctx, &prompt, &arm, kept, &flat, n_kv_head, head_dim)?
    };
    if !arm.needs_standalone() {
        return Ok(first);
    }
    let began = Instant::now();
    let written = standalone_layers(ctx, &prompt, &arm, &flat, n_kv_head, head_dim)?;
    let mut done = first.unwrap_or(LayerZero {
        rows: prompt.tokens.len(),
        ran: false,
        agreed: 0,
        written: 0,
        refused: 0,
        pass_ms: 0,
        read_ms: 0,
        copy_ms: 0,
        install_ms: 0,
        standalone_written: 0,
        standalone_ms: 0,
    });
    done.standalone_written = written;
    done.standalone_ms = began.elapsed().as_millis() as u64;
    Ok(Some(done))
}

/// Every layer `arm` takes a standalone prefill's parts at, laid over a
/// float copy of the slot's: each placed section prefilled alone once and
/// kept by section, and its rows written over the slot's where the arm names.
/// The writes made.
fn standalone_layers(
    ctx: &mut ApplyContext<'_>,
    prompt: &PromptRows,
    arm: &ReadingArm,
    flat: &[bool],
    n_kv_head: usize,
    head_dim: usize,
) -> Result<usize, ConversationError> {
    let n_layers = ctx.model.model_core_properties().num_layers;
    let mut sections = Vec::with_capacity(prompt.sections.len());
    for &(id, _, _) in &prompt.sections {
        if let Some(s) = ctx.standalone.get(id) {
            sections.push(s);
            continue;
        }
        let ids = ctx.conversation.read().section_tokens_of(id);
        let s = Arc::new(prefill_alone(
            ctx.session,
            ctx.model,
            &ids,
            n_layers,
            ctx.max_prefill_pass_tokens,
        )?);
        ctx.standalone.put(id, Arc::clone(&s));
        sections.push(s);
    }
    let row_sections = prompt.row_sections();
    let rows = prompt.tokens.len();
    let mut written = 0;
    for layer in 0..ctx.session.backings().len() {
        let Some(take) = arm.take(layer) else {
            continue;
        };
        if sections.iter().any(|s| s.k.len() <= layer) {
            continue;
        }
        let backing = &ctx.session.backings()[layer];
        let slot = backing
            .record_turn(ctx.parent_id.0)
            .map_err(ConversationError::Model)?;
        let counts: Vec<usize> = slot.chunks.iter().map(|c| c.token_count.into()).collect();
        let Some(at) = row_chunks(&counts, rows) else {
            return Err(ConversationError::Channel(format!(
                "standalone: layer {layer}'s chunks do not end at the prompt's {rows} rows"
            )));
        };
        let picked = SealedSequence {
            chunks: at.iter().map(|&i| slot.chunks[i].clone()).collect(),
            token_count: rows,
            ..slot.clone()
        };
        let read = |side| {
            backing
                .read_sealed_values(&picked, side)
                .map_err(ConversationError::Model)
        };
        let ks = if take.k_flat || take.k_rotary {
            Some(read(KvSide::K)?)
        } else {
            None
        };
        let vs = if take.v { Some(read(KvSide::V)?) } else { None };
        let mut first_row = 0usize;
        let chunks: Vec<LayerChunk> = at
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let tokens = usize::from(slot.chunks[i].token_count);
                let c = LayerChunk {
                    index: i,
                    first_row,
                    tokens,
                    k: ks.as_ref().map(|k| k[j].clone()),
                    v: vs.as_ref().map(|v| v[j].clone()),
                };
                first_row += tokens;
                c
            })
            .collect();
        let writes = standalone_writes(
            &chunks,
            &row_sections,
            &sections,
            layer,
            take,
            arm.quant,
            flat,
            n_kv_head,
            head_dim,
        );
        let (copy, refused) = backing
            .float_copy_with(&slot, &writes)
            .map_err(ConversationError::Model)?;
        install_copy(backing, ctx.parent_id, &copy)?;
        written += writes.len() - refused;
    }
    Ok(written)
}

/// `copy` installed as `parent`'s layer on `backing`, chunk for chunk in the
/// same windows, and given back its holes: a rebuilt layer reads every
/// position at its token count until its leads are set, and every other layer
/// — and the index — reads past them.
fn install_copy(
    backing: &ChunkedKvBacking,
    parent: SequenceId,
    copy: &SealedSequence,
) -> Result<(), ConversationError> {
    let parent = parent.0;
    let (blocks, leads, pending) = backing
        .position_leads(parent)
        .map_err(ConversationError::Model)?;
    backing
        .truncate_sequence_to_blocks(parent, 0)
        .map_err(ConversationError::Model)?;
    backing
        .inject_sealed_at_tail(parent, copy)
        .map_err(ConversationError::Model)?;
    backing
        .set_position_leads(parent, blocks, &leads, pending)
        .map_err(ConversationError::Model)
}

/// The first KV layer given `arm`'s pass in the flat dims, from the rows
/// `kept` holds when they cover the prompt and from a pass that replaces them
/// when they do not.
#[allow(clippy::too_many_arguments)]
fn first_layer(
    ctx: &mut ApplyContext<'_>,
    prompt: &PromptRows,
    arm: &ReadingArm,
    kept: &mut Option<FreshRows>,
    flat: &[bool],
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Option<LayerZero>, ConversationError> {
    let props = ctx.model.model_core_properties();
    let tokens = prompt.tokens.clone();
    let rows = tokens.len();
    let starts = prompt.starts();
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
        standalone_written: 0,
        standalone_ms: 0,
    };
    if pick.is_empty() {
        return Ok(Some(done));
    }
    done.ran = !kept.as_ref().is_some_and(|k| k.covers(&tokens));
    if done.ran {
        let began = Instant::now();
        let restarts_of = |r: Restart| -> Vec<usize> {
            match r {
                Restart::Stored | Restart::Never => Vec::new(),
                Restart::Section => starts.clone(),
                Restart::File => {
                    let read = ctx.conversation.read();
                    let files: Vec<String> = prompt
                        .sections
                        .iter()
                        .map(|&(id, _, _)| section_file(ctx.tokenizer, &read.section_tokens_of(id)))
                        .collect();
                    file_restarts(&starts, &files)
                }
            }
        };
        let main = restarts_of(arm.restart);
        let layer_end = props.capture_first + 1;
        let budget = ctx.max_prefill_pass_tokens;
        // Nothing of the slot has changed yet, so a pass that cannot run — its
        // scratch refused the ground for its state — leaves the slot as stored
        // and the turn reads it so.
        let run = (|| -> Result<Vec<Vec<f32>>, ConversationError> {
            let main = arm_pass(
                ctx.session,
                ctx.model,
                &tokens,
                &main,
                arm.from_prompt,
                layer_end,
                budget,
                n_kv_head,
                head_dim,
            )?;
            let Some(stitch) = arm.stitch else {
                return Ok(main);
            };
            let carried = arm_pass(
                ctx.session,
                ctx.model,
                &tokens,
                &[],
                false,
                layer_end,
                budget,
                n_kv_head,
                head_dim,
            )?;
            let depths = row_depths(rows, &starts);
            Ok(if stitch.restarted_head {
                stitch_by_depth(&main, &carried, &depths, stitch.rows, head_dim)
            } else {
                stitch_by_depth(&carried, &main, &depths, stitch.rows, head_dim)
            })
        })();
        let mut pass = match run {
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
        if let Some(q) = arm.quant {
            quantize_flat(&mut pass, flat, head_dim, q);
        }
        let pass_rows = pass.first().map_or(0, |h| h.len() / head_dim.max(1));
        if pass_rows != rows {
            return Err(ConversationError::Channel(format!(
                "layer zero: the pass wrote {pass_rows} rows of the prompt's {rows}"
            )));
        }
        let next = FreshRows::new(tokens, &pass, flat, head_dim);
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
    install_copy(backing, ctx.parent_id, &copy)?;
    done.install_ms = began.elapsed().as_millis() as u64;
    done.written = writes.len() - refused;
    done.refused = refused;
    Ok(Some(done))
}
