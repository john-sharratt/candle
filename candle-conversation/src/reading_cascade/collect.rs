//! A calibration draw's rows read off the engine: every placed section's
//! stored first-KV-layer K from its residence, with its V there and its K at
//! the next KV layer, and the pass of the whole prompt's first KV layer as
//! the reference the cascade is fitted to.

use super::draw_rows::{DrawRows, PlacedRows};
use super::placed::{corrected, flat_dims, placed, section_rows};
use super::splice::splice;
use crate::projection::SectionId;
use crate::{
    piece_chunks, ChunkValues, ConversationEngine, KvSide, PieceKind, PromptDump, SlotLayout,
};

/// What else a slot stores for a corrected section's rows, beside its first
/// KV layer's K: per head `[row·d]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionAux {
    /// The first KV layer's V.
    pub v0: Vec<Vec<f32>>,
    /// The second KV layer's K.
    pub k1: Vec<Vec<f32>>,
}

/// A draw's rows, read off its sealed slot alone.
#[derive(Debug, Clone, PartialEq)]
pub struct SealedRows {
    /// The corrected sections' rows, the pass of the whole prompt their
    /// reference.
    pub draw: DrawRows,
    /// Per corrected section, what else the slot stores for its rows.
    pub aux: Vec<SectionAux>,
    /// Each corrected section's `(first, end)` chunks on the sealed slot.
    pub ranges: Vec<(usize, usize)>,
    /// The reference pass's tokens and time.
    pub pass_tokens: usize,
    pub pass_ms: u64,
}

/// Section `id`'s first `rows` rows of `side` at KV layer `layer`, as stored,
/// per head `[row·d]`.
fn stored_side(
    engine: &ConversationEngine,
    id: u32,
    layer: usize,
    side: KvSide,
    rows: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let v = engine
        .read_section_values(SectionId::new(id), layer, side)
        .map_err(|e| anyhow::anyhow!("section {id}'s stored {side:?} at KV layer {layer}: {e}"))?;
    let (h, d) = (v.n_kv_head, v.head_dim);
    let chunks = v.chunks.len();
    let all = section_rows(&v.chunks, (0, chunks), h, d)?;
    all.into_iter()
        .map(|head| {
            head.get(..rows * d)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| anyhow::anyhow!("section {id} stores fewer than {rows} rows"))
        })
        .collect()
}

/// A draw's rows of the prompt `dump`, laid out on the sealed slot `layout`:
/// the placed sections' stored K as their residences hold it, and the pass of
/// the whole prompt (`docs/kv_placed_unmask.md` §10) as the reference.
pub fn sealed_rows(
    engine: &ConversationEngine,
    dump: &PromptDump,
    layout: &SlotLayout,
) -> anyhow::Result<SealedRows> {
    let (pairs, _) = engine
        .rotary()
        .ok_or_else(|| anyhow::anyhow!("this model does not report its rotary pairs"))?;
    let pieces: Vec<_> = dump
        .pieces
        .iter()
        .filter(|p| !p.token_ids.is_empty())
        .collect();
    let mut shape = None;
    let mut prompt = Vec::new();
    let mut placed_rows = Vec::new();
    let mut aux = Vec::new();
    for p in &pieces {
        if placed(p.kind) {
            let id = p
                .section_id
                .ok_or_else(|| anyhow::anyhow!("a placed piece {:?} names no section", p.name))?;
            let stored = engine
                .read_section_values(SectionId::new(id), 0, KvSide::K)
                .map_err(|e| anyhow::anyhow!("section {id}'s stored K: {e}"))?;
            let (h, d) = *shape.get_or_insert((stored.n_kv_head, stored.head_dim));
            let chunks = stored.chunks.len();
            let rows = p.token_ids.len();
            let corrected = !placed_rows.is_empty();
            if corrected {
                aux.push(SectionAux {
                    v0: stored_side(engine, id, 0, KvSide::V, rows)?,
                    k1: stored_side(engine, id, 1, KvSide::K, rows)?,
                });
            }
            placed_rows.push(PlacedRows {
                start: prompt.len(),
                rows,
                corrected,
                stored: section_rows(&stored.chunks, (0, chunks), h, d)?,
            });
        }
        prompt.extend_from_slice(&p.token_ids);
    }
    let (h, d) = shape.ok_or_else(|| anyhow::anyhow!("the prompt places no section"))?;
    // The stored rows stand in as the reference until the pass replaces them.
    let mut held: Vec<Vec<f32>> = vec![Vec::new(); h];
    for p in placed_rows.iter().filter(|p| p.corrected) {
        for (out, rows) in held.iter_mut().zip(&p.stored) {
            out.extend_from_slice(&rows[..p.rows * d]);
        }
    }
    let mut draw = DrawRows::new(h, d, flat_dims(pairs, d), prompt, placed_rows, &held)?;
    let pass = full_arm(engine, &draw)?;
    draw.rebase(pass.rows)?;
    let tokens: Vec<usize> = pieces.iter().map(|p| p.token_ids.len()).collect();
    let cuts = piece_chunks(&layout.chunks, &tokens)
        .map_err(|e| anyhow::anyhow!("the sealed slot's pieces: {e}"))?;
    let kinds: Vec<PieceKind> = pieces.iter().map(|p| p.kind).collect();
    Ok(SealedRows {
        draw,
        aux,
        ranges: corrected(&kinds).into_iter().map(|i| cuts[i]).collect(),
        pass_tokens: pass.tokens,
        pass_ms: pass.ms,
    })
}

/// The reference pass: every corrected section's rows (per section, per head
/// `[row·d]`), the tokens it ran, and the milliseconds it took.
#[derive(Debug, Clone, PartialEq)]
pub struct PassArm {
    pub rows: Vec<Vec<Vec<f32>>>,
    pub tokens: usize,
    pub ms: u64,
}

/// One window's rows per head, `[row·d]`.
fn per_head(chunks: &[ChunkValues], n_kv_head: usize, d: usize) -> anyhow::Result<Vec<Vec<f32>>> {
    section_rows(chunks, (0, chunks.len()), n_kv_head, d)
}

/// The pass of `docs/kv_placed_unmask.md` §10: the prompt up to its last
/// corrected section's end in one window from its start, each section's
/// flat dims taken from it.
pub fn full_arm(engine: &ConversationEngine, draw: &DrawRows) -> anyhow::Result<PassArm> {
    let (h, d) = (draw.n_kv_head, draw.head_dim);
    let end = draw.sections.last().map_or(0, |s| s.start + s.rows);
    let (out, ms) = engine
        .layer_zero_windows(vec![draw.prompt[..end].to_vec()])
        .map_err(|e| anyhow::anyhow!("the full pass: {e}"))?;
    let chunks = out
        .first()
        .ok_or_else(|| anyhow::anyhow!("the full pass ran no window"))?;
    let win = per_head(chunks, h, d)?;
    let rows = draw
        .sections
        .iter()
        .map(|s| {
            (0..h)
                .map(|k| {
                    let upto = win[k]
                        .get(..(s.start + s.rows) * d)
                        .ok_or_else(|| anyhow::anyhow!("the full pass ends before a section"))?;
                    splice(&s.stored[k], upto, s.start, &draw.flat, d)
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(PassArm {
        rows,
        tokens: end,
        ms,
    })
}
