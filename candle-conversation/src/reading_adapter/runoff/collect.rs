//! A draw's rows read off the engine, and the passes' arms run on it: every
//! placed section's stored first-KV-layer K from its residence, the pass of
//! the whole prompt as the reference, and each window's pass.

use super::draw_rows::{DrawRows, PlacedRows};
use super::window::{splice, window_tokens, Window};
use crate::projection::SectionId;
use crate::reading_adapter::offset::{flat_dims, section_rows};
use crate::reading_adapter::pair::{corrected, placed};
use crate::{
    piece_chunks, ChunkValues, ConversationEngine, KvSide, PieceKind, PromptDump, SlotLayout,
};

/// A draw's rows, read off its sealed slot alone.
#[derive(Debug, Clone, PartialEq)]
pub struct SealedRows {
    /// The corrected sections' rows, the pass of the whole prompt their
    /// reference.
    pub draw: DrawRows,
    /// Each corrected section's `(first, end)` chunks on the sealed slot.
    pub ranges: Vec<(usize, usize)>,
    /// The reference pass's tokens and time.
    pub pass_tokens: usize,
    pub pass_ms: u64,
}

/// The run-off's rows of the prompt `dump`, laid out on the sealed slot
/// `layout`: the placed sections' stored K as their residences hold it, and
/// the pass of the whole prompt (§10) as the reference every arm is scored
/// against.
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
            placed_rows.push(PlacedRows {
                start: prompt.len(),
                rows: p.token_ids.len(),
                corrected: !placed_rows.is_empty(),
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
        ranges: corrected(&kinds).into_iter().map(|i| cuts[i]).collect(),
        pass_tokens: pass.tokens,
        pass_ms: pass.ms,
    })
}

/// A pass's arm: every corrected section's rows (per section, per head
/// `[row·d]`), the tokens its passes ran, and the milliseconds they took.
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

/// The limited prefill of window `w`: each corrected section's first rows
/// recomputed over its window from an empty recurrent state, the rest of it
/// as stored.
pub fn window_arm(
    engine: &ConversationEngine,
    draw: &DrawRows,
    w: Window,
) -> anyhow::Result<PassArm> {
    let (h, d) = (draw.n_kv_head, draw.head_dim);
    let spans: Vec<(Vec<u32>, usize)> = draw
        .sections
        .iter()
        .map(|s| window_tokens(&draw.prompt, s.start, s.rows, w))
        .collect();
    let tokens = spans.iter().map(|(t, _)| t.len()).sum();
    let (out, ms) = engine
        .layer_zero_windows(spans.iter().map(|(t, _)| t.clone()).collect())
        .map_err(|e| anyhow::anyhow!("window {w}'s passes: {e}"))?;
    anyhow::ensure!(
        out.len() == spans.len(),
        "{} windows ran of {}",
        out.len(),
        spans.len()
    );
    let rows = draw
        .sections
        .iter()
        .zip(spans.iter().zip(&out))
        .map(|(s, ((_, lead), chunks))| {
            let win = per_head(chunks, h, d)?;
            (0..h)
                .map(|k| splice(&s.stored[k], &win[k], *lead, &draw.flat, d))
                .collect::<anyhow::Result<Vec<_>>>()
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(PassArm { rows, tokens, ms })
}

/// The full pass of §10 run the same way: the prompt up to its last
/// corrected section's end in one window from its start — the reference the
/// windows are timed against, and the floor of what a pass's arithmetic
/// leaves against the fresh slot's.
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
