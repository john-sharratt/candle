//! What one attention layer's sparse selection carves on its phase — the
//! figure the wave plan prices as `WaveBuffer::QsaSelection`.
//!
//! The plan cannot derive it from the wave's width: the score buffer and the
//! scoring products are as wide as the candidate blocks the deepest row can
//! see, so they grow with context depth, and the page tables follow how a
//! sequence's index was assembled. So the model states it, from the caches
//! the wave is about to score against, mirroring [`select_layer`]'s carves in
//! order. Every carve is rounded up to the bump's alignment, which makes the
//! sum a bound: the phase is never priced short of what it carves, and an
//! overrun fails the wave by name rather than reaching the pool.
//!
//! [`select_layer`]: super::indexer::select_layer

use std::collections::HashMap;

use candle::Result;
use candle_kernels::simple::qsa_topk::{CUT_WORDS, MAX_PINS, SPLIT_KEYS};

use super::config::IndexerConfig;
use super::indexer::{
    fresh_score_bound, score_runs, selection_engages, selection_stride, widest_candidates,
    IndexCache, ScoreRows,
};
use crate::models::delta_net::SeqSpan;

/// The bump alignment every carve starts on.
pub const CARVE_ALIGN: usize = 256;

fn carve(bytes: usize) -> usize {
    bytes.next_multiple_of(CARVE_ALIGN)
}

/// What one selection table over `rows` rows of `stride` entries and those rows'
/// queries carve. The table's split scratch is a fixed size, and every table takes its
/// own.
fn table_and_queries(rows: usize, stride: usize, cfg: &IndexerConfig) -> usize {
    let (h, d) = (cfg.n_heads, cfg.head_dim);
    // Its entries, its counts and its rows' cut records.
    let table = carve(rows * stride * 4) + carve(rows * 4) + carve(rows * CUT_WORDS * 4);
    // The queries: the projection, the norm's chain (the square, the mean, the
    // epsilon, the root, the divide, the gain), the rotation's position and
    // rung tables, and the rotated rows.
    let q = carve(rows * h * d * 4);
    let per_head = carve(rows * h * 4);
    table + carve(SPLIT_KEYS * 8) + 4 * q + 3 * per_head + 2 * carve(rows * 4) + q
}

/// The most bytes [`super::indexer::select_layer`] carves on its ticket's arena
/// for one KV layer `kv` selecting at `ratio` over `spans` — the wave's rows,
/// `offsets[i]` the first position of `spans[i]`.
pub fn select_layer_bytes(
    kv: usize,
    ratio: usize,
    spans: &[SeqSpan],
    offsets: &[usize],
    idx_map: &HashMap<usize, Vec<IndexCache>>,
    cfg: &IndexerConfig,
) -> Result<usize> {
    if ratio == 0 {
        return Ok(0);
    }
    let a = carve;
    let (h, d) = (cfg.n_heads, cfg.head_dim);
    let rows: usize = spans.iter().map(|s| s.len).sum();

    // The raw index keys, every wave. The append's job and carry tables go
    // through the device's staging scratch, not this span.
    let mut bytes = a(rows * d * 4);

    let engages = spans
        .iter()
        .zip(offsets)
        .any(|(s, &off)| selection_engages(off + s.len, cfg, ratio));
    if !engages {
        return Ok(bytes);
    }

    // The selection table — its rows as wide as the deepest row's stratified
    // selection can be, through the same sizing the table itself uses.
    let stride = selection_stride(
        ratio,
        cfg.top_k,
        widest_candidates(spans, offsets, idx_map, kv, ratio),
        &cfg.strata,
    )?;
    bytes += table_and_queries(rows, stride, cfg);

    // Every span's scoring, and each run's score buffer (`score_runs`), as wide
    // as the deepest row of its own run.
    let mut span_cand: Vec<usize> = Vec::with_capacity(spans.len());
    let mut needs_pages = false;
    let mut prefixes = 0usize;
    for (s, &off) in spans.iter().zip(offsets) {
        let last = off + s.len;
        let appended = s.len / ratio + 1;
        let Some(cache) = idx_map.get(&s.seq).and_then(|c| c.get(kv)) else {
            // **A sequence with no cache yet is priced as the one it will be**:
            // one contiguous live tail from position zero, the shape every
            // sequence that forwards its whole prefix has. That is the wave a
            // turn's admission prices before its first chunk has run — its
            // deepest chunk included — and skipping it priced that chunk's
            // scoring at nothing, the term that dominates the tier at depth.
            let cand = last.div_ceil(ratio);
            span_cand.push(cand);
            bytes += fresh_score_bound(
                off / ratio + appended,
                ScoreRows {
                    t: s.len,
                    cand_max: cand,
                    heads: h,
                    d,
                },
                CARVE_ALIGN,
            );
            continue;
        };
        let cand = cache.candidates_at(last.saturating_sub(1), ratio);
        span_cand.push(cand);
        bytes += cache.score_bound(s.len, cand, appended, h, d, CARVE_ALIGN)?;
        needs_pages |= cache.needs_page_table();
        prefixes += cache.page_prefix_words();
    }
    for run in score_runs(spans) {
        let run_rows: usize = spans[run.clone()].iter().map(|s| s.len).sum();
        let run_widest = span_cand[run].iter().copied().max().unwrap_or(0).max(1);
        // The run's scores, and the selection kernel's packed row metadata for
        // its rows: candidates, position, tail, prompt span and the two bounds
        // of each pinned range.
        bytes += a(run_rows * run_widest * 4) + a((4 + 2 * MAX_PINS) * run_rows * 4);
    }
    // The page layout the attention walks, when any sequence holds a prefix.
    if needs_pages {
        // A sequence without a cache contributes the degenerate two-word layout.
        bytes += a((prefixes + 2 * spans.len()) * 4) + a(rows * 2 * 4);
    }
    Ok(bytes)
}

/// The most bytes [`super::indexer::select_shared`] carves for one KV layer selecting at
/// `ratio`: rows standing at `placed`, their positions and lengths, inside the sequence
/// whose index is `cache`, scored in `runs` launches, one a rung.
///
/// A selection of its own, beside the one of the wave's other rows: its table, its
/// queries and its split scratch are carved again.
pub fn select_shared_bytes(
    cache: &IndexCache,
    ratio: usize,
    placed: &[(usize, usize)],
    runs: usize,
    cfg: &IndexerConfig,
) -> Result<usize> {
    let engages = placed
        .iter()
        .any(|&(at, len)| selection_engages(at + len, cfg, ratio));
    if ratio == 0 || !engages {
        return Ok(0);
    }
    let rows: usize = placed.iter().map(|p| p.1).sum();
    let widest = placed
        .iter()
        .map(|&(at, len)| cache.candidates_at((at + len).saturating_sub(1), ratio))
        .max()
        .unwrap_or(0)
        .max(1);
    let stride = selection_stride(ratio, cfg.top_k, widest, &cfg.strata)?;
    let mut bytes = table_and_queries(rows, stride, cfg);
    // Each run's scores and its rows' packed metadata: together no more than all the
    // rows' at once, and what each run past the first is rounded up by.
    bytes += carve(rows * widest * 4) + carve((4 + 2 * MAX_PINS) * rows * 4);
    bytes += 2 * CARVE_ALIGN * runs.saturating_sub(1);
    // Nothing is appended to the index.
    let (h, d) = (cfg.n_heads, cfg.head_dim);
    bytes += runs * cache.score_bound(rows, widest, 0, h, d, CARVE_ALIGN)?;
    if cache.needs_page_table() {
        bytes += carve(cache.page_prefix_words() * 4) + carve(rows * 2 * 4);
    }
    Ok(bytes)
}
