//! Phase 3 on the card (`docs/provenance_selection_v2.md` §9.11): questions'
//! raw Q against the L43 K of the turns phase 2's cut keeps, Q2_K K pages
//! staged for the launch, through `prov_forward_q2k.cu`.
//!
//! A turn's K pages come from the host (`three_phase::kstrip`, its cache) and
//! stand in the launch's own carve of the transient tier (`super::staged`):
//! the gallery holds none, so phase 3 costs the card only the pages of the
//! turns it reads, and only while it reads them. Each (question, turn) pair is
//! cut into segments of at most [`SEG_PAGES`] pages; one launch takes every
//! segment and head of a chunk of turns, and the segments of a pair are merged
//! here by log-sum-exp.

use std::ffi::c_void;
use std::ops::Range;
use std::time::Instant;

use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::cuda_backend::Held;
use candle::{CudaDevice, Device, Result};
use candle_kernels::provenance::run_prov_forward_q2k;

use super::super::three_phase::kstrip::{k_page_bytes, K_DIM};
use super::lock_score::LockTurn;
use super::pages::pages_for;
use super::staged::{chunks, page_addrs, upload, STAGE_BYTES};
use super::transient::{read_back, Transient};
use super::GalleryArena;

/// KV heads the K pages hold.
pub(crate) const K_HEADS: usize = 2;
/// Pages a segment, at most: one CTA's work.
pub const SEG_PAGES: usize = 32;
/// Temperatures the kernel sums at.
pub const FORWARD_TEMPS: usize = 5;
/// The temperatures themselves, fixed in the kernel: it takes one exponential
/// a logit and squares it for each next one.
pub const FORWARD_TEMP_VALUES: [f32; FORWARD_TEMPS] = [1.0, 2.0, 4.0, 8.0, 16.0];
/// Query rows a question, at most (`prov_forward_q2k.cu`).
pub const FORWARD_QUESTION_ROWS: usize = 128;
/// Floats a (segment, head, row) partial: the max, then a sum a temperature.
const PARTIAL: usize = 1 + FORWARD_TEMPS;

/// One segment: its pair, its first page within the pair's turn, its pages
/// and tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub pair: usize,
    pub first: usize,
    pub pages: usize,
    pub tokens: usize,
}

/// Every pair's segments: pair `i` reads a turn of `tokens[i]` tokens, cut
/// into runs of at most `seg_pages` pages.
pub fn segments(tokens: &[usize], seg_pages: usize) -> Vec<Segment> {
    let mut out = Vec::new();
    for (pair, &t) in tokens.iter().enumerate() {
        let pages = pages_for(t);
        let mut first = 0usize;
        while first < pages {
            let n = (pages - first).min(seg_pages);
            let covered = (first * 32 + n * 32).min(t) - first * 32;
            out.push(Segment {
                pair,
                first,
                pages: n,
                tokens: covered,
            });
            first += n;
        }
    }
    out
}

/// What phase 3 gives one (question, turn) pair, per head and row: the
/// largest scaled logit, `[head][row]`, and at each temperature
/// `Σ exp(T (x − max))`, `[temp][head][row]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairForward {
    pub max: Vec<f32>,
    pub sums: Vec<f32>,
}

/// The segments' partials of one pair merged: `parts` are its segments'
/// `[head][row][1 + temps]` blocks, `temps` the temperatures.
pub fn merge_partials(parts: &[&[f32]], heads: usize, rows: usize, temps: &[f32]) -> PairForward {
    let mut max = vec![f32::NEG_INFINITY; heads * rows];
    let mut sums = vec![0f32; temps.len() * heads * rows];
    for part in parts {
        for h in 0..heads {
            for r in 0..rows {
                let at = (h * rows + r) * PARTIAL;
                let m = part[at];
                if m == f32::NEG_INFINITY {
                    continue;
                }
                let cell = h * rows + r;
                let old = max[cell];
                let new = old.max(m);
                for (k, &t) in temps.iter().enumerate() {
                    let s = &mut sums[k * heads * rows + cell];
                    let carried = if old == f32::NEG_INFINITY {
                        0.0
                    } else {
                        *s * ((old - new) * t).exp()
                    };
                    *s = carried + part[at + 1 + k] * ((m - new) * t).exp();
                }
                max[cell] = new;
            }
        }
    }
    PairForward { max, sums }
}

/// The pairs of `pairs` whose turn lies in `turns`: each one's place among
/// `pairs`, and the pair with its turn counted from `turns.start`.
fn pairs_in(pairs: &[(usize, usize)], turns: &Range<usize>) -> Vec<(usize, (usize, usize))> {
    pairs
        .iter()
        .enumerate()
        .filter(|(_, (_, t))| turns.contains(t))
        .map(|(i, &(q, t))| (i, (q, t - turns.start)))
        .collect()
}

/// What a phase-3 launch found and cost.
#[derive(Clone, Debug, Default)]
pub struct ForwardScan {
    /// One a pair, in the pairs' order.
    pub pairs: Vec<PairForward>,
    pub segments: usize,
    /// Turns whose K pages this call staged on the card.
    pub k_written: usize,
    /// Copying the K pages to the card.
    pub ensure_ms: f64,
    pub kernel_ms: f64,
}

impl GalleryArena {
    /// Every pair `(question, turn)` of `pairs`: the question's rows of
    /// `queries` (`[row][head][256]`, `q_rows[q]` a question, in order)
    /// against the turn's L43 K, `strips[turn]` its K pages on the host,
    /// staged for the launch, summed at [`FORWARD_TEMP_VALUES`]. A turn no
    /// pair reads is not staged.
    pub fn forward_scan(
        &self,
        pool: &[LockTurn<'_>],
        strips: &[&[u8]],
        queries: &[f32],
        q_rows: &[usize],
        pairs: &[(usize, usize)],
    ) -> Result<ForwardScan> {
        let Device::Cuda(dev) = &self.device else {
            candle::bail!("phase 3 requires CUDA");
        };
        if pool.len() != strips.len() || pairs.is_empty() {
            candle::bail!(
                "phase 3: {} turns, {} K strips, {} pairs",
                pool.len(),
                strips.len(),
                pairs.len()
            );
        }
        if let Some(n) = q_rows
            .iter()
            .find(|&&n| n == 0 || n > FORWARD_QUESTION_ROWS)
        {
            candle::bail!("phase 3: a question of {n} rows, not 1 to {FORWARD_QUESTION_ROWS}");
        }
        if queries.len() != q_rows.iter().sum::<usize>() * K_HEADS * K_DIM {
            candle::bail!("phase 3: {} query values", queries.len());
        }
        let page = k_page_bytes(K_HEADS);
        for (t, strip) in pool.iter().zip(strips) {
            if !strip.len().is_multiple_of(page) || strip.len() / page != pages_for(t.sigs.len()) {
                candle::bail!(
                    "phase 3: turn {:?}'s K pages are {} bytes for {} tokens, not whole pages of \
                     {page}",
                    t.sid,
                    strip.len(),
                    t.sigs.len()
                );
            }
        }
        let read: Vec<bool> = (0..pool.len())
            .map(|t| pairs.iter().any(|&(_, p)| p == t))
            .collect();
        let sizes: Vec<usize> = strips
            .iter()
            .zip(&read)
            .map(|(s, &r)| if r { s.len() } else { 0 })
            .collect();
        let mut out: Vec<Option<PairForward>> = vec![None; pairs.len()];
        let mut scan = ForwardScan::default();
        for chunk in chunks(&sizes, STAGE_BYTES) {
            let local = pairs_in(pairs, &chunk);
            if local.is_empty() {
                continue;
            }
            let local_pairs: Vec<(usize, usize)> = local.iter().map(|&(_, p)| p).collect();
            let part = self.forward_chunk(
                dev,
                &pool[chunk.clone()],
                &strips[chunk.clone()],
                &read[chunk.clone()],
                queries,
                q_rows,
                &local_pairs,
            )?;
            for (&(i, _), p) in local.iter().zip(part.pairs) {
                out[i] = Some(p);
            }
            scan.segments += part.segments;
            scan.k_written += part.k_written;
            scan.ensure_ms += part.ensure_ms;
            scan.kernel_ms += part.kernel_ms;
        }
        scan.pairs = out
            .into_iter()
            .map(|p| p.expect("every pair's turn lies in one chunk"))
            .collect();
        Ok(scan)
    }

    /// One launch over a chunk of turns, the K pages of those `read` staged
    /// in its carve.
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &self,
        dev: &CudaDevice,
        pool: &[LockTurn<'_>],
        strips: &[&[u8]],
        read: &[bool],
        queries: &[f32],
        q_rows: &[usize],
        pairs: &[(usize, usize)],
    ) -> Result<ForwardScan> {
        let tokens: Vec<usize> = pairs.iter().map(|&(_, t)| pool[t].sigs.len()).collect();
        let segs = segments(&tokens, SEG_PAGES);
        if segs.is_empty() {
            // Every pair's turn is empty: nothing attended, nothing to launch.
            return Ok(ForwardScan {
                pairs: pairs
                    .iter()
                    .map(|&(q, _)| merge_partials(&[], K_HEADS, q_rows[q], &FORWARD_TEMP_VALUES))
                    .collect(),
                ..ForwardScan::default()
            });
        }
        let t_stage = Instant::now();
        let page = k_page_bytes(K_HEADS);
        let counts: Vec<usize> = strips
            .iter()
            .zip(read)
            .map(|(s, &r)| if r { s.len() / page } else { 0 })
            .collect();
        // Each strip read is copied to its place in the carve as it stands:
        // gathered into one host buffer first, byte by byte, the gather and the
        // copy together took 60–87 ms of a reasoning window's phase 3 on the
        // wave thread (BlackWorld, 2026-12-22) against a kernel under one.
        let read_strips: Vec<&[u8]> = strips
            .iter()
            .zip(read)
            .filter(|(_, &r)| r)
            .map(|(s, _)| *s)
            .collect();
        let k_bytes: usize = read_strips.iter().map(|s| s.len()).sum();
        let k_written = counts.iter().filter(|&&n| n > 0).count();
        let mut first: Vec<usize> = Vec::with_capacity(counts.len());
        let mut at = 0usize;
        for &n in &counts {
            first.push(at);
            at += n;
        }

        let q_row0: Vec<i32> = q_rows
            .iter()
            .scan(0usize, |at, &n| {
                let r = *at;
                *at += n;
                Some(r as i32)
            })
            .collect();
        let q_n: Vec<i32> = q_rows.iter().map(|&n| n as i32).collect();
        let seg_q: Vec<i32> = segs.iter().map(|s| pairs[s.pair].0 as i32).collect();
        let seg_page0: Vec<i32> = segs
            .iter()
            .map(|s| (first[pairs[s.pair].1] + s.first) as i32)
            .collect();
        let seg_pages: Vec<i32> = segs.iter().map(|s| s.pages as i32).collect();
        let seg_tokens: Vec<i32> = segs.iter().map(|s| s.tokens as i32).collect();
        let max_rows = q_rows.iter().copied().max().unwrap_or(1);
        let width = segs.len() * K_HEADS * FORWARD_QUESTION_ROWS * PARTIAL;
        let out_bytes = width * std::mem::size_of::<f32>();
        let stream = dev.cuda_stream();
        // The K pages and the partials stand in the wave thread's transient
        // tier for the launch and go with it; the kernel writes every
        // (segment, head, row) the merge reads.
        let tier = Transient::open(&stream, &[k_bytes.max(1), out_bytes])?;
        let p_k = tier.carve(k_bytes.max(1))?;
        let p_out = tier.carve(out_bytes)?;
        let _eager = dev.pause_capture()?;
        let mut at_byte = 0u64;
        for strip in &read_strips {
            // SAFETY: each strip's range lies in the K pages' carve above, the
            // strips laid end to end in pool order as the table names them,
            // and the kernel reads it on the same stream.
            unsafe { upload(dev, &stream, p_k + at_byte, strip)? };
            at_byte += strip.len() as u64;
        }
        let table: Vec<u64> = page_addrs(p_k, &[at], page).concat();
        let ensure_ms = t_stage.elapsed().as_secs_f64() * 1e3;
        let d_table = Held::from_host(dev, &table)?;
        let d_queries = Held::from_host(dev, queries)?;
        let d_row0 = Held::from_host(dev, &q_row0)?;
        let d_rows = Held::from_host(dev, &q_n)?;
        let d_seg_q = Held::from_host(dev, &seg_q)?;
        let d_seg_page0 = Held::from_host(dev, &seg_page0)?;
        let d_seg_pages = Held::from_host(dev, &seg_pages)?;
        let d_seg_tokens = Held::from_host(dev, &seg_tokens)?;
        let t_kernel = Instant::now();
        let rc = {
            let (p_table, _a) = d_table.device_ptr(&stream);
            let (p_queries, _b) = d_queries.device_ptr(&stream);
            let (p_row0, _c) = d_row0.device_ptr(&stream);
            let (p_rows, _d) = d_rows.device_ptr(&stream);
            let (p_seg_q, _e) = d_seg_q.device_ptr(&stream);
            let (p_seg_page0, _f) = d_seg_page0.device_ptr(&stream);
            let (p_seg_pages, _g) = d_seg_pages.device_ptr(&stream);
            let (p_seg_tokens, _h) = d_seg_tokens.device_ptr(&stream);
            // SAFETY: every array is sized as the launcher's contract states,
            // and every page it names stands in this launch's carve.
            unsafe {
                run_prov_forward_q2k(
                    p_table as *const u64,
                    p_queries as *const f32,
                    (K_HEADS * K_DIM) as i32,
                    p_row0 as *const i32,
                    p_rows as *const i32,
                    max_rows as i32,
                    p_seg_q as *const i32,
                    p_seg_page0 as *const i32,
                    p_seg_pages as *const i32,
                    p_seg_tokens as *const i32,
                    segs.len() as i32,
                    K_HEADS as i32,
                    1.0 / (K_DIM as f32).sqrt(),
                    p_out as *mut f32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            // Work may be in flight: drain before the carve is given back.
            let _ = stream.synchronize();
            candle::bail!(
                "phase 3: run_prov_forward_q2k returned {rc} over {} segments, {} pages",
                segs.len(),
                table.len()
            );
        }
        // SAFETY: the launch wrote the partials in stream order.
        let out = unsafe { read_back::<f32>(&stream, p_out, width)? };
        drop(tier);
        let kernel_ms = t_kernel.elapsed().as_secs_f64() * 1e3;
        let block = K_HEADS * FORWARD_QUESTION_ROWS * PARTIAL;
        let mut by_pair: Vec<Vec<usize>> = vec![Vec::new(); pairs.len()];
        for (i, s) in segs.iter().enumerate() {
            by_pair[s.pair].push(i);
        }
        let pairs_out = pairs
            .iter()
            .zip(&by_pair)
            .map(|(&(q, _), seg_ids)| {
                let rows = q_rows[q];
                // A segment's block is `[head][FORWARD_QUESTION_ROWS][PARTIAL]`:
                // its first `rows` rows a head, laid `[head][rows]` for the merge.
                let parts: Vec<Vec<f32>> = seg_ids
                    .iter()
                    .map(|&i| {
                        let b = &out[i * block..(i + 1) * block];
                        (0..K_HEADS)
                            .flat_map(|h| {
                                b[h * FORWARD_QUESTION_ROWS * PARTIAL..][..rows * PARTIAL]
                                    .iter()
                                    .copied()
                            })
                            .collect()
                    })
                    .collect();
                let refs: Vec<&[f32]> = parts.iter().map(Vec::as_slice).collect();
                merge_partials(&refs, K_HEADS, rows, &FORWARD_TEMP_VALUES)
            })
            .collect();
        Ok(ForwardScan {
            pairs: pairs_out,
            segments: segs.len(),
            k_written,
            ensure_ms,
            kernel_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Pairs are cut into runs of whole pages, the last holding what is
    /// left**: turns of 40 and 2,100 tokens at 32 pages a segment are one
    /// segment of 2 pages (40 tokens), then 66 pages as 32 + 32 + 2 (1,024,
    /// 1,024 and 52 tokens).
    #[test]
    fn pairs_are_cut_into_runs_of_pages() {
        let s = segments(&[40, 2_100], 32);
        let got: Vec<(usize, usize, usize, usize)> = s
            .iter()
            .map(|s| (s.pair, s.first, s.pages, s.tokens))
            .collect();
        assert_eq!(
            got,
            vec![
                (0, 0, 2, 40),
                (1, 0, 32, 1_024),
                (1, 32, 32, 1_024),
                (1, 64, 2, 52)
            ]
        );
    }

    /// **Segments merge by log-sum-exp**: one head, one row, temperatures 1
    /// and 2; partials (max 1, sums 2 and 3) and (max 3, sums 1 and 1) merge
    /// to max 3, sums 2·e⁻² + 1 and 3·e⁻⁴ + 1; an empty partial changes
    /// nothing.
    #[test]
    fn segments_merge_by_log_sum_exp() {
        let a = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
        let b = [3.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let empty = [f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0];
        let m = merge_partials(&[&a, &empty, &b], 1, 1, &[1.0, 2.0]);
        assert_eq!(m.max, vec![3.0]);
        assert!((m.sums[0] - (2.0 * (-2f32).exp() + 1.0)).abs() < 1e-6);
        assert!((m.sums[1] - (3.0 * (-4f32).exp() + 1.0)).abs() < 1e-6);
    }

    /// **A chunk takes the pairs of its turns, counted from its first**: of
    /// (0, 1), (1, 3), (0, 2) and (2, 5), turns 2..4 take the second and
    /// third, as (1, 1) and (0, 0).
    #[test]
    fn a_chunk_takes_the_pairs_of_its_turns() {
        let pairs = [(0, 1), (1, 3), (0, 2), (2, 5)];
        assert_eq!(pairs_in(&pairs, &(2..4)), vec![(1, (1, 1)), (2, (0, 0))]);
    }
}
