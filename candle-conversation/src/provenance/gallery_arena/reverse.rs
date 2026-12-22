//! Reverse attention (`docs/provenance_selection_v2.md` §6, §9.10) over staged
//! turns: each turn's stored signatures, read as queries, against every
//! question key, through the reverse modes of `bdp_v2_heads.cu`.
//!
//! The pool is phase 1's shortlist, read whole — every token and every signed
//! layer — from pages staged for the passes (`super::staged`), so reading it
//! widens nothing the gallery holds; past [`STAGE_BYTES`] of pages it runs a
//! chunk of whole turns at a time. Each turn is one case. For key `q`, layer
//! `l`, turn `c` and KV head `h`, the kernel's logit for a turn token is
//! `y = (g · s · acc) / √256`. One pass takes each `(q, l, c, h)`'s largest
//! `m`, and one pass a temperature `T` its `Σ exp(T · (y − m))`, so the
//! turn's log-sum-exp at `T` is `T · m + ln Σ`.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::cuda_backend::Held;
use candle::{CudaDevice, Device, Result};
use candle_kernels::provenance::run_bdp_v2_heads;

use super::super::sig_v2::scale::decode_scale;
use super::super::sig_v2::{ProbeRows, SIG_LAYERS};
use super::dedup::KeepMask;
use super::lock_score::{lock_tables, LockTurn};
use super::pages::{pages_for, PAGE_TOKENS};
use super::staged::{chunks, lay_pages, page_addrs, page_bytes, upload, STAGE_BYTES};
use super::transient::{read_back, zero, Transient};
use super::GalleryArena;

/// The kernel's modes (`bdp_v2_heads.cu`).
const REVMAX: i32 = 1;
const REVEXP: i32 = 2;
/// KV heads a layer the reverse modes read.
const HEADS: usize = 2;

/// What the reverse passes found over a pool, and what they cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReverseScan {
    /// `[key][layer][turn][head]`: the largest logit; −∞ where the turn
    /// holds no token.
    pub max: Vec<f32>,
    /// `[temp][key][layer][turn][head]`: `Σ exp(T · (y − max))`.
    pub sums: Vec<f32>,
    pub tokens: usize,
    pub pages: usize,
    /// Turns staged for the passes: every one of the pool's.
    pub uploaded_turns: usize,
    /// Laying the staged pages on the host ([`ReverseStage::lay`]), wherever
    /// that ran.
    pub lay_ms: f64,
    /// Copying the laid pages to the card and building the launch's tables.
    pub ensure_ms: f64,
    pub kernel_ms: f64,
}

/// A pool's pages laid on the host for the reverse passes, a chunk of whole
/// turns of at most [`STAGE_BYTES`] at a time — host work with no part of the
/// arena in it, so a caller on another thread lays them before it asks the
/// arena's thread for the launch (`scheduler::remote_phases`). Laid on the
/// arena's thread, the pages of a reasoning window's 200–265 turns held the
/// wave loop 75–100 ms of the scan's ~90 (BlackWorld, 2026-12-22).
pub struct ReverseStage {
    turns: usize,
    chunks: Vec<StagedChunk>,
    lay_ms: f64,
}

/// One chunk of a [`ReverseStage`]: its turns' range in the pool, their
/// tokens and pages, and the pages laid end to end.
struct StagedChunk {
    turns: Range<usize>,
    lens: Vec<usize>,
    counts: Vec<usize>,
    host: Vec<u64>,
}

impl ReverseStage {
    /// `pool`'s pages, every token and every signed layer of each turn.
    pub fn lay(pool: &[LockTurn<'_>]) -> Self {
        let t = Instant::now();
        let page = page_bytes(SIG_LAYERS);
        let sizes: Vec<usize> = pool
            .iter()
            .map(|t| pages_for(t.sigs.len()) * page)
            .collect();
        let chunks = chunks(&sizes, STAGE_BYTES)
            .into_iter()
            .map(|turns| {
                let part = &pool[turns.clone()];
                let lens: Vec<usize> = part.iter().map(|t| t.sigs.len()).collect();
                let counts: Vec<usize> = lens.iter().map(|&l| pages_for(l)).collect();
                let whole: Vec<_> = part
                    .iter()
                    .map(|t| (t.sigs, Arc::new(KeepMask::all(t.sigs.len()))))
                    .collect();
                StagedChunk {
                    turns,
                    lens,
                    counts,
                    host: lay_pages(&whole, SIG_LAYERS),
                }
            })
            .collect();
        Self {
            turns: pool.len(),
            chunks,
            lay_ms: t.elapsed().as_secs_f64() * 1e3,
        }
    }
}

/// A float from the kernel's order-preserving word; the word 0, which no
/// float encodes, is a maximum nothing raised: −∞.
pub fn ordered_float(word: u32) -> f32 {
    if word == 0 {
        return f32::NEG_INFINITY;
    }
    f32::from_bits(if word & 0x8000_0000 != 0 {
        word & 0x7FFF_FFFF
    } else {
        !word
    })
}

/// Each page's case: the turn whose page it is.
fn entry_cases(lens: &[usize]) -> Vec<u32> {
    lens.iter()
        .enumerate()
        .flat_map(|(c, &len)| std::iter::repeat_n(c as u32, len.div_ceil(PAGE_TOKENS)))
        .collect()
}

/// A chunk's `[outer][turn][head]` answers, `nt` turns from turn `start`, laid
/// into the whole pool's `[outer][turn][head]` of `n` turns.
fn scatter(full: &mut [f32], part: &[f32], outer: usize, n: usize, start: usize, nt: usize) {
    for o in 0..outer {
        let from = o * nt * HEADS;
        let to = (o * n + start) * HEADS;
        full[to..to + nt * HEADS].copy_from_slice(&part[from..from + nt * HEADS]);
    }
}

impl GalleryArena {
    /// Every key of `keys` against every turn of `pool` at every layer and
    /// head: the largest logit, and the exp-sum at each of `temps`, over every
    /// token of each turn, from the pages `stage` laid of that same pool.
    pub fn reverse_scan(
        &self,
        pool: &[LockTurn<'_>],
        keys: &[ProbeRows],
        temps: &[f32],
        stage: &ReverseStage,
    ) -> Result<ReverseScan> {
        let Device::Cuda(dev) = &self.device else {
            candle::bail!("reverse attention requires CUDA");
        };
        if keys.is_empty() || pool.is_empty() {
            candle::bail!(
                "reverse attention: {} keys against {} turns",
                keys.len(),
                pool.len()
            );
        }
        let n = pool.len();
        if stage.turns != n {
            candle::bail!(
                "reverse attention: pages laid for {} turns, a pool of {n}",
                stage.turns
            );
        }
        let outer = keys.len() * SIG_LAYERS;
        let width = outer * n * HEADS;
        let mut scan = ReverseScan {
            max: vec![f32::NEG_INFINITY; width],
            sums: vec![0.0; temps.len() * width],
            uploaded_turns: n,
            lay_ms: stage.lay_ms,
            ..ReverseScan::default()
        };
        for staged in &stage.chunks {
            let chunk = staged.turns.clone();
            let nt = chunk.len();
            let part = self.reverse_chunk(dev, &pool[chunk.clone()], keys, temps, staged)?;
            scatter(&mut scan.max, &part.max, outer, n, chunk.start, nt);
            let part_width = outer * nt * HEADS;
            for k in 0..temps.len() {
                scatter(
                    &mut scan.sums[k * width..(k + 1) * width],
                    &part.sums[k * part_width..(k + 1) * part_width],
                    outer,
                    n,
                    chunk.start,
                    nt,
                );
            }
            scan.tokens += part.tokens;
            scan.pages += part.pages;
            scan.ensure_ms += part.ensure_ms;
            scan.kernel_ms += part.kernel_ms;
        }
        Ok(scan)
    }

    /// The passes over one chunk of turns, from its pages `staged` laid.
    fn reverse_chunk(
        &self,
        dev: &CudaDevice,
        pool: &[LockTurn<'_>],
        keys: &[ProbeRows],
        temps: &[f32],
        staged: &StagedChunk,
    ) -> Result<ReverseScan> {
        let t_stage = Instant::now();
        let (lens, counts, host) = (
            staged.lens.as_slice(),
            staged.counts.as_slice(),
            staged.host.as_slice(),
        );
        let page = page_bytes(SIG_LAYERS);
        let pages_bytes = counts.iter().sum::<usize>() * page;
        let width = keys.len() * SIG_LAYERS * pool.len() * HEADS;
        let stream = dev.cuda_stream();
        let max_bytes = width * std::mem::size_of::<u32>();
        let sum_bytes = width * std::mem::size_of::<f32>();
        // The staged pages and the accumulators stand in the wave thread's
        // transient tier for the passes and go with them.
        let tier = Transient::open(&stream, &[pages_bytes.max(1), max_bytes, sum_bytes])?;
        let p_pages = tier.carve(pages_bytes.max(1))?;
        let p_max = tier.carve(max_bytes)?;
        let p_sum = tier.carve(sum_bytes)?;
        let _eager = dev.pause_capture()?;
        // SAFETY: the pages' range is this launch's, carved above, and the
        // passes read it on the same stream.
        unsafe { upload(dev, &stream, p_pages, host)? };
        let placed = page_addrs(p_pages, counts, page);
        let addrs: Vec<&[u64]> = placed.iter().map(Vec::as_slice).collect();
        let t = lock_tables(&addrs, lens);
        let ensure_ms = t_stage.elapsed().as_secs_f64() * 1e3;
        let n_pages = t.page_head.len();
        let entry_page: Vec<u32> = (0..n_pages as u32).collect();
        let cases = entry_cases(lens);
        let values: Vec<i8> = keys
            .iter()
            .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
            .collect();
        let scales: Vec<f32> = keys
            .iter()
            .flat_map(|r| r.scales.iter().flat_map(|v| v.iter().copied()))
            .collect();
        let lut: Vec<f32> = (0..=255u8).map(decode_scale).collect();
        let group_layer: Vec<i32> = (0..SIG_LAYERS as i32).collect();
        let d_case = Held::from_host(dev, &cases)?;
        let d_rows = Held::from_host(dev, &values)?;
        let d_scales = Held::from_host(dev, &scales)?;
        let d_layer = Held::from_host(dev, &group_layer)?;
        let d_page_ptr = Held::from_host(dev, &t.page_ptr)?;
        let d_page_head = Held::from_host(dev, &t.page_head)?;
        let d_entry_page = Held::from_host(dev, &entry_page)?;
        let d_entry_slots = Held::from_host(dev, &t.entry_slots)?;
        let d_lut = Held::from_host(dev, &lut)?;
        let row_stride = (values.len() / keys.len()) as i32;
        let t_kernel = Instant::now();
        // The accumulators' zero is what every atomic starts from.
        // SAFETY: both ranges are this launch's, carved above.
        unsafe { zero(&stream, p_max, max_bytes)? };

        let run = |mode: i32, temp: f32| {
            let (p_case, _a) = d_case.device_ptr(&stream);
            let (p_rows, _b) = d_rows.device_ptr(&stream);
            let (p_scales, _c) = d_scales.device_ptr(&stream);
            let (p_layer, _d) = d_layer.device_ptr(&stream);
            let (p_page_ptr, _e) = d_page_ptr.device_ptr(&stream);
            let (p_page_head, _f) = d_page_head.device_ptr(&stream);
            let (p_entry_page, _g) = d_entry_page.device_ptr(&stream);
            let (p_entry_slots, _h) = d_entry_slots.device_ptr(&stream);
            let (p_lut, _i) = d_lut.device_ptr(&stream);
            // SAFETY: every array is sized as the launcher's contract states,
            // and every page it names stands in this launch's carve. The
            // exp-sum pass reads the max pass's words as `max_in`.
            unsafe {
                run_bdp_v2_heads(
                    mode,
                    p_case as *const u32,
                    p_rows as *const i8,
                    p_scales as *const f32,
                    p_layer as *const i32,
                    p_page_ptr as *const u64,
                    p_page_head as *const u64,
                    p_entry_page as *const u32,
                    p_entry_slots as *const u32,
                    p_lut as *const f32,
                    p_max as *const u32,
                    temp,
                    (n_pages * PAGE_TOKENS) as i32,
                    keys.len() as i32,
                    SIG_LAYERS as i32,
                    pool.len() as i32,
                    row_stride,
                    p_max as *mut u32,
                    p_sum as *mut f32,
                    std::ptr::null_mut(),
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        let fail = |rc: i32, what: &str| -> Result<ReverseScan> {
            // Work may be in flight: drain before the carve is given back.
            let _ = stream.synchronize();
            candle::bail!(
                "reverse attention: the {what} pass returned {rc} over {n_pages} pages, {} keys, \
                 {} turns",
                keys.len(),
                pool.len()
            )
        };
        let rc = run(REVMAX, 0.0);
        if rc != 0 {
            return fail(rc, "max");
        }
        let mut sums = Vec::with_capacity(temps.len() * width);
        for &temp in temps {
            // SAFETY: the sum range is this launch's; each pass reads it back
            // before the next zeroes it.
            unsafe { zero(&stream, p_sum, sum_bytes)? };
            let rc = run(REVEXP, temp);
            if rc != 0 {
                return fail(rc, "exp-sum");
            }
            sums.extend(unsafe { read_back::<f32>(&stream, p_sum, width)? });
        }
        // SAFETY: the max pass wrote every word in stream order.
        let max: Vec<f32> = unsafe { read_back::<u32>(&stream, p_max, width)? }
            .into_iter()
            .map(ordered_float)
            .collect();
        drop(tier);
        Ok(ReverseScan {
            max,
            sums,
            tokens: lens.iter().sum(),
            pages: n_pages,
            uploaded_turns: pool.len(),
            lay_ms: 0.0,
            ensure_ms,
            kernel_ms: t_kernel.elapsed().as_secs_f64() * 1e3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The kernel's words read back as their floats**: 1.5 is
    /// `0x3FC00000 | 0x80000000`, −2 is `!0xC0000000`, and the word 0 is −∞.
    #[test]
    fn ordered_words_read_back_as_floats() {
        assert_eq!(ordered_float(0xBFC0_0000), 1.5);
        assert_eq!(ordered_float(0x3FFF_FFFF), -2.0);
        assert_eq!(ordered_float(0x8000_0000), 0.0);
        assert_eq!(ordered_float(0), f32::NEG_INFINITY);
    }

    /// **Each page's case is its turn**: turns of 40, 32 and 1 tokens take
    /// two pages, one and one.
    #[test]
    fn each_page_is_its_turns_case() {
        assert_eq!(entry_cases(&[40, 32, 1]), vec![0, 0, 1, 2]);
    }

    /// **A chunk's answers land at its turns**: two outer rows over a pool of
    /// 3 turns, the chunk turns 1 and 2, two heads each — the chunk's
    /// `[o][t][h]` 1..=8 land at turn 1 and 2 of each row, turn 0 untouched.
    #[test]
    fn a_chunks_answers_land_at_its_turns() {
        let mut full = vec![0.0; 2 * 3 * HEADS];
        let part: Vec<f32> = (1..=8).map(|v| v as f32).collect();
        scatter(&mut full, &part, 2, 3, 1, 2);
        assert_eq!(
            full,
            vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0]
        );
    }
}
