//! Reverse attention (`docs/provenance_selection_v2.md` §6, §9.10) over resident
//! turns: each turn's stored signatures, read as queries, against every
//! question key, through the reverse modes of `bdp_v2_heads.cu`.
//!
//! The pool is made resident whole and pinned for the launches, as the lock
//! score makes it (`super::lock_score`); each turn is one case, its pages its
//! own. For key `q`, layer `l`, turn `c` and KV head `h`, the kernel's logit
//! for a turn token is `y = (g · s · acc) / √256`. One pass takes each
//! `(q, l, c, h)`'s largest `m`, and one pass a temperature `T` its
//! `Σ exp(T · (y − m))`, so the turn's log-sum-exp at `T` is
//! `T · m + ln Σ`.

use std::ffi::c_void;
use std::time::Instant;

use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::cuda_backend::Held;
use candle::{CudaDevice, Device, Result};
use candle_kernels::provenance::run_bdp_v2_heads;

use super::super::sig_v2::scale::decode_scale;
use super::super::sig_v2::{ProbeRows, SIG_LAYERS};
use super::batch_ensure::Wanted;
use super::lock_score::{lock_tables, LockTurn};
use super::pages::PAGE_TOKENS;
use super::transient::{read_back, zero, Transient};
use super::{Ensured, GalleryArena, Holder, Keep};
use crate::persistence::streams::StreamId;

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
    pub uploaded_turns: usize,
    pub ensure_ms: f64,
    pub kernel_ms: f64,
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

impl GalleryArena {
    /// Every key of `keys` against every turn of `pool` at every layer and
    /// head: the largest logit, and the exp-sum at each of `temps`, the pool
    /// made resident whole and pinned for the passes.
    pub fn reverse_scan(
        &self,
        pool: &[LockTurn<'_>],
        keys: &[ProbeRows],
        temps: &[f32],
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
        let all = self.all_groups();
        let wanted: Vec<Wanted<'_>> = pool
            .iter()
            .map(|t| Wanted {
                sid: t.sid,
                sigs: t.sigs,
                fingerprint: t.fingerprint,
                holder: Holder::Shared,
                groups: all,
                keep: Keep::All,
            })
            .collect();
        let sids: Vec<StreamId> = pool.iter().map(|t| t.sid).collect();
        let t_ensure = Instant::now();
        let ensured = self.scan_ensure_all(&wanted)?;
        let ensure_ms = t_ensure.elapsed().as_secs_f64() * 1e3;
        let scanned = self.launch_reverse(dev, pool, &ensured, keys, temps);
        self.unpin_all(&sids);
        let mut scan = scanned?;
        scan.ensure_ms = ensure_ms;
        scan.uploaded_turns = ensured.iter().filter(|e| e.uploaded).count();
        Ok(scan)
    }

    /// The passes over turns already resident and pinned (`ensured`, in pool
    /// order).
    fn launch_reverse(
        &self,
        dev: &CudaDevice,
        pool: &[LockTurn<'_>],
        ensured: &[Ensured],
        keys: &[ProbeRows],
        temps: &[f32],
    ) -> Result<ReverseScan> {
        let all = self.all_groups();
        if let Some((t, e)) = pool
            .iter()
            .zip(ensured)
            .find(|(t, e)| !e.groups.covers(all) || e.mask.kept() != t.sigs.len())
        {
            candle::bail!(
                "reverse attention: turn {:?} stands with {:?} and {} of its {} tokens, not \
                 every layer and token",
                t.sid,
                e.groups,
                e.mask.kept(),
                t.sigs.len()
            );
        }
        let addrs: Vec<&[u64]> = ensured.iter().map(|e| e.addrs.as_slice()).collect();
        let lens: Vec<usize> = pool.iter().map(|t| t.sigs.len()).collect();
        let t = lock_tables(&addrs, &lens);
        let n_pages = t.page_head.len();
        let entry_page: Vec<u32> = (0..n_pages as u32).collect();
        let cases = entry_cases(&lens);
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
        let width = keys.len() * SIG_LAYERS * pool.len() * HEADS;
        let row_stride = (values.len() / keys.len()) as i32;
        let stream = dev.cuda_stream();
        let max_bytes = width * std::mem::size_of::<u32>();
        let sum_bytes = width * std::mem::size_of::<f32>();
        // The accumulators stand in the wave thread's transient tier for the
        // passes and go with them.
        let tier = Transient::open(&stream, &[max_bytes, sum_bytes])?;
        let p_max = tier.carve(max_bytes)?;
        let p_sum = tier.carve(sum_bytes)?;
        let _eager = dev.pause_capture()?;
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
            // and every page it names is pinned until the caller unpins. The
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
            // Work may be in flight: drain before the caller unpins the pages.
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
            kernel_ms: t_kernel.elapsed().as_secs_f64() * 1e3,
            ..ReverseScan::default()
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
}
