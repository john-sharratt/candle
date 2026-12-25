//! The phase-lock score (`docs/provenance_selection_v2.md` §5) over resident
//! turns: every question's best ordered run in every turn of a pool, read from
//! the turns' pages where they stand.
//!
//! The pool is made resident at every signed layer under the lock's keep
//! (`docs/gallery_dedup.md`) — with [`Keep::FirstPerCode`], the first of each
//! code within the turn, packed in order — and pinned for the launch; the lock
//! reads exactly those tokens, a turn being its kept tokens as one run. A turn
//! the gallery holds under a wider keep is staged for the launch under the
//! lock's own (`super::staged`), so a score never depends on what another
//! reader widened. One kernel section is one turn: its pages are its own from
//! its first slot, so its tokens are a contiguous run of slots, and a partial
//! last page scans only the slots it fills. The spreads the levels are
//! measured in are over the whole pool, so a launch's scores depend on what
//! else is in it, and only scores from one launch compare.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::cuda_backend::{Held, WrapErr};
use candle::{CudaDevice, Device, Result};
use candle_kernels::provenance::{run_prov_lock_count, run_prov_lock_score};

use super::super::sig_v2::lock_weights::{hit_counts, row_weights, sample_sections, LOCK_SAMPLE};
use super::super::sig_v2::scale::decode_scale;
use super::super::sig_v2::{ProbeRows, SIG_LAYERS};
use super::super::SigWindow;
use super::batch_ensure::Wanted;
use super::dedup::KeepMask;
use super::pages::{header_at, pages_for, GROUP_WORDS, PAGE_TOKENS};
use super::staged::{lay_pages, page_addrs, page_bytes, upload};
use super::transient::Transient;
use super::{Ensured, GalleryArena, GroupSet, Holder, Keep, TurnSigs};
use crate::persistence::streams::StreamId;

/// Columns one CTA scores of a section.
const SEG_TOKENS: i32 = 1024;

/// Rows one question may bring, and a launch in all (`prov_lock_score.cu`).
/// A question's rows are held in the score pass's shared memory, and 72 is
/// what fits the 99 KB a block may opt into on every card the kernel ships for.
pub const LOCK_QUESTION_ROWS: usize = 72;
pub const LOCK_LAUNCH_ROWS: usize = 2048;

/// One turn of a lock-score pool.
#[derive(Clone, Copy, Debug)]
pub struct LockTurn<'a> {
    pub sid: StreamId,
    pub fingerprint: u64,
    pub sigs: TurnSigs<'a>,
}

/// A [`LockTurn`] held: its stored window shared, not copied — what a thread
/// that is not the arena's sends there.
#[derive(Clone, Debug)]
pub struct HeldLockTurn {
    pub sid: StreamId,
    pub window: SigWindow,
}

impl HeldLockTurn {
    /// The turn this holds, its fingerprint its window's.
    pub fn view(&self) -> LockTurn<'_> {
        LockTurn {
            sid: self.sid,
            fingerprint: self.window.fingerprint(),
            sigs: TurnSigs::from(&self.window),
        }
    }
}

/// What one lock-score launch found, and what it cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LockScores {
    /// Each question row's spread at each signed layer, `[row × 3 + layer]`.
    pub sd: Vec<f32>,
    /// Each question row's sections of the sample it reaches θ in, and the
    /// weight that gave it (`sig_v2::lock_weights`), `[row]`.
    pub counts: Vec<u32>,
    pub weights: Vec<f32>,
    /// Each question's score in each turn, `[question × turns + turn]`: the
    /// largest run sum in levels, 0 where no pair reaches θ.
    pub scores: Vec<u32>,
    /// Each pool turn's tokens the launch read, in pool order: a turn's run
    /// is these tokens, packed in order.
    pub kept: Vec<Arc<KeepMask>>,
    pub tokens: usize,
    pub pages: usize,
    /// Turns the launch had to upload, and their bytes.
    pub uploaded_turns: usize,
    pub uploaded_bytes: u64,
    /// The gallery's page bytes once the pool stood.
    pub gallery_bytes: u64,
    pub ensure_ms: f64,
    pub tables_ms: f64,
    pub kernel_ms: f64,
    pub unpin_ms: f64,
}

/// Whether two masks of one turn keep the same tokens.
fn same_tokens(a: &KeepMask, b: &KeepMask) -> bool {
    a.len() == b.len() && a.kept() == b.kept() && (a.kept() == a.len() || a == b)
}

/// The kernel's slot tables for turns standing at `addrs`, each page holding
/// every signed layer: one address per (page, layer), one header address per
/// page, and each turn's first slot and tokens.
pub(super) struct LockTables {
    pub page_ptr: Vec<u64>,
    pub page_head: Vec<u64>,
    pub entry_slots: Vec<u32>,
    pub sec_slot: Vec<i32>,
    pub sec_len: Vec<i32>,
}

/// [`LockTables`] for turns of `lens` tokens whose pages stand at `addrs`.
pub(super) fn lock_tables(addrs: &[&[u64]], lens: &[usize]) -> LockTables {
    let all = GroupSet::all(SIG_LAYERS);
    let region = (PAGE_TOKENS * GROUP_WORDS * std::mem::size_of::<u64>()) as u64;
    let strip = (header_at(all) * std::mem::size_of::<u64>()) as u64;
    let n_pages: usize = addrs.iter().map(|a| a.len()).sum();
    let mut t = LockTables {
        page_ptr: Vec::with_capacity(n_pages * SIG_LAYERS),
        page_head: Vec::with_capacity(n_pages),
        entry_slots: Vec::with_capacity(n_pages),
        sec_slot: Vec::with_capacity(addrs.len()),
        sec_len: Vec::with_capacity(addrs.len()),
    };
    for (turn, &len) in addrs.iter().zip(lens) {
        t.sec_slot.push((t.page_head.len() * PAGE_TOKENS) as i32);
        t.sec_len.push(len as i32);
        for (p, &addr) in turn.iter().enumerate() {
            for l in 0..SIG_LAYERS {
                t.page_ptr.push(addr + l as u64 * region);
            }
            t.page_head.push(addr + strip);
            let filled = (len - p * PAGE_TOKENS).min(PAGE_TOKENS);
            t.entry_slots.push(if filled == PAGE_TOKENS {
                u32::MAX
            } else {
                (1u32 << filled) - 1
            });
        }
    }
    t
}

/// The questions' rows as the kernel reads them: three layers of int8 values
/// a row, back to back, and each row's head scales, `[row × 3 × heads]`.
fn probe_buffers(rows: &[ProbeRows]) -> (Vec<i8>, Vec<f32>) {
    let values = rows
        .iter()
        .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let scales = rows
        .iter()
        .flat_map(|r| r.scales.iter().flat_map(|v| v.iter().copied()))
        .collect();
    (values, scales)
}

impl GalleryArena {
    /// Score `questions` — each one's rows, `rows[..]` in question order with
    /// `q_rows[i]` of them — against every turn of `pool` with runs at
    /// `theta` levels (`sig_v2::lock_score::THETA` in production), each row
    /// weighted by how common its lock is at `beta`
    /// (`sig_v2::lock_weights::LOCK_BETA` in production), each turn read as
    /// the tokens `keep` keeps (`three_phase::formulas::LOCK_KEEP` in
    /// production), the pool made resident and pinned for the launches.
    pub fn lock_scores(
        &self,
        pool: &[LockTurn<'_>],
        rows: &[ProbeRows],
        q_rows: &[usize],
        theta: i32,
        beta: f64,
        keep: Keep,
    ) -> Result<LockScores> {
        let Device::Cuda(dev) = &self.device else {
            candle::bail!("lock scores require CUDA");
        };
        if q_rows.iter().sum::<usize>() != rows.len() {
            candle::bail!(
                "lock scores: {} rows for questions of {} in all",
                rows.len(),
                q_rows.iter().sum::<usize>()
            );
        }
        if let Some(n) = q_rows.iter().find(|&&n| n == 0 || n > LOCK_QUESTION_ROWS) {
            candle::bail!("lock scores: a question of {n} rows, not 1 to {LOCK_QUESTION_ROWS}");
        }
        if rows.len() > LOCK_LAUNCH_ROWS {
            candle::bail!(
                "lock scores: {} rows in one launch, more than {LOCK_LAUNCH_ROWS}",
                rows.len()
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
                keep,
            })
            .collect();
        let sids: Vec<StreamId> = pool.iter().map(|t| t.sid).collect();
        let t_ensure = Instant::now();
        // The codebook trained and every turn's mask under `keep` computed, in
        // parallel, before the uploads read them.
        self.prepare_keeps(pool.iter().map(|t| (t.sid, t.sigs, t.fingerprint, keep)))?;
        let ensured = self.scan_ensure_all(&wanted)?;
        let masks: Vec<Arc<KeepMask>> = pool
            .iter()
            .map(|t| self.reader_mask(t.sid, t.fingerprint, t.sigs, keep))
            .collect();
        let ensure_ms = t_ensure.elapsed().as_secs_f64() * 1e3;
        let scored = self.launch_lock_score(dev, pool, &ensured, &masks, rows, q_rows, theta, beta);
        let t_unpin = Instant::now();
        self.unpin_all(&sids);
        let unpin_ms = t_unpin.elapsed().as_secs_f64() * 1e3;
        let mut scores = scored?;
        scores.kept = masks;
        scores.ensure_ms = ensure_ms;
        scores.unpin_ms = unpin_ms;
        scores.uploaded_turns = ensured.iter().filter(|e| e.uploaded).count();
        scores.uploaded_bytes = ensured
            .iter()
            .filter(|e| e.uploaded)
            .map(|e| e.addrs.len() as u64 * self.page_bytes_for(all))
            .sum();
        scores.gallery_bytes = self.page_bytes();
        Ok(scores)
    }

    /// The launches over turns already resident and pinned (`ensured`, in
    /// pool order), each read as the tokens `masks` keep: where it stands
    /// holding exactly those, or staged for the launch where it stands wider.
    #[allow(clippy::too_many_arguments)]
    fn launch_lock_score(
        &self,
        dev: &CudaDevice,
        pool: &[LockTurn<'_>],
        ensured: &[Ensured],
        masks: &[Arc<KeepMask>],
        rows: &[ProbeRows],
        q_rows: &[usize],
        theta: i32,
        beta: f64,
    ) -> Result<LockScores> {
        let all = self.all_groups();
        let t_tables = Instant::now();
        // A turn standing with other tokens than the lock reads, or without
        // every layer, is staged under the lock's own mask.
        let wider: Vec<usize> = ensured
            .iter()
            .zip(masks)
            .enumerate()
            .filter(|(_, (e, m))| !e.groups.covers(all) || !same_tokens(&e.mask, m))
            .map(|(t, _)| t)
            .collect();
        let page = page_bytes(SIG_LAYERS);
        let counts: Vec<usize> = wider.iter().map(|&t| pages_for(masks[t].kept())).collect();
        let stage_bytes = counts.iter().sum::<usize>() * page;
        let stream = dev.cuda_stream();
        // The staged pages stand in the wave thread's transient tier for the
        // launches and go with them.
        let tier = if wider.is_empty() {
            None
        } else {
            Some(Transient::open(&stream, &[stage_bytes.max(1)])?)
        };
        let _eager = dev.pause_capture()?;
        let mut addrs: Vec<&[u64]> = ensured.iter().map(|e| e.addrs.as_slice()).collect();
        let staged_addrs = match &tier {
            None => Vec::new(),
            Some(tier) => {
                let p_pages = tier.carve(stage_bytes.max(1))?;
                let turns: Vec<_> = wider
                    .iter()
                    .map(|&t| (pool[t].sigs, Arc::clone(&masks[t])))
                    .collect();
                let host = lay_pages(&turns, SIG_LAYERS);
                // SAFETY: the range is this launch's, carved above, and the
                // launches read it on the same stream.
                unsafe { upload(dev, &stream, p_pages, &host)? };
                page_addrs(p_pages, &counts, page)
            }
        };
        for (&t, a) in wider.iter().zip(&staged_addrs) {
            addrs[t] = a.as_slice();
        }
        let lens: Vec<usize> = masks.iter().map(|m| m.kept()).collect();
        let t = lock_tables(&addrs, &lens);
        let n_pages = t.page_head.len();
        let entry_page: Vec<u32> = (0..n_pages as u32).collect();
        let (values, scales) = probe_buffers(rows);
        let lut: Vec<f32> = (0..=255u8).map(decode_scale).collect();
        let q: Vec<i32> = q_rows.iter().map(|&n| n as i32).collect();
        let d_page_ptr = Held::from_host(dev, &t.page_ptr)?;
        let d_page_head = Held::from_host(dev, &t.page_head)?;
        let d_entry_page = Held::from_host(dev, &entry_page)?;
        let d_entry_slots = Held::from_host(dev, &t.entry_slots)?;
        let d_lut = Held::from_host(dev, &lut)?;
        let d_rows = Held::from_host(dev, &values)?;
        let d_scales = Held::from_host(dev, &scales)?;
        let n_sec = pool.len();
        let sample = sample_sections(n_sec, LOCK_SAMPLE);
        let row_stride = (values.len() / rows.len().max(1)) as i32;
        // SAFETY: each is written whole by the launch that fills it.
        let mut d_sd = unsafe { Held::<f32>::alloc(dev, rows.len() * SIG_LAYERS)? };
        let mut d_hit = unsafe { Held::<u8>::alloc(dev, rows.len() * sample.len())? };
        let mut d_score = unsafe { Held::<u32>::alloc(dev, q_rows.len() * n_sec)? };
        let tables_ms = t_tables.elapsed().as_secs_f64() * 1e3;

        let t_kernel = Instant::now();
        // The spreads, and each row's hits over the sample.
        let rc = {
            let (p_page_ptr, _a) = d_page_ptr.device_ptr(&stream);
            let (p_page_head, _b) = d_page_head.device_ptr(&stream);
            let (p_entry_page, _c) = d_entry_page.device_ptr(&stream);
            let (p_entry_slots, _d) = d_entry_slots.device_ptr(&stream);
            let (p_lut, _e) = d_lut.device_ptr(&stream);
            let (p_rows, _f) = d_rows.device_ptr(&stream);
            let (p_scales, _g) = d_scales.device_ptr(&stream);
            let (p_sd, _h) = d_sd.device_ptr_mut(&stream);
            let (p_hit, _i) = d_hit.device_ptr_mut(&stream);
            // SAFETY: every array is sized as the launcher's contract states,
            // and every page it names is pinned until the caller unpins.
            unsafe {
                run_prov_lock_count(
                    p_page_ptr as *const u64,
                    p_page_head as *const u64,
                    p_entry_page as *const u32,
                    p_entry_slots as *const u32,
                    (n_pages * PAGE_TOKENS) as i32,
                    p_lut as *const f32,
                    p_rows as *const i8,
                    row_stride,
                    p_scales as *const f32,
                    q.as_ptr(),
                    q.len() as i32,
                    t.sec_slot.as_ptr(),
                    t.sec_len.as_ptr(),
                    n_sec as i32,
                    sample.as_ptr(),
                    sample.len() as i32,
                    SEG_TOKENS,
                    theta,
                    p_sd as *mut f32,
                    p_hit as *mut u8,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            // Work may be in flight: drain before the caller unpins the pages.
            let _ = stream.synchronize();
            candle::bail!(
                "lock scores: run_prov_lock_count returned {rc} over {n_pages} pages, {} \
                 rows, {n_sec} turns",
                rows.len()
            );
        }
        let counts = hit_counts(&stream.memcpy_dtov(&*d_hit).w()?, rows.len(), sample.len());
        let weights = row_weights(&counts, q_rows, beta);
        let d_weight = Held::from_host(dev, &weights)?;
        // Every section, under those spreads and weights.
        let rc = {
            let (p_page_ptr, _a) = d_page_ptr.device_ptr(&stream);
            let (p_page_head, _b) = d_page_head.device_ptr(&stream);
            let (p_entry_page, _c) = d_entry_page.device_ptr(&stream);
            let (p_entry_slots, _d) = d_entry_slots.device_ptr(&stream);
            let (p_lut, _e) = d_lut.device_ptr(&stream);
            let (p_rows, _f) = d_rows.device_ptr(&stream);
            let (p_scales, _g) = d_scales.device_ptr(&stream);
            let (p_sd, _h) = d_sd.device_ptr(&stream);
            let (p_weight, _i) = d_weight.device_ptr(&stream);
            let (p_score, _j) = d_score.device_ptr_mut(&stream);
            // SAFETY: as the count launch's.
            unsafe {
                run_prov_lock_score(
                    p_page_ptr as *const u64,
                    p_page_head as *const u64,
                    p_entry_page as *const u32,
                    p_entry_slots as *const u32,
                    (n_pages * PAGE_TOKENS) as i32,
                    p_lut as *const f32,
                    p_rows as *const i8,
                    row_stride,
                    p_scales as *const f32,
                    q.as_ptr(),
                    q.len() as i32,
                    t.sec_slot.as_ptr(),
                    t.sec_len.as_ptr(),
                    n_sec as i32,
                    SEG_TOKENS,
                    theta,
                    p_sd as *const f32,
                    p_weight as *const f32,
                    p_score as *mut u32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            let _ = stream.synchronize();
            candle::bail!(
                "lock scores: run_prov_lock_score returned {rc} over {n_pages} pages, {} \
                 rows, {n_sec} turns",
                rows.len()
            );
        }
        let sd = stream.memcpy_dtov(&*d_sd).w()?;
        let scores = stream.memcpy_dtov(&*d_score).w()?;
        let kernel_ms = t_kernel.elapsed().as_secs_f64() * 1e3;
        Ok(LockScores {
            sd,
            counts,
            weights,
            scores,
            tokens: lens.iter().sum(),
            pages: n_pages,
            tables_ms,
            kernel_ms,
            ..LockScores::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One section a turn, each from its own first slot**: turns of 40 and
    /// 32 tokens on pages at 0x1000, 0x3000 and 0x9000. Page 1 is a partial
    /// page of 8 slots; every page gives three layer addresses 2,560 bytes
    /// apart and its header strip at 7,680.
    #[test]
    fn each_turn_is_a_section_from_its_first_slot() {
        let t = lock_tables(&[&[0x1000, 0x3000], &[0x9000]], &[40, 32]);
        assert_eq!(
            t.page_ptr,
            vec![0x1000, 0x1A00, 0x2400, 0x3000, 0x3A00, 0x4400, 0x9000, 0x9A00, 0xA400]
        );
        assert_eq!(t.page_head, vec![0x2E00, 0x4E00, 0xAE00]);
        assert_eq!(t.entry_slots, vec![u32::MAX, 0xFF, u32::MAX]);
        assert_eq!((t.sec_slot, t.sec_len), (vec![0, 64], vec![40, 32]));
    }

    /// **Two masks keep the same tokens when their bits agree**: every one of
    /// four as a count and as four set bits is the same; the first and third
    /// of four is not every one, nor the first and fourth; a mask of three
    /// is not one of four.
    #[test]
    fn masks_keep_the_same_tokens_when_their_bits_agree() {
        let every = KeepMask::all(4);
        let bits = KeepMask::from_bools(&[true; 4]);
        let some = KeepMask::from_bools(&[true, false, true, false]);
        let other = KeepMask::from_bools(&[true, false, false, true]);
        assert!(same_tokens(&every, &bits));
        assert!(same_tokens(&some, &some.clone()));
        assert!(!same_tokens(&every, &some));
        assert!(!same_tokens(&some, &other));
        assert!(!same_tokens(&KeepMask::all(3), &every));
    }

    /// **A question's rows go up as the harness's**: three layers of values a
    /// row back to back, then the scales row by row.
    #[test]
    fn probe_rows_go_up_layer_by_layer() {
        let row = |v: i8| ProbeRows {
            values: [vec![v, v + 1], vec![v + 2], vec![v + 3]],
            scales: [vec![1.0], vec![2.0, 3.0], vec![4.0]],
        };
        let (values, scales) = probe_buffers(&[row(10), row(20)]);
        assert_eq!(values, vec![10, 11, 12, 13, 20, 21, 22, 23]);
        assert_eq!(scales, vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
    }
}
