//! The fused phase-lock kernels (`prov_lock_score.cu`) over a pool of
//! sections: the pool laid out as the gallery lays its pages, copied to the
//! device with every question's rows, its rows' hits counted over the sample
//! and its sections scored under the weights they give, timed.

use std::ffi::c_void;
use std::time::Instant;

use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod};
use candle::Device;
use candle_conversation::provenance::sig_v2::lock_score::THETA;
use candle_conversation::provenance::sig_v2::lock_weights::{
    hit_counts, row_weights, sample_sections, LOCK_BETA, LOCK_SAMPLE,
};
use candle_conversation::provenance::sig_v2::scale::decode_scale;
use candle_conversation::provenance::sig_v2::{ProbeRows, SigRecord, SIG_LAYERS};
use candle_kernels::provenance::{run_prov_lock_count, run_prov_lock_score};

use crate::attention::{HEAD_DIM, N_KV_HEAD};
use crate::gallery_pages::{lay_out, PAGE, PAGE_BYTES, REGION};

/// Columns a CTA scores of a section.
const SEG_TOKENS: i32 = 1024;
/// A probe row's bytes: three layers of 512.
const ROW: usize = SIG_LAYERS * N_KV_HEAD * HEAD_DIM;

/// The kernel's answer over a pool.
pub struct DeviceLocks {
    /// Each question row's spread at each layer, `[row][layer]`.
    pub sd: Vec<f32>,
    /// Each question row's weight, `[row]`.
    pub weights: Vec<f32>,
    /// Each question's score of each section, `[question][section]`, in
    /// levels; 0 where no pair reaches θ.
    pub scores: Vec<u32>,
    /// The first launch, and the median of `reps` more, in milliseconds.
    pub first_ms: f64,
    pub median_ms: f64,
}

/// Every question (`q_rows[q]` of `rows`, in order) against every section of
/// `records`, on device 0: one launch, then `reps` more timed.
pub fn device_lock_scores(
    records: &[Vec<SigRecord>],
    rows: &[ProbeRows],
    q_rows: &[i32],
    reps: usize,
) -> anyhow::Result<DeviceLocks> {
    let total = rows.len();
    let pages = lay_out(records);
    let device = Device::new_cuda(0)?;
    let Device::Cuda(dev) = &device else {
        anyhow::bail!("not a CUDA device");
    };
    let stream = dev.cuda_stream();
    let d_pages = stream_memcpy_stod(&stream, &pages.bytes)?;
    let base = {
        let (p, _g) = d_pages.device_ptr(&stream);
        p
    };
    let n_pages = pages.n_pages();
    let page_ptr: Vec<u64> = (0..n_pages)
        .flat_map(|e| (0..SIG_LAYERS).map(move |g| base + (e * PAGE_BYTES + g * REGION) as u64))
        .collect();
    let page_head: Vec<u64> = (0..n_pages)
        .map(|e| base + (e * PAGE_BYTES + SIG_LAYERS * REGION) as u64)
        .collect();
    let entry_page: Vec<u32> = (0..n_pages as u32).collect();
    let probe_bytes: Vec<i8> = rows
        .iter()
        .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
        .collect();
    anyhow::ensure!(
        probe_bytes.len() == total * ROW,
        "a probe row is {ROW} bytes"
    );
    let probe_scales: Vec<f32> = rows
        .iter()
        .flat_map(|r| r.scales.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let lut: Vec<f32> = (0..=255u8).map(decode_scale).collect();
    let d_page_ptr = stream_memcpy_stod(&stream, &page_ptr)?;
    let d_page_head = stream_memcpy_stod(&stream, &page_head)?;
    let d_entry_page = stream_memcpy_stod(&stream, &entry_page)?;
    let d_entry_slots = stream_memcpy_stod(&stream, &pages.entry_slots)?;
    let d_lut = stream_memcpy_stod(&stream, &lut)?;
    let d_rows = stream_memcpy_stod(&stream, &probe_bytes)?;
    let d_scales = stream_memcpy_stod(&stream, &probe_scales)?;
    let n_sec = records.len();
    let sample = sample_sections(n_sec, LOCK_SAMPLE);
    let q_rows_us: Vec<usize> = q_rows.iter().map(|&n| n as usize).collect();
    // SAFETY: each is written whole by the launch that fills it.
    let mut d_sd = unsafe { stream_alloc::<f32>(&stream, total * SIG_LAYERS) }?;
    let mut d_hit = unsafe { stream_alloc::<u8>(&stream, total * sample.len()) }?;
    let mut d_score = unsafe { stream_alloc::<u32>(&stream, q_rows.len() * n_sec) }?;

    // The count launch, the weights from its hits, then the score launch.
    let mut launch = || -> anyhow::Result<Vec<f32>> {
        {
            let (p_page_ptr, _a) = d_page_ptr.device_ptr(&stream);
            let (p_page_head, _b) = d_page_head.device_ptr(&stream);
            let (p_entry_page, _c) = d_entry_page.device_ptr(&stream);
            let (p_entry_slots, _d) = d_entry_slots.device_ptr(&stream);
            let (p_lut, _e) = d_lut.device_ptr(&stream);
            let (p_rows, _f) = d_rows.device_ptr(&stream);
            let (p_scales, _g) = d_scales.device_ptr(&stream);
            let (p_sd, _h) = d_sd.device_ptr_mut(&stream);
            let (p_hit, _i) = d_hit.device_ptr_mut(&stream);
            // SAFETY: every array is sized as the launcher's contract states.
            let rc = unsafe {
                run_prov_lock_count(
                    p_page_ptr as *const u64,
                    p_page_head as *const u64,
                    p_entry_page as *const u32,
                    p_entry_slots as *const u32,
                    (n_pages * PAGE) as i32,
                    p_lut as *const f32,
                    p_rows as *const i8,
                    ROW as i32,
                    p_scales as *const f32,
                    q_rows.as_ptr(),
                    q_rows.len() as i32,
                    pages.sec_slot.as_ptr(),
                    pages.sec_len.as_ptr(),
                    n_sec as i32,
                    sample.as_ptr(),
                    sample.len() as i32,
                    SEG_TOKENS,
                    THETA,
                    p_sd as *mut f32,
                    p_hit as *mut u8,
                    stream.cu_stream() as *mut c_void,
                )
            };
            anyhow::ensure!(rc == 0, "run_prov_lock_count returned {rc}");
        }
        let counts = hit_counts(&stream.memcpy_dtov(&d_hit)?, total, sample.len());
        let weights = row_weights(&counts, &q_rows_us, LOCK_BETA);
        let d_weight = stream_memcpy_stod(&stream, &weights)?;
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
        // SAFETY: every array is sized as the launcher's contract states.
        let rc = unsafe {
            run_prov_lock_score(
                p_page_ptr as *const u64,
                p_page_head as *const u64,
                p_entry_page as *const u32,
                p_entry_slots as *const u32,
                (n_pages * PAGE) as i32,
                p_lut as *const f32,
                p_rows as *const i8,
                ROW as i32,
                p_scales as *const f32,
                q_rows.as_ptr(),
                q_rows.len() as i32,
                pages.sec_slot.as_ptr(),
                pages.sec_len.as_ptr(),
                n_sec as i32,
                SEG_TOKENS,
                THETA,
                p_sd as *const f32,
                p_weight as *const f32,
                p_score as *mut u32,
                stream.cu_stream() as *mut c_void,
            )
        };
        anyhow::ensure!(rc == 0, "run_prov_lock_score returned {rc}");
        stream.synchronize()?;
        Ok(weights)
    };
    let t = Instant::now();
    let weights = launch()?;
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        launch()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let median_ms = times.get(times.len() / 2).copied().unwrap_or(first_ms);
    Ok(DeviceLocks {
        sd: stream.memcpy_dtov(&d_sd)?,
        weights,
        scores: stream.memcpy_dtov(&d_score)?,
        first_ms,
        median_ms,
    })
}
