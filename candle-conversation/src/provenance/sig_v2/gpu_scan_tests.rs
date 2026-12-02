//! The version-2 scan kernel (`bdp_v2.cu`) against the CPU reference
//! ([`super::scan_ref`]), on pages laid out by hand: every statistic exact,
//! every vote's case exact and its value to float tolerance.

use core::ffi::c_void;

use candle::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod};
use candle::Device;
use candle_kernels::provenance::{run_bdp_v2_scan, BdpStats};

use super::capture::sign_token;
use super::models::qwen4exp;
use super::probe::{live_rows, ProbeRows};
use super::record::{SigRecord, LEVELS_AT, SIGNS_AT};
use super::scan_ref::{case_stats, enc, CaseStats};
use super::SigParams;

const PAGE: usize = 32;
/// A page's region for one layer: 32 slots' signs, then their levels.
const REGION: usize = PAGE * 64 + PAGE * 16;
const LAYERS: usize = 3;
const ROW: usize = 3 * 512;

/// A value in multiples of ⅛ from −8 to 8, from a hash.
fn value(a: usize, b: usize, c: usize) -> f32 {
    let mut x = (a * 1_000_003 + b * 7_919 + c * 104_729) as u64;
    x ^= x >> 13;
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    ((x % 129) as f32 - 64.0) / 8.0
}

/// A token's Q at the three layers, from a seed.
fn q_of(seed: usize) -> [Vec<f32>; LAYERS] {
    [0, 1, 2].map(|l| (0..512).map(|d| value(seed, l, d)).collect())
}

fn record(params: &SigParams, seed: usize) -> SigRecord {
    let q = q_of(seed);
    sign_token(params, [&q[0], &q[1], &q[2]], seed as u32)
}

fn rows(params: &SigParams, seed: usize) -> ProbeRows {
    let q = q_of(seed);
    live_rows(params, [&q[0], &q[1], &q[2]])
}

/// The gallery as the kernel reads it: each case starts a page; a page's
/// slots past its case's end are unscanned.
struct Pages {
    bytes: Vec<u8>,
    entry_case: Vec<u32>,
    entry_slots: Vec<u32>,
}

fn lay_out(cases: &[Vec<SigRecord>]) -> Pages {
    let mut pages = Pages {
        bytes: Vec::new(),
        entry_case: Vec::new(),
        entry_slots: Vec::new(),
    };
    for (c, toks) in cases.iter().enumerate() {
        for chunk in toks.chunks(PAGE) {
            let mut page = vec![0u8; LAYERS * REGION];
            for (slot, rec) in chunk.iter().enumerate() {
                for l in 0..LAYERS {
                    let region = l * REGION;
                    page[region + slot * 64..region + slot * 64 + 64]
                        .copy_from_slice(&rec.0[SIGNS_AT + 64 * l..SIGNS_AT + 64 * (l + 1)]);
                    let lv = region + PAGE * 64 + slot * 16;
                    page[lv..lv + 16]
                        .copy_from_slice(&rec.0[LEVELS_AT + 16 * l..LEVELS_AT + 16 * (l + 1)]);
                }
            }
            pages.bytes.extend_from_slice(&page);
            pages.entry_case.push(c as u32);
            pages.entry_slots.push(if chunk.len() == PAGE {
                u32::MAX
            } else {
                (1u32 << chunk.len()) - 1
            });
        }
    }
    pages
}

/// **Statistics and votes match the reference** over three cases of 40, 70
/// and 18 tokens (partial pages), 37 probe tokens (two tiles, the second
/// partial), at all three layers.
#[test]
fn the_scan_matches_the_reference() {
    let Ok(device) = Device::new_cuda(0) else {
        return;
    };
    let Device::Cuda(dev) = &device else {
        return;
    };
    let params = qwen4exp::params();
    let sizes = [40usize, 70, 18];
    let cases: Vec<Vec<SigRecord>> = sizes
        .iter()
        .enumerate()
        .map(|(c, &n)| {
            (0..n)
                .map(|t| record(&params, 10_000 * (c + 1) + t))
                .collect()
        })
        .collect();
    let probes: Vec<ProbeRows> = (0..37).map(|t| rows(&params, 900 + t)).collect();
    let pages = lay_out(&cases);
    let n_entries = pages.entry_case.len();
    let n_cases = cases.len();

    let probe_bytes: Vec<i8> = probes
        .iter()
        .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
        .collect();
    assert_eq!(probe_bytes.len(), probes.len() * ROW);

    let stream = dev.cuda_stream();
    let d_pages = stream_memcpy_stod(&stream, &pages.bytes).unwrap();
    let base = {
        let (p, _g) = d_pages.device_ptr(&stream);
        p
    };
    let page_ptr: Vec<u64> = (0..n_entries)
        .flat_map(|e| (0..LAYERS).map(move |g| base + ((e * LAYERS + g) * REGION) as u64))
        .collect();
    let entry_page: Vec<u32> = (0..n_entries as u32).collect();
    let group_layer: Vec<i32> = vec![0, 1, 2];
    let seg_tok: Vec<i32> = vec![0, sizes.iter().sum::<usize>() as i32];
    let seg_case: Vec<i32> = vec![0, n_cases as i32];
    let seg_top_k: Vec<i32> = vec![2];

    let d_case = stream_memcpy_stod(&stream, &pages.entry_case).unwrap();
    let d_rows = stream_memcpy_stod(&stream, &probe_bytes).unwrap();
    let d_layer = stream_memcpy_stod(&stream, &group_layer).unwrap();
    let d_seg_tok = stream_memcpy_stod(&stream, &seg_tok).unwrap();
    let d_seg_case = stream_memcpy_stod(&stream, &seg_case).unwrap();
    let d_page_ptr = stream_memcpy_stod(&stream, &page_ptr).unwrap();
    let d_entry_page = stream_memcpy_stod(&stream, &entry_page).unwrap();
    let d_entry_slots = stream_memcpy_stod(&stream, &pages.entry_slots).unwrap();
    let d_top_k = stream_memcpy_stod(&stream, &seg_top_k).unwrap();

    let n_rows = probes.len() * LAYERS;
    let max_k = 2usize;
    // SAFETY: each output is sized for every (probe, group, segment) row.
    let mut d_stats =
        unsafe { stream_alloc::<u8>(&stream, n_rows * std::mem::size_of::<BdpStats>()) }.unwrap();
    let mut d_out_case = unsafe { stream_alloc::<i32>(&stream, n_rows * max_k) }.unwrap();
    let mut d_out_vote = unsafe { stream_alloc::<f32>(&stream, n_rows * max_k) }.unwrap();

    let launch = |stats: bool,
                  d_stats: &mut CudaSlice<u8>,
                  d_out_case: &mut CudaSlice<i32>,
                  d_out_vote: &mut CudaSlice<f32>| {
        let (p_case, _a) = d_case.device_ptr(&stream);
        let (p_rows, _b) = d_rows.device_ptr(&stream);
        let (p_layer, _c) = d_layer.device_ptr(&stream);
        let (p_seg_tok, _d) = d_seg_tok.device_ptr(&stream);
        let (p_seg_case, _e) = d_seg_case.device_ptr(&stream);
        let (p_page_ptr, _f) = d_page_ptr.device_ptr(&stream);
        let (p_entry_page, _g) = d_entry_page.device_ptr(&stream);
        let (p_entry_slots, _h) = d_entry_slots.device_ptr(&stream);
        let (p_top_k, _i) = d_top_k.device_ptr(&stream);
        let (p_stats, _j) = d_stats.device_ptr_mut(&stream);
        let (p_oc, _k) = d_out_case.device_ptr_mut(&stream);
        let (p_ov, _l) = d_out_vote.device_ptr_mut(&stream);
        // SAFETY: every array is sized as the launcher's contract states.
        let rc = unsafe {
            run_bdp_v2_scan(
                p_case as *const u32,
                p_rows as *const i8,
                p_layer as *const i32,
                p_seg_tok as *const i32,
                p_seg_case as *const i32,
                p_page_ptr as *const u64,
                p_entry_page as *const u32,
                p_entry_slots as *const u32,
                p_top_k as *const i32,
                (n_entries * PAGE) as i32,
                probes.len() as i32,
                LAYERS as i32,
                1,
                n_cases as i32,
                ROW as i32,
                max_k as i32,
                p_oc as *mut i32,
                p_ov as *mut f32,
                if stats {
                    p_stats as *mut BdpStats
                } else {
                    std::ptr::null_mut()
                },
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "launch");
        stream.synchronize().unwrap();
    };
    launch(true, &mut d_stats, &mut d_out_case, &mut d_out_vote);
    let raw = stream.memcpy_dtov(&d_stats).unwrap();
    launch(false, &mut d_stats, &mut d_out_case, &mut d_out_vote);
    let out_case = stream.memcpy_dtov(&d_out_case).unwrap();
    let out_vote = stream.memcpy_dtov(&d_out_vote).unwrap();

    let gallery: Vec<(usize, &SigRecord)> = cases
        .iter()
        .enumerate()
        .flat_map(|(c, toks)| toks.iter().map(move |r| (c, r)))
        .collect();
    let n_gal = gallery.len() as f32;
    for (q, row) in probes.iter().enumerate() {
        for l in 0..LAYERS {
            let want: Vec<CaseStats> = case_stats(&params, row, l, &gallery, n_cases)
                .into_iter()
                .map(|s| s.expect("every case has tokens"))
                .collect();
            let i = q * LAYERS + l;
            let sz = std::mem::size_of::<BdpStats>();
            // SAFETY: `raw` holds `n_rows` packed `BdpStats`.
            let got: BdpStats =
                unsafe { std::ptr::read_unaligned(raw[i * sz..].as_ptr() as *const BdpStats) };
            let mut order: Vec<usize> = (0..n_cases).collect();
            order.sort_by(|&a, &b| want[b].max.cmp(&want[a].max).then(a.cmp(&b)));
            let sum: i64 = want.iter().map(|s| s.sum).sum();
            let sumsq: u64 = want.iter().map(|s| s.sumsq).sum();
            assert_eq!(
                (got.a1, got.c1, got.a2, got.c2, got.sum as i64, got.sumsq),
                (
                    enc(want[order[0]].max),
                    order[0] as i32,
                    enc(want[order[1]].max),
                    order[1] as i32,
                    sum,
                    sumsq
                ),
                "probe {q} layer {l}"
            );
            // Votes: the best two cases, each z × (its best − the third's).
            let mean = sum as f32 / n_gal;
            let sd = (sumsq as f32 / n_gal - mean * mean).max(1e-6).sqrt();
            let floor = want[order[2]].max as f32;
            for r in 0..max_k {
                let a = want[order[r]].max as f32;
                let v = ((a - mean) / sd).max(0.0) * (a - floor);
                assert_eq!(
                    out_case[i * max_k + r],
                    order[r] as i32,
                    "probe {q} layer {l} vote {r}"
                );
                let gv = out_vote[i * max_k + r];
                assert!(
                    (gv - v).abs() <= 1e-3 * v.abs().max(1.0),
                    "probe {q} layer {l} vote {r}: {gv} against {v}"
                );
            }
        }
    }
}
