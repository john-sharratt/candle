//! The version-2 scan kernels (`bdp_v2.cu`, `bdp_v2_heads.cu`,
//! `bdp_v2_pairs.cu`, `prov_lock.cu`) against their CPU references
//! ([`super::scan_ref`], [`super::dot`], [`super::locks_ref`]), on pages laid
//! out by hand.

use core::ffi::c_void;

use candle::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod};
use candle::Device;
use candle_kernels::provenance::{
    run_bdp_v2_heads, run_bdp_v2_pairs, run_bdp_v2_scan, run_prov_lock, BdpStats,
};

use super::capture::sign_token;
use super::dot::{reverse_logit, scaled, shape};
use super::locks_ref::{bin, features, filter, interior, pairs, theta, LockFeatures, BINS};
use super::models::qwen4exp;
use super::probe::{live_rows, ProbeRows};
use super::record::{SigRecord, LEVELS_AT, SIGNS_AT};
use super::scale::decode_scale;
use super::scan_ref::{case_stats, enc, CaseStats};
use super::SigParams;

const PAGE: usize = 32;
/// A page's region for one layer: 32 slots' signs, then their levels.
const REGION: usize = PAGE * 64 + PAGE * 16;
const LAYERS: usize = 3;
const ROW: usize = 3 * 512;
/// A page: each layer's region, then the header strip (16 bytes a slot).
const PAGE_BYTES: usize = LAYERS * REGION + PAGE * 16;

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
            let mut page = vec![0u8; PAGE_BYTES];
            for (slot, rec) in chunk.iter().enumerate() {
                let head = LAYERS * REGION + slot * 16;
                page[head..head + 16].copy_from_slice(&rec.0[..16]);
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
        .flat_map(|e| (0..LAYERS).map(move |g| base + (e * PAGE_BYTES + g * REGION) as u64))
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

/// The order-preserving word of a float, as the kernels keep a best value.
fn fenc(f: f32) -> u32 {
    let u = f.to_bits();
    if u & 0x8000_0000 != 0 {
        !u
    } else {
        u | 0x8000_0000
    }
}

fn fdec(e: u32) -> f32 {
    f32::from_bits(if e & 0x8000_0000 != 0 {
        e & 0x7FFF_FFFF
    } else {
        !e
    })
}

/// **The per-head passes match the reference**: phase 1's scaled reading
/// (each case's best exact, its sums to float tolerance), reverse attention's
/// largest logit per (case, head) exactly, and its exp-sum at T = 8 to float
/// tolerance — the probe rows standing as keys.
#[test]
fn the_per_head_passes_match_the_reference() {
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
                .map(|t| record(&params, 20_000 * (c + 1) + t))
                .collect()
        })
        .collect();
    let probes: Vec<ProbeRows> = (0..21).map(|t| rows(&params, 3_000 + t)).collect();
    let pages = lay_out(&cases);
    let n_entries = pages.entry_case.len();
    let n_cases = cases.len();
    let n_q = probes.len();
    let probe_bytes: Vec<i8> = probes
        .iter()
        .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let probe_scales: Vec<f32> = probes
        .iter()
        .flat_map(|r| r.scales.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let lut: Vec<f32> = (0..=255u8).map(decode_scale).collect();

    let stream = dev.cuda_stream();
    let d_pages = stream_memcpy_stod(&stream, &pages.bytes).unwrap();
    let base = {
        let (p, _g) = d_pages.device_ptr(&stream);
        p
    };
    let page_ptr: Vec<u64> = (0..n_entries)
        .flat_map(|e| (0..LAYERS).map(move |g| base + (e * PAGE_BYTES + g * REGION) as u64))
        .collect();
    let page_head: Vec<u64> = (0..n_entries)
        .map(|e| base + (e * PAGE_BYTES + LAYERS * REGION) as u64)
        .collect();
    let entry_page: Vec<u32> = (0..n_entries as u32).collect();
    let group_layer: Vec<i32> = vec![0, 1, 2];
    let d_case = stream_memcpy_stod(&stream, &pages.entry_case).unwrap();
    let d_rows = stream_memcpy_stod(&stream, &probe_bytes).unwrap();
    let d_scales = stream_memcpy_stod(&stream, &probe_scales).unwrap();
    let d_layer = stream_memcpy_stod(&stream, &group_layer).unwrap();
    let d_page_ptr = stream_memcpy_stod(&stream, &page_ptr).unwrap();
    let d_page_head = stream_memcpy_stod(&stream, &page_head).unwrap();
    let d_entry_page = stream_memcpy_stod(&stream, &entry_page).unwrap();
    let d_entry_slots = stream_memcpy_stod(&stream, &pages.entry_slots).unwrap();
    let d_lut = stream_memcpy_stod(&stream, &lut).unwrap();

    let per_case = n_q * LAYERS * n_cases;
    let temp = 8.0f32;
    let run = |mode: i32, max_in: Option<&CudaSlice<u32>>, width: usize| {
        let mut d_max = stream_memcpy_stod(&stream, &vec![0u32; per_case * width]).unwrap();
        let mut d_sum = stream_memcpy_stod(&stream, &vec![0f32; per_case * width]).unwrap();
        let mut d_sq = stream_memcpy_stod(&stream, &vec![0f32; per_case * width]).unwrap();
        {
            let (p_case, _a) = d_case.device_ptr(&stream);
            let (p_rows, _b) = d_rows.device_ptr(&stream);
            let (p_scales, _c) = d_scales.device_ptr(&stream);
            let (p_layer, _d) = d_layer.device_ptr(&stream);
            let (p_page_ptr, _e) = d_page_ptr.device_ptr(&stream);
            let (p_page_head, _f) = d_page_head.device_ptr(&stream);
            let (p_entry_page, _g) = d_entry_page.device_ptr(&stream);
            let (p_entry_slots, _h) = d_entry_slots.device_ptr(&stream);
            let (p_lut, _i) = d_lut.device_ptr(&stream);
            let max_in_ptr = max_in.map(|m| m.device_ptr(&stream));
            let (p_max, _j) = d_max.device_ptr_mut(&stream);
            let (p_sum, _k) = d_sum.device_ptr_mut(&stream);
            let (p_sq, _l) = d_sq.device_ptr_mut(&stream);
            // SAFETY: every array is sized as the launcher's contract states.
            let rc = unsafe {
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
                    max_in_ptr
                        .as_ref()
                        .map_or(std::ptr::null(), |(p, _)| *p as *const u32),
                    temp,
                    (n_entries * PAGE) as i32,
                    n_q as i32,
                    LAYERS as i32,
                    n_cases as i32,
                    ROW as i32,
                    p_max as *mut u32,
                    p_sum as *mut f32,
                    p_sq as *mut f32,
                    stream.cu_stream() as *mut c_void,
                )
            };
            assert_eq!(rc, 0, "mode {mode} launch");
            stream.synchronize().unwrap();
        }
        (d_max, d_sum, d_sq)
    };

    let (s_max, s_sum, s_sq) = run(0, None, 1);
    let (r_max, _, _) = run(1, None, 2);
    let (_, e_sum, _) = run(2, Some(&r_max), 2);
    let s_max = stream.memcpy_dtov(&s_max).unwrap();
    let s_sum = stream.memcpy_dtov(&s_sum).unwrap();
    let s_sq = stream.memcpy_dtov(&s_sq).unwrap();
    let r_max = stream.memcpy_dtov(&r_max).unwrap();
    let e_sum = stream.memcpy_dtov(&e_sum).unwrap();

    let close = |got: f32, want: f64, what: &str| {
        assert!(
            (got as f64 - want).abs() <= 1e-4 * want.abs().max(1.0),
            "{what}: {got} against {want}"
        );
    };
    for (q, row) in probes.iter().enumerate() {
        for l in 0..LAYERS {
            for (c, toks) in cases.iter().enumerate() {
                let at = (q * LAYERS + l) * n_cases + c;
                let xs: Vec<f32> = toks.iter().map(|r| scaled(&params, row, r, l)).collect();
                let best = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(s_max[at], fenc(best), "scaled best q {q} l {l} c {c}");
                close(s_sum[at], xs.iter().map(|&x| x as f64).sum(), "scaled sum");
                close(
                    s_sq[at],
                    xs.iter().map(|&x| (x * x) as f64).sum(),
                    "scaled sum of squares",
                );
                for h in 0..2 {
                    let ys: Vec<f32> = toks
                        .iter()
                        .map(|r| reverse_logit(&params, r, row, l, h))
                        .collect();
                    let m = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(
                        r_max[at * 2 + h],
                        fenc(m),
                        "reverse max q {q} l {l} c {c} h {h}"
                    );
                    assert_eq!(fdec(r_max[at * 2 + h]), m);
                    let want: f64 = ys.iter().map(|&y| ((temp * (y - m)) as f64).exp()).sum();
                    close(e_sum[at * 2 + h], want, "reverse exp-sum");
                }
            }
        }
    }
}

/// **The lock passes match the reference exactly**: every pair, every
/// filtered value, θ and every section's features. A question of 20 tokens
/// against three sections — one that repeats the question's own tokens in
/// order (a long locked run), one of others, one too short to have an
/// interior — on the lock's layers L43 and L47.
#[test]
fn the_lock_passes_match_the_reference() {
    let Ok(device) = Device::new_cuda(0) else {
        return;
    };
    let Device::Cuda(dev) = &device else {
        return;
    };
    let params = qwen4exp::params();
    let q_seeds: Vec<usize> = (0..20).map(|t| 50_000 + t).collect();
    let question: Vec<ProbeRows> = q_seeds.iter().map(|&s| rows(&params, s)).collect();
    let mut echo: Vec<SigRecord> = (0..7).map(|t| record(&params, 60_000 + t)).collect();
    echo.extend(q_seeds.iter().map(|&s| record(&params, s)));
    echo.extend((0..9).map(|t| record(&params, 61_000 + t)));
    let other: Vec<SigRecord> = (0..41).map(|t| record(&params, 62_000 + t)).collect();
    let short: Vec<SigRecord> = (0..6).map(|t| record(&params, 63_000 + t)).collect();
    let sections = vec![echo, other, short];
    let pages = lay_out(&sections);
    let n_entries = pages.entry_case.len();
    let n_q = question.len();

    // μ and σ per layer over every pair of the pool, as pass 1 measures them.
    let w = [0.0f32, 1.0, 1.0];
    let mut mu = [0.0f32; LAYERS];
    let mut sigma = [1.0f32; LAYERS];
    let p = &params;
    for l in 0..LAYERS {
        let xs: Vec<f64> = sections
            .iter()
            .flatten()
            .flat_map(|r| question.iter().map(move |q| shape(p, q, r, l) as f64))
            .collect();
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64;
        mu[l] = m as f32;
        sigma[l] = v.sqrt() as f32;
    }

    let probe_bytes: Vec<i8> = question
        .iter()
        .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let stream = dev.cuda_stream();
    let d_pages = stream_memcpy_stod(&stream, &pages.bytes).unwrap();
    let base = {
        let (p, _g) = d_pages.device_ptr(&stream);
        p
    };
    let page_ptr: Vec<u64> = (0..n_entries)
        .flat_map(|e| (0..LAYERS).map(move |g| base + (e * PAGE_BYTES + g * REGION) as u64))
        .collect();
    let entry_page: Vec<u32> = (0..n_entries as u32).collect();
    // A section starts on its first page: its slot is that page's × 32.
    let mut sec_slot = Vec::new();
    let mut first_page = 0usize;
    for s in &sections {
        sec_slot.push((first_page * PAGE) as i32);
        first_page += s.len().div_ceil(PAGE);
    }
    let sec_len: Vec<i32> = sections.iter().map(|s| s.len() as i32).collect();
    let n_slots = n_entries * PAGE;
    let max_len = *sec_len.iter().max().unwrap();

    let d_case = stream_memcpy_stod(&stream, &pages.entry_case).unwrap();
    let d_rows = stream_memcpy_stod(&stream, &probe_bytes).unwrap();
    let d_page_ptr = stream_memcpy_stod(&stream, &page_ptr).unwrap();
    let d_entry_page = stream_memcpy_stod(&stream, &entry_page).unwrap();
    let d_entry_slots = stream_memcpy_stod(&stream, &pages.entry_slots).unwrap();
    let d_sec_slot = stream_memcpy_stod(&stream, &sec_slot).unwrap();
    let d_sec_len = stream_memcpy_stod(&stream, &sec_len).unwrap();
    let mut d_z = stream_memcpy_stod(&stream, &vec![0f32; n_slots * n_q]).unwrap();
    let mut d_f = stream_memcpy_stod(&stream, &vec![0f32; n_slots * n_q]).unwrap();
    let mut d_hist = stream_memcpy_stod(&stream, &vec![0u32; BINS]).unwrap();
    let mut d_theta = stream_memcpy_stod(&stream, &[0f32]).unwrap();
    let n_sec = sections.len();
    let mut d_peak = stream_memcpy_stod(&stream, &vec![0u64; n_sec]).unwrap();
    let mut d_at_peak = stream_memcpy_stod(&stream, &vec![0u32; n_sec]).unwrap();
    let mut d_longest = stream_memcpy_stod(&stream, &vec![0u32; n_sec]).unwrap();
    let mut d_long = stream_memcpy_stod(&stream, &vec![0u32; n_sec]).unwrap();
    {
        let (p_case, _a) = d_case.device_ptr(&stream);
        let (p_rows, _b) = d_rows.device_ptr(&stream);
        let (p_page_ptr, _c) = d_page_ptr.device_ptr(&stream);
        let (p_entry_page, _d) = d_entry_page.device_ptr(&stream);
        let (p_entry_slots, _e) = d_entry_slots.device_ptr(&stream);
        let (p_sec_slot, _f) = d_sec_slot.device_ptr(&stream);
        let (p_sec_len, _g) = d_sec_len.device_ptr(&stream);
        let (p_z, _h) = d_z.device_ptr_mut(&stream);
        let (p_f, _i) = d_f.device_ptr_mut(&stream);
        let (p_hist, _j) = d_hist.device_ptr_mut(&stream);
        let (p_theta, _k) = d_theta.device_ptr_mut(&stream);
        let (p_peak, _l) = d_peak.device_ptr_mut(&stream);
        let (p_at_peak, _m) = d_at_peak.device_ptr_mut(&stream);
        let (p_longest, _n) = d_longest.device_ptr_mut(&stream);
        let (p_long, _o) = d_long.device_ptr_mut(&stream);
        // SAFETY: every array is sized as the launchers' contracts state.
        let rc = unsafe {
            run_bdp_v2_pairs(
                p_case as *const u32,
                p_rows as *const i8,
                p_page_ptr as *const u64,
                p_entry_page as *const u32,
                p_entry_slots as *const u32,
                w.as_ptr(),
                mu.as_ptr(),
                sigma.as_ptr(),
                n_slots as i32,
                n_q as i32,
                ROW as i32,
                p_z as *mut f32,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "pairs launch");
        // SAFETY: as above.
        let rc = unsafe {
            run_prov_lock(
                p_z as *const f32,
                p_sec_slot as *const i32,
                p_sec_len as *const i32,
                n_sec as i32,
                max_len,
                n_q as i32,
                p_f as *mut f32,
                p_hist as *mut u32,
                p_theta as *mut f32,
                p_peak as *mut u64,
                p_at_peak as *mut u32,
                p_longest as *mut u32,
                p_long as *mut u32,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "lock launch");
        stream.synchronize().unwrap();
    }
    let z = stream.memcpy_dtov(&d_z).unwrap();
    let f = stream.memcpy_dtov(&d_f).unwrap();
    let got_theta = stream.memcpy_dtov(&d_theta).unwrap()[0];
    let peak = stream.memcpy_dtov(&d_peak).unwrap();
    let at_peak = stream.memcpy_dtov(&d_at_peak).unwrap();
    let longest = stream.memcpy_dtov(&d_longest).unwrap();
    let long = stream.memcpy_dtov(&d_long).unwrap();

    let mut hist = vec![0u64; BINS];
    let mut filtered = Vec::new();
    for (s, sec) in sections.iter().enumerate() {
        let want_z = pairs(&params, &question, sec, w, mu, sigma);
        let base = sec_slot[s] as usize * n_q;
        assert_eq!(
            &z[base..base + want_z.len()],
            &want_z[..],
            "section {s} pairs"
        );
        let want_f = filter(&want_z, n_q);
        assert_eq!(
            &f[base..base + want_f.len()],
            &want_f[..],
            "section {s} filter"
        );
        for t in 0..sec.len() {
            for i in 0..n_q {
                if interior(t, i, sec.len(), n_q) {
                    hist[bin(want_f[t * n_q + i])] += 1;
                }
            }
        }
        filtered.push(want_f);
    }
    let want_theta = theta(&hist);
    assert_eq!(got_theta, want_theta, "θ");
    for (s, want_f) in filtered.iter().enumerate() {
        let want = features(want_f, n_q, want_theta);
        let got = LockFeatures {
            peak: if peak[s] == 0 {
                0.0
            } else {
                fdec((peak[s] >> 32) as u32)
            },
            run_at_peak: at_peak[s],
            longest: longest[s],
            long_runs: long[s],
        };
        assert_eq!(got, want, "section {s} features");
    }
    // The echo of the question holds the pool's strongest lock; the section
    // too short for the filter has none.
    assert!(peak[0] > peak[1], "the echo's peak over the other's");
    assert_eq!((peak[2], longest[2]), (0, 0), "no interior, no lock");
}
