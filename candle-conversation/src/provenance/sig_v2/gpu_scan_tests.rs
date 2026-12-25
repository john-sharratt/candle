//! The version-2 scan kernels (`bdp_v2.cu`, `bdp_v2_heads.cu`,
//! `prov_lock_score.cu`) against their CPU references ([`super::scan_ref`],
//! [`super::dot`], [`super::lock_score`]), on pages laid out by hand.

use core::ffi::c_void;

use candle::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod};
use candle::Device;
use candle_kernels::provenance::{
    run_bdp_v2_heads, run_bdp_v2_scan, run_prov_lock_count, run_prov_lock_score, BdpStats,
};

use super::capture::sign_token;
use super::dot::{reverse_logit, scaled};
use super::lock_score::{row_hits, section_locks, section_score, RowStats, THETA};
use super::lock_weights::{hit_counts, row_weights};
use super::models::qwen4exp;
use super::probe::{live_rows, stored_rows, ProbeRows};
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

/// `n` records from seeds `seed ..`.
fn records(params: &SigParams, seed: usize, n: usize) -> Vec<SigRecord> {
    (0..n).map(|t| record(params, seed + t)).collect()
}

/// **The fused lock score matches the reference exactly**, given the spreads
/// it measured and the row weights its hits give at β 1; its spreads match
/// the reference's to f32 rounding, and each row's hits are the sections
/// (the whole pool its sample) where the reference's locks reach θ in it.
///
/// Two questions (20 and 12 tokens, their rows the stored signatures of their
/// own records) against four sections:
/// - one that echoes question A across the first chunk's edge (columns 110 to
///   130 of 300), so a run is carried from chunk to chunk;
/// - one of 700 tokens that echoes question B across a segment's edge (at
///   250 with segments of 64) and question A near its end;
/// - one of other tokens, and one too short for the filter.
///
/// Run with segments of 64 and of 1024: a run cut by a segment's edge is
/// whole in the next segment's CTA, so both give the reference's scores.
#[test]
fn the_fused_lock_score_matches_the_reference() {
    let Ok(device) = Device::new_cuda(0) else {
        return;
    };
    let Device::Cuda(dev) = &device else {
        return;
    };
    let params = qwen4exp::params();
    let qa = records(&params, 50_000, 20);
    let qb = records(&params, 51_000, 12);
    let mut echo_a = records(&params, 60_000, 110);
    echo_a.extend(qa.iter().cloned());
    echo_a.extend(records(&params, 61_000, 170));
    let mut long = records(&params, 62_000, 250);
    long.extend(qb.iter().cloned());
    long.extend(records(&params, 63_000, 400));
    long.extend(qa.iter().cloned());
    long.extend(records(&params, 64_000, 18));
    let other = records(&params, 65_000, 41);
    let short = records(&params, 66_000, 6);
    let sections = vec![echo_a, long, other, short];
    let questions = [qa, qb];

    let pages = lay_out(&sections);
    let n_entries = pages.entry_case.len();
    let q_rows: Vec<i32> = questions.iter().map(|q| q.len() as i32).collect();
    let rows: Vec<ProbeRows> = questions
        .iter()
        .flatten()
        .map(|r| stored_rows(&params, r))
        .collect();
    let probe_bytes: Vec<i8> = rows
        .iter()
        .flat_map(|r| r.values.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let probe_scales: Vec<f32> = rows
        .iter()
        .flat_map(|r| r.scales.iter().flat_map(|v| v.iter().copied()))
        .collect();
    let lut: Vec<f32> = (0..=255u8).map(decode_scale).collect();
    let mut sec_slot = Vec::new();
    let mut first_page = 0usize;
    for s in &sections {
        sec_slot.push((first_page * PAGE) as i32);
        first_page += s.len().div_ceil(PAGE);
    }
    let sec_len: Vec<i32> = sections.iter().map(|s| s.len() as i32).collect();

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
    let d_page_ptr = stream_memcpy_stod(&stream, &page_ptr).unwrap();
    let d_page_head = stream_memcpy_stod(&stream, &page_head).unwrap();
    let d_entry_page = stream_memcpy_stod(&stream, &entry_page).unwrap();
    let d_entry_slots = stream_memcpy_stod(&stream, &pages.entry_slots).unwrap();
    let d_lut = stream_memcpy_stod(&stream, &lut).unwrap();
    let d_rows = stream_memcpy_stod(&stream, &probe_bytes).unwrap();
    let d_scales = stream_memcpy_stod(&stream, &probe_scales).unwrap();

    // The sample is the whole pool: every section's hits are counted.
    let sample: Vec<i32> = (0..sections.len() as i32).collect();
    let q_rows_us: Vec<usize> = q_rows.iter().map(|&n| n as usize).collect();
    let launch = |seg_tokens: i32| -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<u32>) {
        // SAFETY: every output is written whole by the launch that fills it.
        let mut d_sd = unsafe { stream_alloc::<f32>(&stream, rows.len() * LAYERS) }.unwrap();
        let mut d_hit = unsafe { stream_alloc::<u8>(&stream, rows.len() * sample.len()) }.unwrap();
        let mut d_score =
            unsafe { stream_alloc::<u32>(&stream, questions.len() * sections.len()) }.unwrap();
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
                    (n_entries * PAGE) as i32,
                    p_lut as *const f32,
                    p_rows as *const i8,
                    ROW as i32,
                    p_scales as *const f32,
                    q_rows.as_ptr(),
                    q_rows.len() as i32,
                    sec_slot.as_ptr(),
                    sec_len.as_ptr(),
                    sections.len() as i32,
                    sample.as_ptr(),
                    sample.len() as i32,
                    seg_tokens,
                    THETA,
                    p_sd as *mut f32,
                    p_hit as *mut u8,
                    stream.cu_stream() as *mut c_void,
                )
            };
            assert_eq!(rc, 0, "count launch, segments of {seg_tokens}");
            stream.synchronize().unwrap();
        }
        let counts = hit_counts(
            &stream.memcpy_dtov(&d_hit).unwrap(),
            rows.len(),
            sample.len(),
        );
        let weights = row_weights(&counts, &q_rows_us, 1.0);
        let d_weight = stream_memcpy_stod(&stream, &weights).unwrap();
        {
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
                    (n_entries * PAGE) as i32,
                    p_lut as *const f32,
                    p_rows as *const i8,
                    ROW as i32,
                    p_scales as *const f32,
                    q_rows.as_ptr(),
                    q_rows.len() as i32,
                    sec_slot.as_ptr(),
                    sec_len.as_ptr(),
                    sections.len() as i32,
                    seg_tokens,
                    THETA,
                    p_sd as *const f32,
                    p_weight as *const f32,
                    p_score as *mut u32,
                    stream.cu_stream() as *mut c_void,
                )
            };
            assert_eq!(rc, 0, "score launch, segments of {seg_tokens}");
            stream.synchronize().unwrap();
        }
        (
            stream.memcpy_dtov(&d_sd).unwrap(),
            counts,
            weights,
            stream.memcpy_dtov(&d_score).unwrap(),
        )
    };
    let (sd, counts, weights, score) = launch(64);
    let (sd_wide, counts_wide, _, score_wide) = launch(1024);
    assert_eq!(sd, sd_wide, "spreads, whatever the segments");
    assert_eq!(counts, counts_wide, "hits, whatever the segments");
    assert_eq!(score, score_wide, "scores, whatever the segments");

    // Each question's readings against each section, `[layer][t][i]`.
    let p = &params;
    let readings = |q: &[ProbeRows], sec: &[SigRecord]| -> Vec<Vec<f32>> {
        (0..LAYERS)
            .map(|l| {
                sec.iter()
                    .flat_map(|r| q.iter().map(move |row| scaled(p, row, r, l)))
                    .collect()
            })
            .collect()
    };
    let mut row0 = 0usize;
    for (qi, q) in questions.iter().enumerate() {
        let qr = &rows[row0..row0 + q.len()];
        let maps: Vec<Vec<Vec<f32>>> = sections.iter().map(|s| readings(qr, s)).collect();
        // The spreads: every pool token, every layer.
        let got_sd: Vec<Vec<f32>> = (0..LAYERS)
            .map(|l| (0..q.len()).map(|i| sd[(row0 + i) * LAYERS + l]).collect())
            .collect();
        for l in 0..LAYERS {
            for i in 0..q.len() {
                let mut st = RowStats::default();
                for m in &maps {
                    for t in 0..m[l].len() / q.len() {
                        st.add(m[l][t * q.len() + i]);
                    }
                }
                let want = st.mean_sd().1;
                let got = got_sd[l][i];
                assert!(
                    (got - want).abs() <= 1e-5 * want,
                    "question {qi} row {i} layer {l}: spread {got} against {want}"
                );
            }
        }
        // The hits: the sections where the summed locks reach θ in a row.
        let mut hits = vec![0u32; q.len()];
        for m in &maps {
            let locks = section_locks(
                [&m[0], &m[1], &m[2]],
                q.len(),
                [&got_sd[0], &got_sd[1], &got_sd[2]],
            );
            for (h, hit) in hits.iter_mut().zip(row_hits(&locks, q.len(), THETA)) {
                *h += u32::from(hit);
            }
        }
        assert_eq!(&counts[row0..row0 + q.len()], &hits[..], "question {qi}");
        for (s, m) in maps.iter().enumerate() {
            let want = section_score(
                [&m[0], &m[1], &m[2]],
                q.len(),
                [&got_sd[0], &got_sd[1], &got_sd[2]],
                THETA,
                &weights[row0..row0 + q.len()],
            );
            assert_eq!(
                score[qi * sections.len() + s],
                want,
                "question {qi} section {s}"
            );
        }
        row0 += q.len();
    }
    let at = |q: usize, s: usize| score[q * sections.len() + s];
    // A's echo, carried across a chunk's edge, outscores the other section;
    // B's, across a segment's edge, scores; nothing locks in the short one.
    assert!(at(0, 0) > at(0, 2), "question A: its echo over the other");
    assert!(at(1, 1) > at(1, 2), "question B: its echo over the other");
    assert_eq!((at(0, 3), at(1, 3)), (0, 0), "no interior, no lock");
}
