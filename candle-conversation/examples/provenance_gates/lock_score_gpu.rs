//! The fused phase-lock kernel (`prov_lock_score.cu`) over the whole knowledge
//! base: every captured question against every section of every file, on
//! the device, timed, every score checked exactly against the CPU reference
//! (`sig_v2::lock_score`), and where each answer file ranks.
//!
//! The reference's readings are the kernel's arithmetic on the host: each
//! head's integer dot product (a float matmul of the stored values, exact:
//! every product and partial sum is a small integer), then
//! `x = 0 + (qs₀ · gs₀) · acc₀ + (qs₁ · gs₁) · acc₁`. The spreads are the
//! kernel's, checked against the host's to f32 rounding; the scores are
//! then the reference's given them, to the last level.

use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod};
use candle::{Device, Tensor};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::lock_score::{section_score, RowStats, THETA};
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::scale::decode_scale;
use candle_conversation::provenance::sig_v2::{stored_rows, ProbeRows, SigRecord, SIG_LAYERS};
use candle_conversation::substrate::Substrate;
use candle_kernels::provenance::run_prov_lock_score;
use rayon::prelude::*;

use crate::attention::{HEAD_DIM, N_KV_HEAD};
use crate::battery::kb_path;
use crate::gallery_pages::{lay_out, PAGE, PAGE_BYTES, REGION};
use crate::hit_grid::records_of;
use crate::key_reads::section_streams;
use crate::lock_score::{columns, read_question_sigs};
use crate::readings::lock_rank;
use crate::summary::Record;

/// Columns a CTA scores of a section.
const SEG_TOKENS: i32 = 1024;
/// A probe row's bytes: three layers of 512.
const ROW: usize = SIG_LAYERS * N_KV_HEAD * HEAD_DIM;

/// Each head's stored values of `rows` at layer `l`, `[head]` of
/// `[row × 256]` f32.
fn head_values(rows: &[ProbeRows], l: usize) -> candle::Result<Vec<Tensor>> {
    (0..N_KV_HEAD)
        .map(|h| {
            let v: Vec<f32> = rows
                .iter()
                .flat_map(|r| r.values[l][h * HEAD_DIM..(h + 1) * HEAD_DIM].iter())
                .map(|&x| x as f32)
                .collect();
            Tensor::from_vec(v, (rows.len(), HEAD_DIM), &Device::Cpu)
        })
        .collect()
}

/// A section's readings against every question row, `[layer]` of
/// `[t][row]`, in the kernel's arithmetic.
fn readings(
    section: &[ProbeRows],
    questions: &[ProbeRows],
    q_heads: &[Vec<Tensor>],
) -> candle::Result<Vec<Vec<f32>>> {
    let total = questions.len();
    (0..SIG_LAYERS)
        .map(|l| {
            let s_heads = head_values(section, l)?;
            let acc: Vec<Vec<f32>> = (0..N_KV_HEAD)
                .map(|h| {
                    s_heads[h]
                        .matmul(&q_heads[l][h].t()?)?
                        .flatten_all()?
                        .to_vec1::<f32>()
                })
                .collect::<candle::Result<_>>()?;
            let mut x = vec![0f32; section.len() * total];
            for (t, s) in section.iter().enumerate() {
                for (j, q) in questions.iter().enumerate() {
                    let k = t * total + j;
                    let mut v = 0.0f32;
                    v += q.scales[l][0] * s.scales[l][0] * acc[0][k];
                    v += q.scales[l][1] * s.scales[l][1] * acc[1][k];
                    x[k] = v;
                }
            }
            Ok(x)
        })
        .collect()
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    reps: usize,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let (questions, question_recs) = read_question_sigs(captured, questions_file)?;
    anyhow::ensure!(
        !questions.is_empty(),
        "no question is captured with signatures"
    );
    let q_rows: Vec<i32> = questions.iter().map(|q| q.n as i32).collect();
    let rows: Vec<ProbeRows> = question_recs
        .iter()
        .map(|r| stored_rows(&params, r))
        .collect();
    let total = rows.len();

    let t = Instant::now();
    let mut sub = Substrate::new();
    SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let sections = section_streams(&sub, None);
    let records: Vec<Vec<SigRecord>> = sections
        .iter()
        .map(|s| records_of(&sub, s, &params))
        .collect::<anyhow::Result<_>>()?;
    let tokens: usize = records.iter().map(Vec::len).sum();
    let pages = lay_out(&records);
    println!(
        "{} question(s), {total} rows; {} sections, {tokens} tokens, {} pages ({:.0} MB), read in {:.1}s",
        questions.len(),
        sections.len(),
        pages.n_pages(),
        pages.bytes.len() as f64 / 1e6,
        t.elapsed().as_secs_f64()
    );

    // The device side.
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
    let n_sec = sections.len();
    // SAFETY: both are written whole by every launch.
    let mut d_sd = unsafe { stream_alloc::<f32>(&stream, total * SIG_LAYERS) }?;
    let mut d_score = unsafe { stream_alloc::<u32>(&stream, questions.len() * n_sec) }?;

    let mut launch = || -> anyhow::Result<()> {
        let (p_page_ptr, _a) = d_page_ptr.device_ptr(&stream);
        let (p_page_head, _b) = d_page_head.device_ptr(&stream);
        let (p_entry_page, _c) = d_entry_page.device_ptr(&stream);
        let (p_entry_slots, _d) = d_entry_slots.device_ptr(&stream);
        let (p_lut, _e) = d_lut.device_ptr(&stream);
        let (p_rows, _f) = d_rows.device_ptr(&stream);
        let (p_scales, _g) = d_scales.device_ptr(&stream);
        let (p_sd, _h) = d_sd.device_ptr_mut(&stream);
        let (p_score, _i) = d_score.device_ptr_mut(&stream);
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
                p_sd as *mut f32,
                p_score as *mut u32,
                stream.cu_stream() as *mut c_void,
            )
        };
        anyhow::ensure!(rc == 0, "run_prov_lock_score returned {rc}");
        stream.synchronize()?;
        Ok(())
    };
    let t = Instant::now();
    launch()?;
    let first = t.elapsed().as_secs_f64() * 1e3;
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        launch()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let median = times.get(times.len() / 2).copied().unwrap_or(first);
    println!(
        "device: {} questions × {tokens} tokens, first launch {first:.2} ms, median of {reps} {median:.2} ms (best {:.2})",
        questions.len(),
        times.first().copied().unwrap_or(first)
    );
    let sd = stream.memcpy_dtov(&d_sd)?;
    let words = stream.memcpy_dtov(&d_score)?;

    // The reference, on the host.
    let t = Instant::now();
    let q_heads: Vec<Vec<Tensor>> = (0..SIG_LAYERS)
        .map(|l| head_values(&rows, l))
        .collect::<candle::Result<_>>()?;
    let per_section: Vec<(Vec<Vec<RowStats>>, Vec<u32>)> = records
        .par_iter()
        .map(|recs| -> anyhow::Result<_> {
            let srows: Vec<ProbeRows> = recs.iter().map(|r| stored_rows(&params, r)).collect();
            let x = readings(&srows, &rows, &q_heads)?;
            let mut stats = vec![vec![RowStats::default(); total]; SIG_LAYERS];
            for (l, xl) in x.iter().enumerate() {
                for row in xl.chunks_exact(total) {
                    for (s, &v) in stats[l].iter_mut().zip(row) {
                        s.add(v);
                    }
                }
            }
            let scores = questions
                .iter()
                .map(|q| {
                    let xs: Vec<Vec<f32>> =
                        x.iter().map(|xl| columns(xl, total, q.at, q.n)).collect();
                    let sds: Vec<Vec<f32>> = (0..SIG_LAYERS)
                        .map(|l| (q.at..q.at + q.n).map(|r| sd[r * SIG_LAYERS + l]).collect())
                        .collect();
                    section_score(
                        [&xs[0], &xs[1], &xs[2]],
                        q.n,
                        [&sds[0], &sds[1], &sds[2]],
                        THETA,
                    )
                })
                .collect();
            Ok((stats, scores))
        })
        .collect::<anyhow::Result<_>>()?;
    println!("host reference: {:.1}s", t.elapsed().as_secs_f64());

    // Spreads to f64 rounding; scores bit for bit.
    let mut stats = vec![vec![RowStats::default(); total]; SIG_LAYERS];
    for (s, _) in &per_section {
        for l in 0..SIG_LAYERS {
            for (a, b) in stats[l].iter_mut().zip(&s[l]) {
                a.merge(b);
            }
        }
    }
    let mut worst = 0f64;
    for (l, sl) in stats.iter().enumerate() {
        for (r, st) in sl.iter().enumerate() {
            let want = st.mean_sd().1 as f64;
            let got = sd[r * SIG_LAYERS + l] as f64;
            worst = worst.max((got - want).abs() / want);
        }
    }
    let mut mismatches = 0usize;
    for (qi, q) in questions.iter().enumerate() {
        for (si, (_, scores)) in per_section.iter().enumerate() {
            let got = words[qi * n_sec + si];
            if got != scores[qi] {
                mismatches += 1;
                if mismatches <= 10 {
                    println!(
                        "  MISMATCH {} section {si} ({}): device {got} host {}",
                        q.question.id, sections[si].path, scores[qi]
                    );
                }
            }
        }
    }
    println!(
        "spreads: worst relative difference {worst:.2e}; scores: {mismatches} of {} differ",
        questions.len() * n_sec
    );

    // Where each answer ranks, from the device's scores.
    let mut files: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, s) in sections.iter().enumerate() {
        files.entry(s.path.as_str()).or_default().push(i);
    }
    let paths: Vec<&str> = files.keys().copied().collect();
    let mut ranks = Vec::new();
    for (qi, q) in questions.iter().enumerate() {
        let answers: HashSet<String> = q.question.files.iter().map(|f| kb_path(f)).collect();
        let is_answer: Vec<bool> = paths.iter().map(|p| answers.contains(*p)).collect();
        if !is_answer.iter().any(|&a| a) {
            continue;
        }
        let scores: Vec<f32> = paths
            .iter()
            .map(|p| {
                files[p]
                    .iter()
                    .map(|&si| words[qi * n_sec + si])
                    .max()
                    .unwrap_or(0) as f32
            })
            .collect();
        // No lock is no rank: a miss.
        ranks.push(lock_rank(&scores, &is_answer).unwrap_or(usize::MAX));
    }
    let rec = Record::of(&ranks);
    println!(
        "device ranking over {} files, θ {THETA}: top1 {} top5 {} top10 {} of {}, MRR {:.3}  {:?}",
        paths.len(),
        rec.top1,
        rec.top5,
        rec.top10,
        ranks.len(),
        rec.mrr,
        ranks
    );
    anyhow::ensure!(
        mismatches == 0,
        "{mismatches} scores differ from the reference"
    );
    Ok(())
}
