//! The fused phase-lock kernel (`prov_lock_score.cu`) over the knowledge base,
//! or its files no deeper than a limit: every captured question against every
//! section, on the device ([`crate::lock_gpu`]), timed, every score checked
//! exactly against the CPU reference (`sig_v2::lock_score`), and where each
//! answer file ranks.
//!
//! The reference's readings are the kernel's arithmetic on the host: each
//! head's integer dot product (a float matmul of the stored values, exact:
//! every product and partial sum is a small integer), then
//! `x = 0 + (qs₀ · gs₀) · acc₀ + (qs₁ · gs₁) · acc₁`. The spreads are the
//! kernel's, checked against the host's to f32 rounding; the scores are
//! then the reference's given them, to the last level.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::{Device, Tensor};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::lock_score::{section_score, RowStats, THETA};
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::{stored_rows, ProbeRows, SigRecord, SIG_LAYERS};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attention::{HEAD_DIM, N_KV_HEAD};
use crate::battery::kb_path;
use crate::hit_grid::records_of;
use crate::key_reads::section_streams;
use crate::lock_gpu::{device_lock_scores, DeviceLocks};
use crate::lock_score::{columns, depth, read_question_sigs};
use crate::readings::lock_rank;
use crate::summary::Record;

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
    max_depth: Option<usize>,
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
    let sections: Vec<_> = section_streams(&sub, None)
        .into_iter()
        .filter(|s| max_depth.is_none_or(|d| depth(&s.path) <= d))
        .collect();
    let records: Vec<Vec<SigRecord>> = sections
        .iter()
        .map(|s| records_of(&sub, s, &params))
        .collect::<anyhow::Result<_>>()?;
    let tokens: usize = records.iter().map(Vec::len).sum();
    println!(
        "{} question(s), {total} rows; {} sections, {tokens} tokens, read in {:.1}s",
        questions.len(),
        sections.len(),
        t.elapsed().as_secs_f64()
    );

    let n_sec = sections.len();
    let DeviceLocks {
        sd,
        weights,
        scores: words,
        first_ms,
        median_ms,
    } = device_lock_scores(&records, &rows, &q_rows, reps)?;
    println!(
        "device: {} questions × {tokens} tokens, first launch {first_ms:.2} ms, median of {reps} {median_ms:.2} ms",
        questions.len()
    );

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
                        &weights[q.at..q.at + q.n],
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
