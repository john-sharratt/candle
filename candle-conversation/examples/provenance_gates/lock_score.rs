//! The phase-lock score's sweep over the whole knowledge base: every captured
//! question against every section of every file, scored under each combine,
//! threshold and patch weight ([`crate::lock_sweep`]), and where each
//! question's answer file ranks.
//!
//! Both sides are signatures with their magnitudes, rebuilt as Q
//! ([`crate::hit_grid::layer_matrices`]); a pair's reading at a signed layer is
//! the two rebuilt vectors' dot, both KV heads summed — the integer head dot
//! times the two sides' scales. Every question's tokens sit side by side, so a
//! section costs one matmul a layer for all of them.
//!
//! Two passes over the pool:
//! 1. each question token's readings over every section token, summed for the
//!    row's mean and spread at each layer;
//! 2. each section standardised by those rows, filtered for phase locks per
//!    layer, the layers combined, and its best ordered run's evidence under
//!    each threshold θ and patch weight λ.
//!
//! A file takes its best section's evidence.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::Tensor;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::lock_score::RowStats;
use candle_conversation::provenance::sig_v2::locks_ref::filter;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::{SigParams, SigRecord, SIG_LAYERS};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::battery::{kb_path, read_questions, BatteryQuestion};
use crate::captured::{read_captured, read_captured_sigs};
use crate::hit_grid::{layer_matrices, records_of};
use crate::key_reads::section_streams;
use crate::lock_sweep::{best_run, column_means, combine, evidence, standardise, Combine};
use crate::readings::lock_rank;
use crate::summary::Record;

/// How the layers make one.
const COMBINES: [(&str, Combine); 3] = [
    ("min", Combine::Min),
    ("l15+", Combine::FirstRequired),
    ("sum", Combine::Sum),
];
/// A run's threshold on the combined value.
const THETAS: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 3.0];
/// The patch's weight.
const LAMBDAS: [f32; 3] = [0.0, 0.5, 1.0];
/// Every reading: combine × θ × λ.
pub(crate) const READINGS: usize = COMBINES.len() * THETAS.len() * LAMBDAS.len();

/// Reading `r`'s name.
pub(crate) fn name(r: usize) -> String {
    let (c, rest) = (
        r / (THETAS.len() * LAMBDAS.len()),
        r % (THETAS.len() * LAMBDAS.len()),
    );
    let (t, l) = (rest / LAMBDAS.len(), rest % LAMBDAS.len());
    format!("{} θ{} λ{}", COMBINES[c].0, THETAS[t], LAMBDAS[l])
}

/// A captured question: where its tokens start among every question's, and
/// how many.
pub(crate) struct Question {
    pub(crate) question: BatteryQuestion,
    pub(crate) at: usize,
    pub(crate) n: usize,
}

/// Each signed layer's readings of a section (`[layer]` of `[t × 512]`)
/// against every question token (`[layer]` of `[512 × total]`): `[layer]` of
/// `[t][j]`.
pub(crate) fn readings(
    section: &[Tensor],
    questions_t: &[Tensor],
) -> candle::Result<Vec<Vec<f32>>> {
    section
        .iter()
        .zip(questions_t)
        .map(|(s, q)| s.matmul(q)?.flatten_all()?.to_vec1())
        .collect()
}

/// Columns `at..at + n` of `x` (`[t][j]`, `total` columns): `[t][i]`.
pub(crate) fn columns(x: &[f32], total: usize, at: usize, n: usize) -> Vec<f32> {
    x.chunks_exact(total)
        .flat_map(|row| row[at..at + n].iter().copied())
        .collect()
}

/// A section's evidence for every question under every reading:
/// `[question][reading]`.
pub(crate) fn section_evidence(
    x: &[Vec<f32>],
    total: usize,
    questions: &[Question],
    mean_sd: &[Vec<(f32, f32)>],
) -> Vec<[f32; READINGS]> {
    questions
        .iter()
        .map(|q| {
            let z: Vec<Vec<f32>> = (0..SIG_LAYERS)
                .map(|l| {
                    standardise(
                        &columns(&x[l], total, q.at, q.n),
                        q.n,
                        &mean_sd[l][q.at..q.at + q.n],
                    )
                })
                .collect();
            let col = column_means([&z[0], &z[1], &z[2]], q.n);
            let f: Vec<Vec<f32>> = z.iter().map(|zl| filter(zl, q.n)).collect();
            let mut out = [0f32; READINGS];
            let mut r = 0;
            for (_, how) in COMBINES {
                let w = combine([&f[0], &f[1], &f[2]], how);
                for theta in THETAS {
                    let run = best_run(&w, &col, q.n, theta);
                    for lambda in LAMBDAS {
                        out[r] = evidence(&run, lambda);
                        r += 1;
                    }
                }
            }
            out
        })
        .collect()
}

/// A knowledge-base path's depth below its repository, as the ingest's
/// `max_depth` counts it: a repository's root file is 1.
pub(crate) fn depth(path: &str) -> usize {
    path.split('/').count().saturating_sub(1)
}

/// Every section of the knowledge base, scored for every captured question;
/// those of files no deeper than `max_depth` alone when it is given.
pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    out_csv: &Path,
    max_depth: Option<usize>,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let (questions, question_recs) = read_question_sigs(captured, questions_file)?;
    anyhow::ensure!(
        !questions.is_empty(),
        "no question is captured with signatures"
    );
    let total = question_recs.len();
    let questions_t: Vec<Tensor> = layer_matrices(&question_recs, &params)?
        .iter()
        .map(|m| m.t()?.contiguous())
        .collect::<candle::Result<_>>()?;
    println!(
        "{} question(s), {total} question tokens; signed layers L15, L43, L47",
        questions.len()
    );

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
        "opened {} read-only and decoded {} sections' signatures, {tokens} tokens, in {:.1}s",
        workspace.display(),
        sections.len(),
        t.elapsed().as_secs_f64()
    );

    // Pass 1: each question row's readings over the pool.
    let t = Instant::now();
    let stats = pool_stats(&records, &params, &questions_t, total)?;
    let mean_sd: Vec<Vec<(f32, f32)>> = stats
        .iter()
        .map(|l| l.iter().map(RowStats::mean_sd).collect())
        .collect();
    println!(
        "pass 1: {tokens} section tokens × {total} question tokens × {SIG_LAYERS} layers in {:.1}s",
        t.elapsed().as_secs_f64()
    );

    // Pass 2: every section's evidence for every question.
    let t = Instant::now();
    let per_section: Vec<Vec<[f32; READINGS]>> = records
        .par_iter()
        .map(|recs| -> anyhow::Result<_> {
            if recs.is_empty() {
                return Ok(vec![[0f32; READINGS]; questions.len()]);
            }
            let x = readings(&layer_matrices(recs, &params)?, &questions_t)?;
            Ok(section_evidence(&x, total, &questions, &mean_sd))
        })
        .collect::<anyhow::Result<_>>()?;
    println!(
        "pass 2: standardised, filtered, combined and run in {:.1}s",
        t.elapsed().as_secs_f64()
    );

    // Each file's sections, by index.
    let mut files: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, s) in sections.iter().enumerate() {
        files.entry(s.path.as_str()).or_default().push(i);
    }
    let paths: Vec<&str> = files.keys().copied().collect();

    let mut ranks: Vec<Vec<usize>> = vec![Vec::new(); READINGS];
    let mut ids: Vec<&str> = Vec::new();
    let mut csv = String::from("question,reading,answer_rank,top_file,top_evidence\n");
    for (qi, q) in questions.iter().enumerate() {
        let answers: HashSet<String> = q.question.files.iter().map(|f| kb_path(f)).collect();
        let is_answer: Vec<bool> = paths.iter().map(|p| answers.contains(*p)).collect();
        if !is_answer.iter().any(|&a| a) {
            println!(
                "{}: none of its answer files is in the knowledge base",
                q.question.id
            );
            continue;
        }
        ids.push(&q.question.id);
        for (r, ranks) in ranks.iter_mut().enumerate() {
            let scores: Vec<f32> = paths
                .iter()
                .map(|p| {
                    files[p]
                        .iter()
                        .map(|&si| per_section[si][qi][r])
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect();
            // No lock is no rank: a miss in every summary.
            let rank = lock_rank(&scores, &is_answer);
            ranks.push(rank.unwrap_or(usize::MAX));
            let top = (0..scores.len())
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .expect("a file in the pool");
            csv.push_str(&format!(
                "{},{},{},{},{}\n",
                q.question.id,
                name(r),
                rank.map_or("none".to_string(), |r| r.to_string()),
                paths[top],
                scores[top]
            ));
        }
    }

    let mut table: Vec<(Record, usize)> = ranks
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_empty())
        .map(|(i, r)| (Record::of(r), i))
        .collect();
    table.sort_by(|a, b| b.0.mrr.total_cmp(&a.0.mrr));
    println!(
        "\nthe phase-lock score over {} question(s) and {} files, every reading by mean reciprocal rank:",
        ids.len(),
        paths.len()
    );
    println!(
        "  top1 top5 top10   MRR   reading           ranks {}..",
        ids.first().unwrap_or(&"")
    );
    for (rec, r) in &table {
        println!(
            "  {:>4} {:>4} {:>5}  {:.3}  {:<16}  {:?}",
            rec.top1,
            rec.top5,
            rec.top10,
            rec.mrr,
            name(*r),
            ranks[*r]
        );
    }
    fs::write(out_csv, csv).with_context(|| format!("writing {}", out_csv.display()))?;
    println!("\nevery reading's rank: {}", out_csv.display());
    Ok(())
}

/// Each question row's readings summed over every section token: `[layer]`
/// of `[total]`.
pub(crate) fn pool_stats(
    records: &[Vec<SigRecord>],
    params: &SigParams,
    questions_t: &[Tensor],
    total: usize,
) -> anyhow::Result<Vec<Vec<RowStats>>> {
    let empty = || vec![vec![RowStats::default(); total]; SIG_LAYERS];
    records
        .par_iter()
        .filter(|recs| !recs.is_empty())
        .map(|recs| -> anyhow::Result<Vec<Vec<RowStats>>> {
            let x = readings(&layer_matrices(recs, params)?, questions_t)?;
            let mut out = empty();
            for (l, xl) in x.iter().enumerate() {
                for row in xl.chunks_exact(total) {
                    for (s, &v) in out[l].iter_mut().zip(row) {
                        s.add(v);
                    }
                }
            }
            Ok(out)
        })
        .try_reduce(empty, |mut a, b| {
            for (al, bl) in a.iter_mut().zip(&b) {
                for (s, o) in al.iter_mut().zip(bl) {
                    s.merge(o);
                }
            }
            Ok(a)
        })
}

/// The captured questions of `questions_file` with signatures, and every
/// question's records side by side.
pub(crate) fn read_question_sigs(
    captured: &Path,
    questions_file: &Path,
) -> anyhow::Result<(Vec<Question>, Vec<SigRecord>)> {
    let mut questions = Vec::new();
    let mut recs: Vec<SigRecord> = Vec::new();
    for question in read_questions(&[questions_file], usize::MAX)? {
        let Some((_, n)) = read_captured(captured, &question.id)? else {
            continue;
        };
        let sigs = read_captured_sigs(captured, &question.id)?
            .with_context(|| format!("{}: the capture holds no signatures", question.id))?;
        anyhow::ensure!(
            sigs.len() >= n,
            "{}: {} signatures for {n} question tokens",
            question.id,
            sigs.len()
        );
        let at = recs.len();
        recs.extend_from_slice(&sigs[..n]);
        questions.push(Question { question, at, n });
    }
    Ok((questions, recs))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A question's columns come out of the shared readings in order**: two
    /// section tokens, five question tokens, columns 1..4.
    #[test]
    fn a_questions_columns_come_out_in_order() {
        let x: Vec<f32> = (0..10).map(|v| v as f32).collect();
        assert_eq!(columns(&x, 5, 1, 3), vec![1.0, 2.0, 3.0, 6.0, 7.0, 8.0]);
    }

    /// **A path's depth is counted below its repository.**
    #[test]
    fn a_paths_depth_is_counted_below_its_repository() {
        assert_eq!(depth("candle/Cargo.toml"), 1);
        assert_eq!(depth("candle/docs/a.md"), 2);
        assert_eq!(depth("battle-cities/crates/sim/src/lib.rs"), 4);
    }

    /// **Every reading is named once, in combine-θ-λ order.**
    #[test]
    fn every_lock_reading_is_named_once() {
        let names: HashSet<String> = (0..READINGS).map(name).collect();
        assert_eq!(names.len(), READINGS);
        assert_eq!(name(0), "min θ0.5 λ0");
        assert_eq!(name(READINGS - 1), "sum θ3 λ1");
    }
}
