//! Two phases over the knowledge base: the phase lock shortlists, reverse
//! attention filters (`docs/provenance_selection_v2.md` §5, §6).
//!
//! 1. **The lock** (`crate::lock_score`) at one of its readings — every
//!    question's signatures against every section, each file its best
//!    section's evidence — keeps each question's best `shortlist` files.
//! 2. **Reverse attention** (`crate::reverse`) over those files alone: their
//!    sections' stored signatures, rebuilt as Q, attend to the question's raw
//!    K, under every reverse reading, a reading standardised across the
//!    shortlist where it standardises.
//!
//! For each reverse reading: where the answer ranks within the shortlist, and
//! at each cut τ on the reverse score standardised across the shortlist, how
//! many files the cut keeps and whether the answer is among them — how much
//! noise the second phase takes out, and at what cost in answers.
//!
//! 3. **Forward attention** (`crate::forward_cut`) over what the cut at
//!    [`CUT_TAU`] keeps, filled into the projection's budgets — under every
//!    forward reading, or the one named.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::lock_score::RowStats;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::SigRecord;
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attention::{aggregate, standardise_tokens, LH};
use crate::battery::kb_path;
use crate::forward_cut::{self, raw_queries, Kept};
use crate::hit_grid::{layer_matrices, records_of};
use crate::key_reads::section_streams;
use crate::lock_score::{
    depth, name, pool_stats, read_question_sigs, readings, section_evidence, READINGS,
};
use crate::queries::signature_rows;
use crate::readings::{answer_rank, lock_rank, Reading as ForwardReading, LAYER_SETS};
use crate::reverse::{density, read_keys, section_density, Reading, SectionDensity, KEY_AGGS};
use crate::summary::Record;

/// The cuts on the reverse score, in standard deviations across a question's
/// shortlist.
const TAUS: [f32; 7] = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];

/// Reverse readings shown; the best by mean reciprocal rank.
const TOP_SHOWN: usize = 10;

/// Reverse readings whose cuts are tabled.
const CUTS_SHOWN: usize = 3;

/// The reverse reading and cut whose survivors phase 3 reads (§7.7: 7.0 files
/// a question, every shortlisted answer kept).
const CUT_READING: &str = "lse x4 mean all";
const CUT_TAU: f32 = 1.0;

/// `scores` standardised: each less their mean, over their spread.
fn standardised(scores: &[f32]) -> Vec<f32> {
    let mut st = RowStats::default();
    for &s in scores {
        st.add(s);
    }
    let (m, sd) = st.mean_sd();
    scores.iter().map(|&s| (s - m) / sd).collect()
}

/// The `k` best of `scores`, best first, a tie by index.
fn best(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// One question's reverse score of each shortlisted file under `r`: each
/// layer-head its best section's keys made one, standardised across the
/// shortlist where `r` says, averaged over `r`'s layer set.
fn reverse_scores(
    r: &Reading,
    shortlist: &[&str],
    files: &BTreeMap<&str, Vec<usize>>,
    densities: &BTreeMap<usize, SectionDensity>,
    keys: (usize, usize),
    n_keys: usize,
) -> Vec<f32> {
    let (at, n) = keys;
    let mut per_lh: Vec<Vec<f32>> = (0..LH)
        .map(|lh| {
            shortlist
                .iter()
                .map(|p| {
                    files[p]
                        .iter()
                        .map(|si| {
                            let d = &densities[si];
                            let v: Vec<f32> = (at..at + n)
                                .map(|j| density(d, r.temp, lh, j, n_keys))
                                .collect();
                            aggregate(&v, KEY_AGGS[r.agg].1)
                        })
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect()
        })
        .collect();
    if r.z {
        let mut by_file: Vec<Vec<f32>> = (0..shortlist.len())
            .map(|f| per_lh.iter().map(|v| v[f]).collect())
            .collect();
        standardise_tokens(&mut by_file);
        for (lh, v) in per_lh.iter_mut().enumerate() {
            for (f, x) in v.iter_mut().enumerate() {
                *x = by_file[f][lh];
            }
        }
    }
    let lhs = LAYER_SETS[r.layers].1;
    (0..shortlist.len())
        .map(|f| lhs.iter().map(|&lh| per_lh[lh][f]).sum::<f32>() / lhs.len() as f32)
        .collect()
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    lock_reading: &str,
    shortlist_len: usize,
    max_depth: Option<usize>,
    forward_reading: Option<&str>,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let forward = forward_reading
        .map(|w| {
            ForwardReading::all()
                .into_iter()
                .find(|r| r.name() == w)
                .with_context(|| format!("no forward reading `{w}`"))
        })
        .transpose()?;
    let r1 = (0..READINGS)
        .find(|&r| name(r) == lock_reading)
        .with_context(|| format!("no lock reading `{lock_reading}`"))?;
    let (lock_qs, question_recs) = read_question_sigs(captured, questions_file)?;
    let (key_qs, keys) = read_keys(captured, questions_file, &params)?;
    anyhow::ensure!(
        lock_qs
            .iter()
            .map(|q| &q.question.id)
            .eq(key_qs.iter().map(|q| &q.question.id)),
        "the captures with signatures and with K are not the same questions"
    );
    let total = question_recs.len();
    let n_keys: usize = key_qs.iter().map(|q| q.n).sum();
    let questions_t: Vec<candle::Tensor> = layer_matrices(&question_recs, &params)?
        .iter()
        .map(|m| m.t()?.contiguous())
        .collect::<candle::Result<_>>()?;

    let t = Instant::now();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let sections: Vec<_> = section_streams(&sub, None)
        .into_iter()
        .filter(|s| max_depth.is_none_or(|d| depth(&s.path) <= d))
        .collect();
    let records: Vec<Vec<SigRecord>> = sections
        .iter()
        .map(|s| records_of(&sub, s, &params))
        .collect::<anyhow::Result<_>>()?;
    println!(
        "{} questions; {} sections, {} tokens, read in {:.1}s",
        lock_qs.len(),
        sections.len(),
        records.iter().map(Vec::len).sum::<usize>(),
        t.elapsed().as_secs_f64()
    );

    // Phase 1: the lock's evidence, every file its best section's.
    let t = Instant::now();
    let stats = pool_stats(&records, &params, &questions_t, total)?;
    let mean_sd: Vec<Vec<(f32, f32)>> = stats
        .iter()
        .map(|l| l.iter().map(RowStats::mean_sd).collect())
        .collect();
    let evidence: Vec<Vec<f32>> = records
        .par_iter()
        .map(|recs| -> anyhow::Result<Vec<f32>> {
            if recs.is_empty() {
                return Ok(vec![0.0; lock_qs.len()]);
            }
            let x = readings(&layer_matrices(recs, &params)?, &questions_t)?;
            Ok(section_evidence(&x, total, &lock_qs, &mean_sd)
                .iter()
                .map(|e| e[r1])
                .collect())
        })
        .collect::<anyhow::Result<_>>()?;
    let mut files: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, s) in sections.iter().enumerate() {
        files.entry(s.path.as_str()).or_default().push(i);
    }
    let paths: Vec<&str> = files.keys().copied().collect();
    println!(
        "phase 1, the lock at {lock_reading}: {} files in {:.1}s",
        paths.len(),
        t.elapsed().as_secs_f64()
    );

    // Each question's shortlist, and where its answer stands in phase 1.
    let mut shortlists: Vec<Vec<&str>> = Vec::with_capacity(lock_qs.len());
    let mut phase1: Vec<usize> = Vec::new();
    let mut in_list = 0usize;
    for (qi, q) in lock_qs.iter().enumerate() {
        let answers: HashSet<String> = q.question.files.iter().map(|f| kb_path(f)).collect();
        let scores: Vec<f32> = paths
            .iter()
            .map(|p| {
                files[p]
                    .iter()
                    .map(|&si| evidence[si][qi])
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .collect();
        let is_answer: Vec<bool> = paths.iter().map(|p| answers.contains(*p)).collect();
        let rank = lock_rank(&scores, &is_answer);
        phase1.push(rank.unwrap_or(usize::MAX));
        let list: Vec<&str> = best(&scores, shortlist_len)
            .into_iter()
            .map(|i| paths[i])
            .collect();
        if list.iter().any(|p| answers.contains(*p)) {
            in_list += 1;
        }
        shortlists.push(list);
    }
    let p1 = Record::of(&phase1);
    println!(
        "phase 1: top1 {} top5 {} top10 {} MRR {:.3}; the answer in the top {shortlist_len} on {in_list} of {}  {:?}",
        p1.top1,
        p1.top5,
        p1.top10,
        p1.mrr,
        lock_qs.len(),
        phase1
            .iter()
            .map(|&r| if r == usize::MAX { 0 } else { r })
            .collect::<Vec<_>>()
    );

    // Phase 2: reverse attention over every shortlisted file's sections.
    let t = Instant::now();
    let wanted: BTreeSet<usize> = shortlists
        .iter()
        .flatten()
        .flat_map(|p| files[p].iter().copied())
        .collect();
    let densities: BTreeMap<usize, SectionDensity> = wanted
        .par_iter()
        .map(|&si| -> candle::Result<(usize, SectionDensity)> {
            let rows = signature_rows(&records[si], &params);
            Ok((si, section_density(&rows, records[si].len(), &keys)?))
        })
        .collect::<candle::Result<_>>()?;
    println!(
        "phase 2: {} sections attended to {n_keys} question keys in {:.1}s",
        wanted.len(),
        t.elapsed().as_secs_f64()
    );

    // Every reverse reading: the answer's rank within the shortlist, and each
    // cut's survivors.
    struct Outcome {
        reading: Reading,
        ranks: Vec<usize>,
        /// `[tau]`: (files kept, summed over questions; answers kept).
        cuts: Vec<(usize, usize)>,
    }
    let outcomes: Vec<Outcome> = Reading::all()
        .into_iter()
        .map(|r| {
            let mut ranks = Vec::with_capacity(lock_qs.len());
            let mut cuts = vec![(0usize, 0usize); TAUS.len()];
            for (qi, q) in lock_qs.iter().enumerate() {
                let answers: HashSet<String> =
                    q.question.files.iter().map(|f| kb_path(f)).collect();
                let list = &shortlists[qi];
                let scores = reverse_scores(
                    &r,
                    list,
                    &files,
                    &densities,
                    (key_qs[qi].at, key_qs[qi].n),
                    n_keys,
                );
                let is_answer: Vec<bool> = list.iter().map(|p| answers.contains(*p)).collect();
                ranks.push(answer_rank(&scores, &is_answer).unwrap_or(usize::MAX));
                let z = standardised(&scores);
                for (ti, &tau) in TAUS.iter().enumerate() {
                    let kept: Vec<usize> = (0..z.len()).filter(|&f| z[f] >= tau).collect();
                    cuts[ti].0 += kept.len();
                    if kept.iter().any(|&f| is_answer[f]) {
                        cuts[ti].1 += 1;
                    }
                }
            }
            Outcome {
                reading: r,
                ranks,
                cuts,
            }
        })
        .collect();

    let mut order: Vec<(Record, &Outcome)> =
        outcomes.iter().map(|o| (Record::of(&o.ranks), o)).collect();
    order.sort_by(|a, b| b.0.mrr.total_cmp(&a.0.mrr));
    println!(
        "\nphase 2, reverse attention within each question's {shortlist_len}, the best readings by MRR:"
    );
    println!("  top1 top5 top10   MRR   reading   (ranks e01.., 0 = not shortlisted)");
    for (rec, o) in order.iter().take(TOP_SHOWN) {
        println!(
            "  {:>4} {:>4} {:>5}  {:.3}  {}   {:?}",
            rec.top1,
            rec.top5,
            rec.top10,
            rec.mrr,
            o.reading.name(),
            o.ranks
                .iter()
                .map(|&r| if r == usize::MAX { 0 } else { r })
                .collect::<Vec<_>>()
        );
    }
    let n_q = lock_qs.len().max(1);
    for (_, o) in order.iter().take(CUTS_SHOWN) {
        println!(
            "\ncuts on {} (standard deviations across the shortlist):",
            o.reading.name()
        );
        println!("     τ   files kept a question   answers kept");
        for (ti, &tau) in TAUS.iter().enumerate() {
            let (kept, answers) = o.cuts[ti];
            println!(
                "  {tau:>4.1}   {:>8.1}                 {answers:>2} of {}",
                kept as f64 / n_q as f64,
                lock_qs.len()
            );
        }
    }

    // Phase 3 over what phase 2's cut keeps.
    let cut = Reading::all()
        .into_iter()
        .find(|r| r.name() == CUT_READING)
        .with_context(|| format!("no reverse reading `{CUT_READING}`"))?;
    let mut kept: Vec<Kept<'_>> = Vec::with_capacity(lock_qs.len());
    for (qi, q) in lock_qs.iter().enumerate() {
        let list = &shortlists[qi];
        let scores = reverse_scores(
            &cut,
            list,
            &files,
            &densities,
            (key_qs[qi].at, key_qs[qi].n),
            n_keys,
        );
        let z = standardised(&scores);
        let (rows, n) = raw_queries(captured, &q.question.id, &params)?;
        kept.push(Kept {
            id: q.question.id.clone(),
            rows,
            n,
            answers: q.question.files.iter().map(|f| kb_path(f)).collect(),
            files: (0..list.len())
                .filter(|&f| z[f] >= CUT_TAU)
                .map(|f| list[f])
                .collect(),
        });
    }
    println!("\nphase 2's cut for phase 3: {CUT_READING} at τ {CUT_TAU}");
    forward_cut::run(&mut sp, &sub, &params, &sections, &files, &kept, forward)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Scores standardise to mean 0, spread 1**: 1, 3 become −1, 1.
    #[test]
    fn scores_standardise_to_unit_spread() {
        assert_eq!(standardised(&[1.0, 3.0]), vec![-1.0, 1.0]);
    }

    /// **The best come first, a tie by index.**
    #[test]
    fn the_best_come_first_a_tie_by_index() {
        assert_eq!(best(&[0.5, 2.0, 2.0, 1.0], 3), vec![1, 2, 3]);
        assert_eq!(best(&[1.0], 5), vec![0]);
    }
}
