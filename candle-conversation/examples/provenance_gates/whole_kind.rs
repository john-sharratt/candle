//! A reading taken over every file of the knowledge base, judged as phase 1
//! and as phase 2 — shared by every whole-kind experiment.
//!
//! [`prepare`] scans each question as production does and lists every file
//! of the kind. A caller then gives each (question, file) a value per
//! reading, and [`evaluate`] judges them:
//! - **Phase 1:** answer recall at cuts of 1 to 1,000 files, for the scan,
//!   each reading, and the scan and each reading fused by reciprocal rank.
//! - **Phase 2:** each of those phase 1s' top [`POOL`] files re-ranked, by
//!   the phase 1 alone, with the question's phase locks, and with the locks
//!   and each reading.

use std::collections::{HashMap, HashSet};
use std::iter::once;
use std::time::Instant;

use candle_conversation::provenance::WideQSig;
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::battery_sample::{is_answer, probe_parts, BatteryQuestion, Part, Probe};
use crate::fusion::{hit_rates, Candidate, RRF_K};
use crate::phase_lock::Locks;
use crate::remote_gallery::Daemon;
use crate::rerank::{file_locks, phase_one, sections_of};

/// The cuts phase 1's recall is read at.
pub const CUTS: [usize; 7] = [1, 5, 10, 30, 100, 300, 1000];
/// The files phase 2 re-ranks.
pub const POOL: usize = 100;

/// Each item's 1-based rank by `score`, highest first, ties in item order.
pub fn ranks_of(score: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..score.len()).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    let mut out = vec![0; score.len()];
    for (r, i) in order.into_iter().enumerate() {
        out[i] = r + 1;
    }
    out
}

/// The share of questions whose best answer rank is within each cut.
pub fn recall(best: &[usize], cuts: &[usize]) -> Vec<f32> {
    cuts.iter()
        .map(|&c| best.iter().filter(|&&r| r <= c).count() as f32 / best.len().max(1) as f32)
        .collect()
}

/// Every file of the kind and each question's scan of it.
pub struct WholeKind {
    pub questions: Vec<BatteryQuestion>,
    pub probes: Vec<Probe>,
    /// Every file the scan scored, sorted.
    pub all: Vec<String>,
    /// `scan[qi][f]`: the scan's score of file `f`, lowest for one it did not
    /// score.
    pub scan: Vec<Vec<f32>>,
}

impl WholeKind {
    /// File `path`'s index in [`Self::all`].
    pub fn index(&self) -> HashMap<&str, usize> {
        self.all
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_str(), i))
            .collect()
    }
}

/// `questions` scanned as production scans them, over every file.
pub fn prepare(daemon: &Daemon, questions: Vec<BatteryQuestion>) -> anyhow::Result<WholeKind> {
    let agent = ureq::AgentBuilder::new().build();
    let probes = probe_parts(
        daemon,
        &questions,
        &[Part::Question, Part::Early, Part::Thinking],
    )?;
    let scores = phase_one(daemon, &agent, &probes, questions.len())?;
    let mut all: Vec<String> = scores
        .iter()
        .flat_map(|m| m.keys().cloned())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    all.sort_unstable();
    let index: HashMap<&str, usize> = all
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_str(), i))
        .collect();
    let scan = scores
        .iter()
        .map(|m| {
            let mut v = vec![f32::MIN; all.len()];
            for (p, &s) in m {
                v[index[p.as_str()]] = s;
            }
            v
        })
        .collect();
    Ok(WholeKind {
        questions,
        probes,
        all,
        scan,
    })
}

/// Judge `values[qi][f][r]` — reading `r` (named `names[r]`, higher better)
/// of file `f` for question `qi` — as phase 1 and as phase 2.
pub fn evaluate(
    wk: &WholeKind,
    sub: &Substrate,
    names: &[String],
    values: &[Vec<Vec<f32>>],
) -> anyhow::Result<()> {
    let n_files = wk.all.len();
    let answers: Vec<Vec<usize>> = wk
        .questions
        .iter()
        .map(|q| {
            (0..n_files)
                .filter(|&f| is_answer(&wk.all[f], &q.files))
                .collect()
        })
        .collect();
    let scan_ranks: Vec<Vec<usize>> = wk.scan.iter().map(|s| ranks_of(s)).collect();
    let best = |ranks: &[Vec<usize>]| -> Vec<usize> {
        ranks
            .iter()
            .zip(&answers)
            .map(|(r, ans)| ans.iter().map(|&f| r[f]).min().unwrap_or(usize::MAX))
            .collect()
    };
    let cut_head: String = CUTS.iter().map(|c| format!("{c:>7}")).collect();
    println!("\nphase 1: answer within the top K of {n_files} files");
    println!("  {:<44}{cut_head}", "");
    let show = |name: &str, ranks: &[Vec<usize>]| {
        let line: String = recall(&best(ranks), &CUTS)
            .iter()
            .map(|r| format!("{:>6.0}%", 100.0 * r))
            .collect();
        println!("  {name:<44}{line}");
    };
    show("the scan (phase 1 today)", &scan_ranks);
    let mut fused_scores: Vec<Vec<Vec<f32>>> = Vec::with_capacity(names.len());
    for (r, name) in names.iter().enumerate() {
        let own: Vec<Vec<usize>> = values
            .iter()
            .map(|v| ranks_of(&v.iter().map(|x| x[r]).collect::<Vec<_>>()))
            .collect();
        show(name, &own);
        let f: Vec<Vec<f32>> = scan_ranks
            .iter()
            .zip(&own)
            .map(|(s, t)| {
                s.iter()
                    .zip(t)
                    .map(|(&a, &b)| 1.0 / (RRF_K + a as f32) + 1.0 / (RRF_K + b as f32))
                    .collect()
            })
            .collect();
        let fr: Vec<Vec<usize>> = f.iter().map(|s| ranks_of(s)).collect();
        show(&format!("scan + {name}"), &fr);
        fused_scores.push(f);
    }

    // Phase 2: each phase 1's top POOL, re-ranked.
    let windows: Vec<Vec<WideQSig>> = (0..wk.questions.len())
        .map(|qi| {
            wk.probes
                .iter()
                .find(|p| p.question == qi && p.part == Part::Question)
                .map(|p| p.sigs.clone())
                .unwrap_or_default()
        })
        .collect();
    let phase1s: Vec<(String, &Vec<Vec<f32>>)> = once(("the scan".to_string(), &wk.scan))
        .chain(
            names
                .iter()
                .zip(&fused_scores)
                .map(|(n, f)| (format!("scan + {n}"), f)),
        )
        .collect();
    let pool_of = |score: &[f32]| -> Vec<usize> {
        let r = ranks_of(score);
        (0..score.len()).filter(|&f| r[f] <= POOL).collect()
    };
    let pools: Vec<Vec<Vec<usize>>> = phase1s
        .iter()
        .map(|(_, s)| s.iter().map(|q| pool_of(q)).collect())
        .collect();
    let wanted: HashSet<(usize, usize)> = pools
        .iter()
        .flat_map(|p| {
            p.iter()
                .enumerate()
                .flat_map(|(qi, fs)| fs.iter().map(move |&f| (qi, f)))
        })
        .collect();
    let t = Instant::now();
    let pool_paths: HashSet<String> = wanted.iter().map(|&(_, f)| wk.all[f].clone()).collect();
    let sections = sections_of(sub, &pool_paths);
    let none = Vec::new();
    let locked: HashMap<(usize, usize), Locks> = wanted
        .par_iter()
        .map(|&(qi, f)| {
            (
                (qi, f),
                file_locks(&windows[qi], sections.get(&wk.all[f]).unwrap_or(&none)),
            )
        })
        .collect();
    drop(sections);
    println!(
        "\nlocks for {} (question, file) in {:.1}s",
        locked.len(),
        t.elapsed().as_secs_f64()
    );
    let pct = |v: Vec<f32>| {
        format!(
            "{:>3.0}/{:>3.0}/{:>3.0}%",
            100.0 * v[0],
            100.0 * v[1],
            100.0 * v[2]
        )
    };
    println!("phase 2: each phase 1's top {POOL}, re-ranked (top 1/5/10, every question)");
    for (pi, (pname, p1)) in phase1s.iter().enumerate() {
        for (r, rname) in names.iter().enumerate() {
            let per: Vec<Vec<Candidate>> = (0..wk.questions.len())
                .map(|qi| {
                    pools[pi][qi]
                        .iter()
                        .map(|&f| {
                            let l = locked[&(qi, f)];
                            Candidate {
                                answer: is_answer(&wk.all[f], &wk.questions[qi].files),
                                features: vec![
                                    p1[qi][f],
                                    l.peak,
                                    l.long_runs as f32,
                                    values[qi][f][r],
                                ],
                            }
                        })
                        .collect()
                })
                .collect();
            if r == 0 {
                println!(
                    "  {pname}: alone {}, + locks {}",
                    pct(hit_rates(&per, &[0], &[1, 5, 10])),
                    pct(hit_rates(&per, &[0, 1, 2], &[1, 5, 10]))
                );
            }
            println!(
                "      + reading alone ({rname}): {}   + locks + reading: {}",
                pct(hit_rates(&per, &[3], &[1, 5, 10])),
                pct(hit_rates(&per, &[0, 1, 2, 3], &[1, 5, 10]))
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Ranks are 1-based, highest first, ties in order; recall counts the
    /// best answer within each cut.**
    #[test]
    fn ranks_and_recall() {
        assert_eq!(ranks_of(&[0.2, 0.9, 0.2]), vec![2, 1, 3]);
        assert_eq!(
            recall(&[1, 7, 40, usize::MAX], &[1, 10, 100]),
            vec![0.25, 0.5, 0.75]
        );
    }
}
