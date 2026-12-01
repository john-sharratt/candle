//! One layer's attention as phase 1 and phase 2: a question's query at that
//! layer — its raw captured Q, or the Q's signs as a signature would keep
//! them — against the keys of **every** file of the knowledge base at the
//! same layer.
//!
//! **Phase 1.** Every file is ranked by the attention, by the scan as
//! production runs it, and by the two fused by reciprocal rank. Each is read
//! by its recall: how often an answer file survives a cut of the top 1 to
//! 1,000 files.
//!
//! **Phase 2.** Each question's top [`POOL`] files under a phase 1 are
//! re-ranked:
//! - by that phase 1 alone;
//! - with the question's phase locks;
//! - with the locks and the attention.
//!
//! The scan's own pool is read the same way, the baseline.
//!
//! A file's attention is kept as four readings (hardest key or per key at
//! ×8, over the mean or the top 3 query tokens), so the whole kind is held
//! as a few floats a (question, file); its keys are streamed a batch of
//! files at a time and dropped.

use std::collections::{HashMap, HashSet};
use std::iter::once;
use std::path::Path;
use std::time::Instant;

use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::WideQSig;
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attend::read_captured;
use crate::attention::{aggregate, Agg};
use crate::battery_sample::{is_answer, probe_parts, read_questions, Part};
use crate::fusion::{hit_rates, Candidate, RRF_K};
use crate::key_reads::{read_layer_keys, section_streams, SectionStream};
use crate::layer_sweep::{attend_layers, select, LayerKeys, LayerQueries};
use crate::phase_lock::Locks;
use crate::remote_gallery::Daemon;
use crate::rerank::{file_locks, phase_one, sections_of};

/// The attention readings kept per (question, file): name, temperature
/// index into `layer_sweep::TEMPS` (`None` for the hardest key), and the
/// query-token aggregate.
const READINGS: [(&str, Option<usize>, Agg); 4] = [
    ("hardest key, mean", None, Agg::Mean),
    ("hardest key, top 3", None, Agg::Top(3)),
    ("per key ×8, mean", Some(3), Agg::Mean),
    ("per key ×8, top 3", Some(3), Agg::Top(3)),
];
/// The cuts phase 1's recall is read at.
const CUTS: [usize; 7] = [1, 5, 10, 30, 100, 300, 1000];
/// The files phase 2 re-ranks.
pub const POOL: usize = 100;
/// Files whose keys are held at once.
const KEY_BATCH: usize = 32;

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

pub struct ScanAttend<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub captured: &'a Path,
    /// The KV layer read.
    pub layer: usize,
    pub sign: bool,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub daemon: &'a Daemon,
}

pub fn run(a: ScanAttend) -> anyhow::Result<()> {
    let mut questions = Vec::new();
    let mut queries = Vec::new();
    for q in read_questions(a.batteries, a.limit)? {
        if let Some((captured, question)) = read_captured(a.captured, &q.id)? {
            anyhow::ensure!(a.layer < captured.layers, "no KV layer {}", a.layer);
            let one = select(&captured, Some(a.layer), a.sign);
            queries.push(LayerQueries::new(&one, 0, question)?);
            questions.push(q);
        }
    }
    anyhow::ensure!(!questions.is_empty(), "no captured Q");
    let model_layer = 4 * a.layer + 3;
    println!(
        "{} questions, L{model_layer} {} against every file's L{model_layer} keys",
        questions.len(),
        if a.sign { "sign(Q)" } else { "raw Q" }
    );

    // Phase 1 as production scans it: every file of the kind, ranked.
    let agent = ureq::AgentBuilder::new().build();
    let probes = probe_parts(
        a.daemon,
        &questions,
        &[Part::Question, Part::Early, Part::Thinking],
    )?;
    let scores = phase_one(a.daemon, &agent, &probes, questions.len())?;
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
    // `scan[qi][f]`: the scan's score of file `f`, lowest for a file it did
    // not score.
    let scan: Vec<Vec<f32>> = scores
        .iter()
        .map(|m| {
            let mut v = vec![f32::MIN; all.len()];
            for (p, &s) in m {
                v[index[p.as_str()]] = s;
            }
            v
        })
        .collect();

    // Every file's attention, a batch of files' keys at a time.
    let paths: HashSet<String> = all.iter().cloned().collect();
    let streams = section_streams(a.sub, &paths);
    let mut by_file: Vec<Vec<&SectionStream>> = vec![Vec::new(); all.len()];
    for s in &streams {
        by_file[index[s.path.as_str()]].push(s);
    }
    // `values[qi][f][r]`: reading `r` of file `f` for question `qi`.
    let mut values = vec![vec![[f32::MIN; READINGS.len()]; all.len()]; questions.len()];
    let (mut read_s, mut attend_s) = (0f64, 0f64);
    let mut buf = Vec::new();
    let files: Vec<usize> = (0..all.len()).filter(|&f| !by_file[f].is_empty()).collect();
    for (b, batch) in files.chunks(KEY_BATCH).enumerate() {
        let t = Instant::now();
        let mut keys: Vec<(usize, Vec<LayerKeys>)> = Vec::with_capacity(batch.len());
        for &f in batch {
            let mut secs = Vec::new();
            for s in &by_file[f] {
                let (k, n) = read_layer_keys(a.sp, a.sub, s, a.layer..a.layer + 1, &mut buf)?;
                secs.push(LayerKeys::new(&k, 1, n)?);
            }
            keys.push((f, secs));
        }
        read_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let got: Vec<Vec<(usize, [f32; READINGS.len()])>> = queries
            .par_iter()
            .map(|q| {
                keys.iter()
                    .map(|(f, secs)| {
                        let refs: Vec<&LayerKeys> = secs.iter().collect();
                        let att = attend_layers(q, &refs, 1)?;
                        let mut r = [0f32; READINGS.len()];
                        for (o, (_, temp, agg)) in r.iter_mut().zip(READINGS) {
                            *o = aggregate(&att.token_values(&[0], temp), agg);
                        }
                        Ok((*f, r))
                    })
                    .collect::<candle::Result<Vec<_>>>()
            })
            .collect::<candle::Result<_>>()?;
        for (qi, per) in got.into_iter().enumerate() {
            for (f, r) in per {
                values[qi][f] = r;
            }
        }
        attend_s += t.elapsed().as_secs_f64();
        if b % 50 == 0 {
            println!(
                "  {} of {} files — read {read_s:.1}s, attended {attend_s:.1}s",
                b * KEY_BATCH + batch.len(),
                files.len()
            );
        }
    }
    println!(
        "every file: {} sections of {} files read in {read_s:.1}s, attended in {attend_s:.1}s",
        streams.len(),
        files.len()
    );

    // Phase 1: the scan, each reading, and the two fused, by recall.
    let answers: Vec<Vec<usize>> = questions
        .iter()
        .map(|q| {
            (0..all.len())
                .filter(|&f| is_answer(&all[f], &q.files))
                .collect()
        })
        .collect();
    let scan_ranks: Vec<Vec<usize>> = scan.iter().map(|s| ranks_of(s)).collect();
    let best = |ranks: &[Vec<usize>]| -> Vec<usize> {
        ranks
            .iter()
            .zip(&answers)
            .map(|(r, ans)| ans.iter().map(|&f| r[f]).min().unwrap_or(usize::MAX))
            .collect()
    };
    let cut_head: String = CUTS.iter().map(|c| format!("{c:>7}")).collect();
    println!(
        "\nphase 1: answer within the top K of {} files",
        files.len()
    );
    println!("  {:<36}{cut_head}", "");
    let show = |name: &str, ranks: &[Vec<usize>]| {
        let line: String = recall(&best(ranks), &CUTS)
            .iter()
            .map(|r| format!("{:>6.0}%", 100.0 * r))
            .collect();
        println!("  {name:<36}{line}");
    };
    show("the scan (phase 1 today)", &scan_ranks);
    // Each reading's ranks, and the fused phase 1s.
    let mut fused_scores: Vec<Vec<Vec<f32>>> = Vec::new();
    for (r, (name, ..)) in READINGS.iter().enumerate() {
        let att_ranks: Vec<Vec<usize>> = values
            .iter()
            .map(|v| ranks_of(&v.iter().map(|x| x[r]).collect::<Vec<_>>()))
            .collect();
        show(&format!("attention: {name}"), &att_ranks);
        let f: Vec<Vec<f32>> = scan_ranks
            .iter()
            .zip(&att_ranks)
            .map(|(s, t)| {
                s.iter()
                    .zip(t)
                    .map(|(&a, &b)| 1.0 / (RRF_K + a as f32) + 1.0 / (RRF_K + b as f32))
                    .collect()
            })
            .collect();
        let fr: Vec<Vec<usize>> = f.iter().map(|s| ranks_of(s)).collect();
        show(&format!("scan + attention: {name}"), &fr);
        fused_scores.push(f);
    }

    // Phase 2: each phase 1's top POOL, re-ranked.
    let pool_of = |score: &[f32]| -> Vec<usize> {
        let r = ranks_of(score);
        (0..score.len()).filter(|&f| r[f] <= POOL).collect()
    };
    let mut locked: HashMap<(usize, usize), Locks> = HashMap::new();
    let windows: Vec<Vec<WideQSig>> = (0..questions.len())
        .map(|qi| {
            probes
                .iter()
                .find(|p| p.question == qi && p.part == Part::Question)
                .map(|p| p.sigs.clone())
                .unwrap_or_default()
        })
        .collect();
    let phase1s: Vec<(String, Vec<Vec<f32>>)> = once(("the scan".to_string(), scan.clone()))
        .chain(
            READINGS
                .iter()
                .zip(&fused_scores)
                .map(|((n, ..), f)| (format!("scan + attention: {n}"), f.clone())),
        )
        .collect();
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
    let pool_paths: HashSet<String> = wanted.iter().map(|&(_, f)| all[f].clone()).collect();
    let sections = sections_of(a.sub, &pool_paths);
    let none = Vec::new();
    let got: Vec<((usize, usize), Locks)> = wanted
        .par_iter()
        .map(|&(qi, f)| {
            (
                (qi, f),
                file_locks(&windows[qi], sections.get(&all[f]).unwrap_or(&none)),
            )
        })
        .collect();
    locked.extend(got);
    drop(sections);
    println!(
        "\nlocks for {} (question, file) in {:.1}s",
        locked.len(),
        t.elapsed().as_secs_f64()
    );

    println!("phase 2: each phase 1's top {POOL}, re-ranked (top 1/5/10, every question)");
    for (pi, (pname, p1)) in phase1s.iter().enumerate() {
        for (r, (rname, ..)) in READINGS.iter().enumerate() {
            let per: Vec<Vec<Candidate>> = (0..questions.len())
                .map(|qi| {
                    pools[pi][qi]
                        .iter()
                        .map(|&f| {
                            let l = locked[&(qi, f)];
                            Candidate {
                                answer: is_answer(&all[f], &questions[qi].files),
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
            let pct = |v: Vec<f32>| {
                format!(
                    "{:>3.0}/{:>3.0}/{:>3.0}%",
                    100.0 * v[0],
                    100.0 * v[1],
                    100.0 * v[2]
                )
            };
            if r == 0 {
                println!(
                    "  {pname}: alone {}, + locks {}",
                    pct(hit_rates(&per, &[0], &[1, 5, 10])),
                    pct(hit_rates(&per, &[0, 1, 2], &[1, 5, 10]))
                );
            }
            println!(
                "      + locks + attention ({rname}): {}",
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
