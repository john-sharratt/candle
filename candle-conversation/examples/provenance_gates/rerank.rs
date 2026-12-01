//! The two-phase selection measured on the dependency battery's questions
//! against the whole code-reading kind (`docs/results/provenance_rerank_2026-12-01.md`).
//!
//! **Phase 1** is the scan as production runs it, on the daemon's GPU
//! gallery: each question's windows (its words, the first reprojection's
//! reasoning, a full probe's reasoning) scored against every section, each
//! raw score read per √(probe signatures), summed over the windows, and a
//! file scored by its best section. Every file of the kind is ranked, and
//! every answer file's rank is kept, so how deep the cut must reach to hold
//! the answers is read straight off the result.
//!
//! **Phase 2** reads each of a question's top `candidates` files by its
//! phase locks ([`crate::phase_lock`]) on the host: every section of the
//! file against the question's words and against its reasoning, the file
//! taking its best section. It is timed per candidate, which is the cost a
//! deeper cut pays.
//!
//! It also reads each candidate by its best agreement with the window, over
//! the file's best whole section and over its best region ([`crate::regions`]),
//! and by its stored keys: the window's `sign(Q)` against each section's K at
//! the top two layers, read from the log a batch of files at a time
//! ([`crate::key_reads`], [`crate::qk_score`]).
//!
//! One row per (question, file): the phase-1 score and rank, and each
//! window's locks, reach and key readings — every candidate, and every answer
//! file whether the cut reached it or not. The run ends with each formula's
//! end-to-end hit rates over the cut ([`crate::fusion`]).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle::Tensor;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::{decode_wide_sigs, encode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;
use serde_json::json;

use crate::battery_common::section_path;
use crate::battery_sample::{is_answer, probe_parts, read_questions, Part, Probe, GROUP};
use crate::fusion::{hit_rates, Candidate};
use crate::key_reads::{read_keys, section_streams, SectionStream};
use crate::phase_lock::{locks, Locks};
use crate::qk_score::{probe_rows, readable, score, QkScore, SectionKeys};
use crate::regions::{reach, Reach};
use crate::remote_gallery::Daemon;
use crate::sample_gate::{ask, quoted};

/// Probes per phase-1 request: every section's score comes back for each.
const BATCH: usize = 16;

/// Files whose keys are held at once: each section's keys are ~12 KB a
/// token at the two layers, laid twice.
const KEY_BATCH: usize = 32;

/// The windows phase 2 reads a candidate by.
const LOCK_WINDOWS: [Part; 2] = [Part::Question, Part::Thinking];

/// Each file's phase-1 score for each question: its best section's sum, over
/// the windows, of raw ÷ √(window signatures).
pub fn phase_one(
    daemon: &Daemon,
    agent: &ureq::Agent,
    probes: &[Probe],
    questions: usize,
) -> anyhow::Result<Vec<HashMap<String, f32>>> {
    let mut per_section: Vec<HashMap<(String, String), f32>> = vec![HashMap::new(); questions];
    for (b, batch) in probes.chunks(BATCH).enumerate() {
        let body = json!({
            "group": GROUP,
            "probes": batch.iter().map(|p| STANDARD.encode(encode_wide_sigs(&p.sigs))).collect::<Vec<_>>(),
        });
        let view = ask(daemon, agent, &body)?;
        anyhow::ensure!(
            view.probes.len() == batch.len(),
            "the daemon scored {} of {} probes",
            view.probes.len(),
            batch.len()
        );
        for (p, scores) in batch.iter().zip(&view.probes) {
            let per = (p.sigs.len().max(1) as f32).sqrt();
            let acc = &mut per_section[p.question];
            for (s, &raw) in view.sections.iter().zip(&scores.raw) {
                *acc.entry((s.section.clone(), s.path.clone())).or_default() += raw / per;
            }
        }
        println!(
            "  phase 1: {} of {} probes",
            b * BATCH + batch.len(),
            probes.len()
        );
    }
    Ok(per_section
        .into_iter()
        .map(|sections| {
            let mut files: HashMap<String, f32> = HashMap::new();
            for ((_, path), score) in sections {
                let f = files.entry(path).or_insert(f32::MIN);
                *f = f.max(score);
            }
            files
        })
        .collect())
}

/// `files` ranked best first, each with its 1-based rank.
pub fn ranked(files: &HashMap<String, f32>) -> Vec<(String, f32, usize)> {
    let mut v: Vec<(&String, f32)> = files.iter().map(|(p, &s)| (p, s)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
    v.into_iter()
        .enumerate()
        .map(|(i, (p, s))| (p.clone(), s, i + 1))
        .collect()
}

/// The sections of `paths`, each file's stored signatures section by
/// section, read from `sub`.
pub fn sections_of(
    sub: &Substrate,
    paths: &HashSet<String>,
) -> HashMap<String, Vec<Vec<WideQSig>>> {
    let mut out: HashMap<String, Vec<Vec<WideQSig>>> = HashMap::new();
    for (_, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        let path = section_path(&d.debug_name);
        if !paths.contains(path) {
            continue;
        }
        if let Some(sigs) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| decode_wide_sigs(&b))
        {
            out.entry(path.to_string()).or_default().push(sigs);
        }
    }
    out
}

/// A file's locks with `probe`: its sections' locks, the one with the
/// strongest point taken.
pub fn file_locks(probe: &[WideQSig], sections: &[Vec<WideQSig>]) -> Locks {
    sections
        .iter()
        .map(|s| locks(probe, s))
        .max_by(|a, b| a.peak.total_cmp(&b.peak))
        .unwrap_or_default()
}

/// Every job's key readings, one per lock window: each file's sections read
/// from the log a batch of files at a time, each job scored against its
/// file's sections, the file taking its best.
fn key_readings(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    paths: &HashSet<String>,
    jobs: &[(usize, usize)],
    files_of: &[Vec<(String, f32, usize, bool)>],
    rows: &[[Tensor; 2]],
) -> anyhow::Result<Vec<[QkScore; 2]>> {
    let streams = section_streams(sub, paths);
    let mut by_path: HashMap<&str, Vec<&SectionStream>> = HashMap::new();
    for s in &streams {
        by_path.entry(s.path.as_str()).or_default().push(s);
    }
    let mut jobs_of: HashMap<&str, Vec<usize>> = HashMap::new();
    for (j, &(qi, k)) in jobs.iter().enumerate() {
        jobs_of
            .entry(files_of[qi][k].0.as_str())
            .or_default()
            .push(j);
    }
    let mut files: Vec<&str> = by_path.keys().copied().collect();
    files.sort_unstable();

    let mut out = vec![[QkScore::floor(); 2]; jobs.len()];
    let (mut read_s, mut score_s, mut failed) = (0f64, 0f64, 0usize);
    let mut buf = Vec::new();
    for (b, batch) in files.chunks(KEY_BATCH).enumerate() {
        let t = Instant::now();
        let mut raw: Vec<(&str, Vec<f32>, usize)> = Vec::new();
        for &f in batch {
            for s in &by_path[f] {
                match read_keys(sp, sub, s, &mut buf) {
                    Ok((k, n)) => raw.push((f, k, n)),
                    Err(e) => {
                        failed += 1;
                        if failed <= 5 {
                            println!("  keys: {e:#}");
                        }
                    }
                }
            }
        }
        read_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let keys: Vec<(&str, SectionKeys)> = raw
            .into_par_iter()
            .map(|(f, k, n)| Ok((f, SectionKeys::new(&k, n)?)))
            .collect::<candle::Result<_>>()?;
        let mut sections: HashMap<&str, Vec<&SectionKeys>> = HashMap::new();
        for (f, k) in &keys {
            sections.entry(f).or_default().push(k);
        }
        let batch_jobs: Vec<usize> = batch
            .iter()
            .filter_map(|f| jobs_of.get(f))
            .flatten()
            .copied()
            .collect();
        let scored: Vec<(usize, [QkScore; 2])> = batch_jobs
            .par_iter()
            .map(|&j| {
                let (qi, k) = jobs[j];
                let secs = sections
                    .get(files_of[qi][k].0.as_str())
                    .map_or(&[][..], Vec::as_slice);
                let mut best = [QkScore::floor(); 2];
                for (w, b) in best.iter_mut().enumerate() {
                    for s in secs {
                        *b = b.max(score(&rows[qi][w], s)?);
                    }
                }
                Ok((j, best))
            })
            .collect::<candle::Result<_>>()?;
        for (j, s) in scored {
            out[j] = s;
        }
        score_s += t.elapsed().as_secs_f64();
        if b % 10 == 0 {
            println!(
                "  keys: {} of {} files — read {read_s:.1}s, scored {score_s:.1}s",
                (b * KEY_BATCH + batch.len()),
                files.len()
            );
        }
    }
    println!(
        "keys: {} sections of {} files read in {read_s:.1}s, scored in {score_s:.1}s, {failed} unreadable",
        streams.len(),
        files.len()
    );
    Ok(out)
}

pub struct Rerank<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub candidates: usize,
    pub out: &'a Path,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub daemon: &'a Daemon,
}

pub fn run(r: Rerank) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, r.limit)?;
    let agent = ureq::AgentBuilder::new().build();
    let probes = probe_parts(
        r.daemon,
        &questions,
        &[Part::Question, Part::Early, Part::Thinking],
    )?;

    let t = Instant::now();
    let scores = phase_one(r.daemon, &agent, &probes, questions.len())?;
    let phase1_s = t.elapsed().as_secs_f64();
    let ranks: Vec<Vec<(String, f32, usize)>> = scores.iter().map(ranked).collect();
    println!(
        "phase 1: {} probes against {} files in {phase1_s:.1}s",
        probes.len(),
        ranks.first().map_or(0, Vec::len)
    );

    // Each question's rows: its top candidates, and its answer files
    // wherever they rank.
    let rows: Vec<Vec<(String, f32, usize, bool)>> = questions
        .iter()
        .zip(&ranks)
        .map(|(q, ranked)| {
            ranked
                .iter()
                .filter(|(p, _, rank)| *rank <= r.candidates || is_answer(p, &q.files))
                .map(|(p, s, rank)| (p.clone(), *s, *rank, is_answer(p, &q.files)))
                .collect()
        })
        .collect();
    let paths: HashSet<String> = rows
        .iter()
        .flatten()
        .filter(|(_, _, rank, _)| *rank <= r.candidates)
        .map(|(p, ..)| p.clone())
        .chain(
            rows.iter()
                .flatten()
                .filter(|(.., a)| *a)
                .map(|(p, ..)| p.clone()),
        )
        .collect();
    let t = Instant::now();
    let sections = sections_of(r.sub, &paths);
    println!(
        "read {} files' sections in {:.1}s",
        sections.len(),
        t.elapsed().as_secs_f64()
    );

    // Each question's windows, from the probes phase 1 scored.
    let window = |qi: usize, part: Part| -> Vec<WideQSig> {
        probes
            .iter()
            .find(|p| p.question == qi && p.part == part)
            .map(|p| p.sigs.clone())
            .unwrap_or_default()
    };
    let t = Instant::now();
    let jobs: Vec<(usize, usize)> = rows
        .iter()
        .enumerate()
        .flat_map(|(qi, rs)| (0..rs.len()).map(move |k| (qi, k)))
        .collect();
    let locked: Vec<([Locks; 2], [Reach; 2])> = jobs
        .par_iter()
        .map(|&(qi, k)| {
            let none = Vec::new();
            let secs = sections.get(&rows[qi][k].0).unwrap_or(&none);
            (
                LOCK_WINDOWS.map(|part| file_locks(&window(qi, part), secs)),
                LOCK_WINDOWS.map(|part| reach(&window(qi, part), secs)),
            )
        })
        .collect();
    let phase2_s = t.elapsed().as_secs_f64();
    println!(
        "phase 2: {} (question, file) reads in {phase2_s:.1}s — {:.1} ms a candidate",
        jobs.len(),
        1000.0 * phase2_s / jobs.len().max(1) as f64
    );

    // The windows' sign rows, then every candidate's stored keys.
    let probe_tensors: Vec<[Tensor; 2]> = (0..questions.len())
        .map(|qi| -> anyhow::Result<[Tensor; 2]> {
            let [a, b] = LOCK_WINDOWS.map(|part| window(qi, part));
            anyhow::ensure!(
                a.iter().chain(&b).all(readable),
                "{}: a window's signatures do not hold the read groups",
                questions[qi].id
            );
            Ok([probe_rows(&a)?, probe_rows(&b)?])
        })
        .collect::<anyhow::Result<_>>()?;
    let qk = key_readings(r.sp, r.sub, &paths, &jobs, &rows, &probe_tensors)?;

    if let Some(dir) = r.out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(r.out).with_context(|| format!("creating {}", r.out.display()))?;
    writeln!(
        w,
        "id,category,path,answer,phase1,rank,q_peak,q_run,q_longest,q_long,t_peak,t_run,t_longest,t_long,q_whole,q_region,t_whole,t_region,q_qk_tok,q_qk_chunk,q_qk_mean,q_qk_nope,t_qk_tok,t_qk_chunk,t_qk_mean,t_qk_nope"
    )?;
    for ((&(qi, k), (l, rch)), qk) in jobs.iter().zip(&locked).zip(&qk) {
        let q = &questions[qi];
        let (path, s, rank, answer) = &rows[qi][k];
        writeln!(
            w,
            "{},{},{},{},{s},{rank},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            q.id,
            q.category,
            quoted(path),
            u8::from(*answer),
            l[0].peak,
            l[0].run_at_peak,
            l[0].longest,
            l[0].long_runs,
            l[1].peak,
            l[1].run_at_peak,
            l[1].longest,
            l[1].long_runs,
            rch[0].whole,
            rch[0].region,
            rch[1].whole,
            rch[1].region,
            qk[0].tok,
            qk[0].chunk,
            qk[0].mean,
            qk[0].nope,
            qk[1].tok,
            qk[1].chunk,
            qk[1].mean,
            qk[1].nope,
        )?;
    }
    println!("wrote {} rows to {}", jobs.len(), r.out.display());

    // Every formula's end-to-end hit rates over the cut.
    let mut per_question: Vec<Vec<Candidate>> = vec![Vec::new(); questions.len()];
    for ((&(qi, k), (l, _)), qk) in jobs.iter().zip(&locked).zip(&qk) {
        let (_, s, rank, answer) = &rows[qi][k];
        if *rank <= r.candidates {
            per_question[qi].push(Candidate {
                answer: *answer,
                features: vec![
                    *s,
                    l[0].peak,
                    l[0].long_runs as f32,
                    qk[0].tok,
                    qk[0].chunk,
                    qk[0].mean,
                    qk[0].nope,
                    qk[1].tok,
                    qk[1].chunk,
                    qk[1].nope,
                ],
            });
        }
    }
    println!(
        "\nend to end over {} questions, cut at {}, reciprocal rank fusion (k = 60):",
        questions.len(),
        r.candidates
    );
    println!("  {:<58} top 1   top 5   top 10", "formula");
    for (name, features) in FORMULAS {
        let h = hit_rates(&per_question, features, &[1, 5, 10]);
        println!(
            "  {name:<58} {:>4.0}%   {:>4.0}%   {:>5.0}%",
            100.0 * h[0],
            100.0 * h[1],
            100.0 * h[2]
        );
    }
    Ok(())
}

/// The formulas the run reports, by their features' places in a
/// [`Candidate`]: 0 phase 1; 1 question peak, 2 question long runs; 3–6 the
/// question's key readings (tok, chunk, mean, nope); 7–9 the reasoning's
/// (tok, chunk, nope).
const FORMULAS: &[(&str, &[usize])] = &[
    ("phase 1", &[0]),
    ("phase 1 + question peak + question long runs", &[0, 1, 2]),
    ("question keys: tok", &[3]),
    ("question keys: chunk", &[4]),
    ("question keys: mean", &[5]),
    ("question keys: nope", &[6]),
    ("reasoning keys: tok", &[7]),
    ("phase 1 + question keys tok", &[0, 3]),
    ("phase 1 + question keys chunk", &[0, 4]),
    ("phase 1 + question keys nope", &[0, 6]),
    ("phase 1 + reasoning keys tok", &[0, 7]),
    (
        "phase 1 + question keys tok + reasoning keys tok",
        &[0, 3, 7],
    ),
    (
        "phase 1 + peak + long runs + question keys tok",
        &[0, 1, 2, 3],
    ),
    (
        "phase 1 + peak + long runs + question keys chunk",
        &[0, 1, 2, 4],
    ),
    (
        "phase 1 + peak + long runs + question keys nope",
        &[0, 1, 2, 6],
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// **Files rank best first, ties by path**, each with its 1-based rank.
    #[test]
    fn files_rank_best_first() {
        let files = HashMap::from([
            ("b.rs".to_string(), 2.0),
            ("a.rs".to_string(), 2.0),
            ("c.rs".to_string(), 5.0),
        ]);
        assert_eq!(
            ranked(&files),
            vec![
                ("c.rs".to_string(), 5.0, 1),
                ("a.rs".to_string(), 2.0, 2),
                ("b.rs".to_string(), 2.0, 3),
            ]
        );
    }

    /// **A file with no sections has no locks.**
    #[test]
    fn a_file_with_no_sections_has_no_locks() {
        assert_eq!(file_locks(&[], &[]), Locks::default());
    }
}
