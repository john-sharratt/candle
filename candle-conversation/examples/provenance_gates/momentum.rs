//! A turn's reprojections replayed step by step, for momentum to be
//! simulated over (`docs/results/provenance_rerank_2026-12-01.md` §6).
//!
//! A live turn projects at its opening — the question alone — and again
//! every 64 decode tokens, each probe the question and the reasoning so far,
//! as much as a probe holds. Each battery question's cached probe is cut into
//! those steps:
//! - **step 0** is the question;
//! - **step k** is the question and the reasoning to token 64·k, the
//!   reasoning trimmed to its newest tokens past the probe's limit.
//!
//! Each step is scored both ways:
//! - **phase 1**: the scan over every section of the kind, raw ÷ √(probe
//!   signatures), a file by its best section;
//! - **phase 2**: phase locks for every file in any step's top `candidates`
//!   or among the answers, against what the step adds. That is the question
//!   at step 0 and the step's new 64 reasoning tokens after.
//!
//! One row per (question, step, file); momentum, decay and fusion are the
//! analysis's.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::provenance::{encode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use candle_conversation::{REPROJECT_EVERY_N_TOKENS, REPROJECT_MAX_PROBE_TOKENS};
use rayon::prelude::*;
use serde_json::json;

use crate::battery_sample::{is_answer, read_questions, GROUP};
use crate::lab_probes::probed;
use crate::phase_lock::Locks;
use crate::remote_gallery::Daemon;
use crate::rerank::{file_locks, ranked, sections_of};
use crate::sample_gate::{ask, quoted};

/// Probes per phase-1 request.
const BATCH: usize = 16;

/// One reprojection of a question's turn.
pub struct Step {
    pub question: usize,
    pub step: usize,
    /// The probe the step scans with.
    pub probe: Vec<WideQSig>,
    /// What the step adds, which its locks are read against.
    pub added: Vec<WideQSig>,
}

/// The steps of a turn whose probe holds `question` question signatures
/// then the reasoning: step 0 the question, step k the reasoning to
/// `every·k`, trimmed so the probe holds at most `limit`.
pub fn steps_of(
    sigs: &[WideQSig],
    question: usize,
    every: usize,
    limit: usize,
) -> Vec<(Vec<WideQSig>, Vec<WideQSig>)> {
    let q = &sigs[..question.min(sigs.len())];
    let reasoning = &sigs[q.len()..];
    let mut out = vec![(q.to_vec(), q.to_vec())];
    let room = limit.saturating_sub(q.len());
    let mut end = 0;
    while end < reasoning.len() {
        let next = (end + every).min(reasoning.len());
        let start = next.saturating_sub(room);
        let mut probe = q.to_vec();
        probe.extend_from_slice(&reasoning[start..next]);
        out.push((probe, reasoning[end..next].to_vec()));
        end = next;
    }
    out
}

/// Every step's files scored by phase 1: per step, each file's best
/// section's raw ÷ √(probe signatures).
fn phase_one(
    daemon: &Daemon,
    agent: &ureq::Agent,
    steps: &[Step],
) -> anyhow::Result<Vec<HashMap<String, f32>>> {
    let mut out = Vec::with_capacity(steps.len());
    for (b, batch) in steps.chunks(BATCH).enumerate() {
        let body = json!({
            "group": GROUP,
            "probes": batch.iter().map(|s| STANDARD.encode(encode_wide_sigs(&s.probe))).collect::<Vec<_>>(),
        });
        let view = ask(daemon, agent, &body)?;
        anyhow::ensure!(
            view.probes.len() == batch.len(),
            "the daemon scored {} of {} probes",
            view.probes.len(),
            batch.len()
        );
        for (s, scores) in batch.iter().zip(&view.probes) {
            let per = (s.probe.len().max(1) as f32).sqrt();
            let mut files: HashMap<String, f32> = HashMap::new();
            for (sec, &raw) in view.sections.iter().zip(&scores.raw) {
                let f = files.entry(sec.path.clone()).or_insert(f32::MIN);
                *f = f.max(raw / per);
            }
            out.push(files);
        }
        println!(
            "  phase 1: {} of {} steps",
            b * BATCH + batch.len(),
            steps.len()
        );
    }
    Ok(out)
}

pub struct Momentum<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub candidates: usize,
    pub out: &'a Path,
    pub sub: &'a Substrate,
    pub daemon: &'a Daemon,
}

pub fn run(r: Momentum) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, r.limit)?;
    let agent = ureq::AgentBuilder::new().build();
    let mut steps: Vec<Step> = Vec::new();
    for (qi, q) in questions.iter().enumerate() {
        let p = probed(r.daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)
            .with_context(|| format!("probing {}", q.id))?;
        for (k, (probe, added)) in steps_of(
            &p.probe,
            p.question,
            REPROJECT_EVERY_N_TOKENS,
            REPROJECT_MAX_PROBE_TOKENS,
        )
        .into_iter()
        .enumerate()
        {
            steps.push(Step {
                question: qi,
                step: k,
                probe,
                added,
            });
        }
    }
    println!("{} questions, {} steps", questions.len(), steps.len());

    let t = Instant::now();
    let scores = phase_one(r.daemon, &agent, &steps)?;
    println!(
        "phase 1: {} steps in {:.1}s",
        steps.len(),
        t.elapsed().as_secs_f64()
    );

    // Each question's files: every step's top candidates, and its answers.
    let mut files_of: Vec<HashSet<String>> = vec![HashSet::new(); questions.len()];
    let ranks: Vec<HashMap<String, (f32, usize)>> = scores
        .iter()
        .map(|s| {
            ranked(s)
                .into_iter()
                .map(|(p, score, rank)| (p, (score, rank)))
                .collect()
        })
        .collect();
    for (s, rk) in steps.iter().zip(&ranks) {
        let q = &questions[s.question];
        files_of[s.question].extend(
            rk.iter()
                .filter(|(p, (_, rank))| *rank <= r.candidates || is_answer(p, &q.files))
                .map(|(p, _)| p.clone()),
        );
    }
    let all: HashSet<String> = files_of.iter().flatten().cloned().collect();
    let t = Instant::now();
    let sections = sections_of(r.sub, &all);
    println!(
        "read {} files' sections in {:.1}s",
        sections.len(),
        t.elapsed().as_secs_f64()
    );

    let jobs: Vec<(usize, String)> = steps
        .iter()
        .enumerate()
        .flat_map(|(si, s)| files_of[s.question].iter().map(move |p| (si, p.clone())))
        .collect();
    let t = Instant::now();
    let locked: Vec<Locks> = jobs
        .par_iter()
        .map(|(si, path)| {
            let none = Vec::new();
            file_locks(&steps[*si].added, sections.get(path).unwrap_or(&none))
        })
        .collect();
    println!(
        "phase 2: {} (step, file) reads in {:.1}s",
        jobs.len(),
        t.elapsed().as_secs_f64()
    );

    if let Some(dir) = r.out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(r.out).with_context(|| format!("creating {}", r.out.display()))?;
    writeln!(
        w,
        "id,category,step,path,answer,phase1,rank,peak,run,longest,long"
    )?;
    for ((si, path), l) in jobs.iter().zip(&locked) {
        let s = &steps[*si];
        let q = &questions[s.question];
        let (score, rank) = ranks[*si].get(path).copied().unwrap_or((0.0, usize::MAX));
        writeln!(
            w,
            "{},{},{},{},{},{score},{rank},{},{},{},{}",
            q.id,
            q.category,
            s.step,
            quoted(path),
            u8::from(is_answer(path, &q.files)),
            l.peak,
            l.run_at_peak,
            l.longest,
            l.long_runs,
        )?;
    }
    println!("wrote {} rows to {}", jobs.len(), r.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(w: u64) -> WideQSig {
        WideQSig {
            n_heads: 1,
            words: vec![w],
        }
    }

    /// **A turn's steps**: the question, then the reasoning by the cadence,
    /// each probe the question and the newest reasoning it has room for, each
    /// adding its own stretch of reasoning.
    #[test]
    fn a_turns_steps() {
        // 3 question signatures, 10 of reasoning; every 4; a probe holds 9.
        let sigs: Vec<WideQSig> = (0..13).map(sig).collect();
        let steps = steps_of(&sigs, 3, 4, 9);
        let words = |v: &[WideQSig]| v.iter().map(|s| s.words[0]).collect::<Vec<_>>();
        assert_eq!(steps.len(), 4);
        assert_eq!(words(&steps[0].0), vec![0, 1, 2]);
        assert_eq!(words(&steps[1].0), vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(words(&steps[1].1), vec![3, 4, 5, 6]);
        // Room for 6 of the reasoning: the newest 6 of the first 8.
        assert_eq!(words(&steps[2].0), vec![0, 1, 2, 5, 6, 7, 8, 9, 10]);
        assert_eq!(words(&steps[2].1), vec![7, 8, 9, 10]);
        assert_eq!(words(&steps[3].0), vec![0, 1, 2, 7, 8, 9, 10, 11, 12]);
        assert_eq!(words(&steps[3].1), vec![11, 12]);
    }
}
