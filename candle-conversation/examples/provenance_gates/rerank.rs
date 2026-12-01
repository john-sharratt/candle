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
//! One row per (question, file): the phase-1 score and rank, and each
//! window's locks — every candidate, and every answer file whether the cut
//! reached it or not.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::provenance::{decode_wide_sigs, encode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;
use serde_json::json;

use crate::battery_common::section_path;
use crate::battery_sample::{is_answer, probe_parts, read_questions, Part, Probe, GROUP};
use crate::phase_lock::{locks, Locks};
use crate::remote_gallery::Daemon;
use crate::sample_gate::{ask, quoted};

/// Probes per phase-1 request: every section's score comes back for each.
const BATCH: usize = 16;

/// The windows phase 2 reads a candidate by.
const LOCK_WINDOWS: [Part; 2] = [Part::Question, Part::Thinking];

/// Each file's phase-1 score for each question: its best section's sum, over
/// the windows, of raw ÷ √(window signatures).
fn phase_one(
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

pub struct Rerank<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub candidates: usize,
    pub out: &'a Path,
    pub sub: &'a Substrate,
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
    let locked: Vec<[Locks; 2]> = jobs
        .par_iter()
        .map(|&(qi, k)| {
            let none = Vec::new();
            let secs = sections.get(&rows[qi][k].0).unwrap_or(&none);
            LOCK_WINDOWS.map(|part| file_locks(&window(qi, part), secs))
        })
        .collect();
    let phase2_s = t.elapsed().as_secs_f64();
    println!(
        "phase 2: {} (question, file) reads in {phase2_s:.1}s — {:.1} ms a candidate",
        jobs.len(),
        1000.0 * phase2_s / jobs.len().max(1) as f64
    );

    if let Some(dir) = r.out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(r.out).with_context(|| format!("creating {}", r.out.display()))?;
    writeln!(
        w,
        "id,category,path,answer,phase1,rank,q_peak,q_run,q_longest,q_long,t_peak,t_run,t_longest,t_long"
    )?;
    for (&(qi, k), l) in jobs.iter().zip(&locked) {
        let q = &questions[qi];
        let (path, s, rank, answer) = &rows[qi][k];
        writeln!(
            w,
            "{},{},{},{},{s},{rank},{},{},{},{},{},{},{},{}",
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
        )?;
    }
    println!("wrote {} rows to {}", jobs.len(), r.out.display());
    Ok(())
}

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
