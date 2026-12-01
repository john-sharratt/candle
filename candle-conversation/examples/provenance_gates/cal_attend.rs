//! Whether a question's queries attend to the file it is about: sampled
//! calibration questions, each among its own file and a shared background of
//! random files, read by real attention over their keys and by the scan's
//! signature readings over their signatures.
//!
//! The battery has 56 questions, and every reading tried on them is tried on
//! the same 56. A calibration question was written about one file, and the
//! substrate holds thousands, so this measures the readings on far more
//! questions — and apart from phase 1, since the pool is the file and random
//! others, not the scan's candidates. Only the question's own words are its
//! queries (`Question::body_sigs`), not the chat framing every calibration
//! shares. The question's own turn is never in the pool: only content is.
//!
//! Reported per reading: how often the question's own file ranks first, in
//! the top 5 and the top 10 of the pool, and its median rank.

use std::collections::{HashMap, HashSet};
use std::iter::once;

use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::{decode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;
use serde_json::json;

use crate::attention::{
    aggregate, attend, token_values, Agg, FileAttn, Keys, Kind, Queries, Reading, LH,
};
use crate::battery_common::{section_path, seeded};
use crate::battery_sample::{Part, Probe, GROUP};
use crate::corpus::questions;
use crate::fusion::{fused, Candidate};
use crate::key_reads::{read_keys, SectionStream};
use crate::phase_lock::locks;
use crate::qk_score::{readable, signs, HEAD_DIM};
use crate::qk_self::rank_of;
use crate::regions::reach;
use crate::remote_gallery::Daemon;
use crate::rerank::{phase_one, ranked};
use crate::sample_gate::ask;

/// Least words a sampled question holds.
const MIN_WORDS: usize = 6;

/// The readings compared: name, and how a file's per-question value is taken.
const ATTENTION: [(&str, Kind, Agg, usize); 5] = [
    ("attention mass, mean, t×1", Kind::Mass, Agg::Mean, 0),
    ("attention mass, top 3, t×4", Kind::Mass, Agg::Top(3), 2),
    ("attention per key, mean, t×1", Kind::PerKey, Agg::Mean, 0),
    (
        "attention per key, top 3, t×8",
        Kind::PerKey,
        Agg::Top(3),
        3,
    ),
    (
        "attention per key, top 1, t×16",
        Kind::PerKey,
        Agg::Top(1),
        4,
    ),
];

/// Readings fused by reciprocal rank, by their places in the per-question
/// values: 0–4 [`ATTENTION`], 5 signature best agreement, 6 phase-lock peak,
/// 7 the file's length.
const FUSED: [(&str, &[usize]); 3] = [
    ("fused: best agreement + attention", &[5, 3]),
    ("fused: best agreement + lock peak", &[5, 6]),
    ("fused: agreement + locks + attention", &[5, 6, 3]),
];

/// A file of the pool: its sections' signatures and keys.
struct File {
    sigs: Vec<Vec<WideQSig>>,
    keys: Vec<Keys>,
}

/// What a question's own file is pooled with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoolKind {
    /// A shared background of random files: easy negatives.
    Random,
    /// The files the scan ranks highest for the question: hard negatives.
    Scanned,
}

/// Every reading of `words` over `pool` (own file first): one value a file
/// per reading, in [`FUSED`]'s order.
fn readings(words: &[WideQSig], pool: &[&File]) -> candle::Result<Vec<Vec<f32>>> {
    let both: &'static [usize] = &[0, 1, 2, 3];
    let rows: Vec<f32> = words.iter().flat_map(signs).collect();
    debug_assert_eq!(rows.len(), words.len() * LH * HEAD_DIM);
    let q = Queries::new(&rows, words.len())?;
    let attn: Vec<FileAttn> = pool
        .par_iter()
        .map(|f| attend(&q, &f.keys.iter().collect::<Vec<_>>()))
        .collect::<candle::Result<_>>()?;
    let refs: Vec<&FileAttn> = attn.iter().collect();
    let mut values = Vec::new();
    for (_, kind, agg, temp) in ATTENTION {
        let r = Reading {
            dims: 0,
            temp,
            lhs: both,
        };
        values.push(
            token_values(&refs, kind, r)
                .iter()
                .map(|t| aggregate(t, agg))
                .collect(),
        );
    }
    // The scan's signature readings over the same pool.
    values.push(
        pool.par_iter()
            .map(|f| reach(words, &f.sigs).whole)
            .collect(),
    );
    values.push(
        pool.par_iter()
            .map(|f| {
                f.sigs
                    .iter()
                    .map(|s| locks(words, s).peak)
                    .fold(f32::MIN, f32::max)
            })
            .collect(),
    );
    // The file's length alone: what a length-biased reading leans on.
    values.push(
        pool.iter()
            .map(|f| f.keys.iter().map(|k| k.tokens).sum::<usize>() as f32)
            .collect(),
    );
    Ok(values)
}

/// Own-file hits at 1, 5 and 10 and the median rank, from each question's
/// rank.
fn summary(ranks: &mut [usize]) -> (f32, f32, f32, usize) {
    ranks.sort_unstable();
    let n = ranks.len().max(1) as f32;
    let within = |k: usize| ranks.iter().filter(|&&r| r <= k).count() as f32 / n;
    (
        within(1),
        within(5),
        within(10),
        ranks.get(ranks.len() / 2).copied().unwrap_or(0),
    )
}

pub fn run(
    sub: &Substrate,
    sp: &mut SubstratePersistence,
    n_questions: usize,
    background: usize,
    seed: u64,
    pool_kind: PoolKind,
    daemon: &Daemon,
) -> anyhow::Result<()> {
    // Every content section, by path, with its signatures.
    let mut by_path: HashMap<String, Vec<(SectionStream, Vec<WideQSig>)>> = HashMap::new();
    for (sid, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        let Some(sigs) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| decode_wide_sigs(&b))
        else {
            continue;
        };
        if sigs.is_empty() || !sigs.iter().all(readable) {
            continue;
        }
        let path = section_path(&d.debug_name).to_string();
        by_path.entry(path.clone()).or_default().push((
            SectionStream {
                path,
                stream: sid,
                tokens: sigs.len(),
            },
            sigs,
        ));
    }

    // Sampled questions, one a file, and a shared background of other files.
    // A calibration is keyed by the conversation it calibrates, whose `path`
    // names the file its sections hold.
    let asked = questions(sub);
    let agent = ureq::AgentBuilder::new().build();
    let listed = ask(daemon, &agent, &json!({ "group": GROUP }))?;
    let unit_path: HashMap<u64, &String> = listed
        .sections
        .iter()
        .filter_map(|s| Some((s.section.parse().ok()?, &s.path)))
        .collect();
    let mut picks: Vec<(u128, String, Vec<WideQSig>)> = Vec::new();
    for (unit, qs) in &asked {
        let Some(path) = unit_path
            .get(unit)
            .filter(|p| by_path.contains_key(p.as_str()))
        else {
            continue;
        };
        let Some(q) = qs
            .iter()
            .filter(|q| q.body.len() >= MIN_WORDS && q.body_sigs().iter().all(readable))
            .min_by_key(|q| seeded(seed, q.stream))
        else {
            continue;
        };
        picks.push((
            seeded(seed, q.stream),
            path.to_string(),
            q.body_sigs().to_vec(),
        ));
    }
    println!(
        "{} calibrated conversations, {} of them over a file whose sections hold signatures",
        asked.len(),
        picks.len()
    );
    picks.sort_by_key(|p| p.0);
    let mut seen: HashSet<String> = HashSet::new();
    picks.retain(|p| seen.insert(p.1.clone()));
    picks.truncate(n_questions);
    let asked_paths: HashSet<&str> = picks.iter().map(|p| p.1.as_str()).collect();

    // Each question's pool after its own file: the shared random background,
    // or the files the scan ranks highest for it.
    let pools: Vec<Vec<String>> = match pool_kind {
        PoolKind::Random => {
            let mut others: Vec<&String> = by_path
                .keys()
                .filter(|p| !asked_paths.contains(p.as_str()))
                .collect();
            // A file's place in the seeded order is its first section's stream's.
            others.sort_by_key(|p| seeded(seed, by_path[p.as_str()][0].0.stream.0));
            others.truncate(background);
            let others: Vec<String> = others.into_iter().cloned().collect();
            vec![others; picks.len()]
        }
        PoolKind::Scanned => {
            let probes: Vec<Probe> = picks
                .iter()
                .enumerate()
                .map(|(qi, p)| Probe {
                    question: qi,
                    part: Part::Question,
                    sigs: p.2.clone(),
                })
                .collect();
            let scores = phase_one(daemon, &agent, &probes, picks.len())?;
            scores
                .iter()
                .zip(&picks)
                .map(|(files, (_, own, _))| {
                    ranked(files)
                        .into_iter()
                        .map(|(p, ..)| p)
                        .filter(|p| p != own && by_path.contains_key(p))
                        .take(background)
                        .collect()
                })
                .collect()
        }
    };
    println!(
        "{} questions, each among its own file and {} {} files",
        picks.len(),
        background,
        match pool_kind {
            PoolKind::Random => "random background",
            PoolKind::Scanned => "of the scan's own top",
        }
    );

    // Each question against its pool, own file first. Files are read once
    // and kept while later questions still pool them.
    let mut remaining: HashMap<&str, usize> = HashMap::new();
    for (qi, (_, own, _)) in picks.iter().enumerate() {
        for p in once(own).chain(&pools[qi]) {
            *remaining.entry(p.as_str()).or_default() += 1;
        }
    }
    let mut files: HashMap<&str, File> = HashMap::new();
    let mut buf = Vec::new();
    let mut per_question: Vec<Vec<Vec<f32>>> = Vec::with_capacity(picks.len());
    for (qi, (_, own, words)) in picks.iter().enumerate() {
        let wanted: Vec<&str> = once(own.as_str())
            .chain(pools[qi].iter().map(String::as_str))
            .collect();
        for path in &wanted {
            if files.contains_key(path) {
                continue;
            }
            let mut f = File {
                sigs: Vec::new(),
                keys: Vec::new(),
            };
            for (s, sigs) in &by_path[*path] {
                let (k, t) = read_keys(sp, sub, s, &mut buf)?;
                f.keys.push(Keys::new(&k, t)?);
                f.sigs.push(sigs.clone());
            }
            files.insert(path, f);
        }
        let pool: Vec<&File> = wanted.iter().map(|p| &files[p]).collect();
        per_question.push(readings(words, &pool)?);
        for path in &wanted {
            let left = remaining
                .get_mut(path)
                .expect("every pooled file is counted");
            *left -= 1;
            if *left == 0 {
                files.remove(path);
            }
        }
        if qi % 50 == 49 {
            println!("  {} of {} questions", qi + 1, picks.len());
        }
    }

    // Each reading alone, then fused by reciprocal rank.
    let names: Vec<String> = ATTENTION
        .iter()
        .map(|a| a.0.to_string())
        .chain(
            [
                "signature best agreement (Q·Q)",
                "phase-lock peak (Q·Q)",
                "file length alone (tokens)",
            ]
            .map(str::to_string),
        )
        .chain(FUSED.iter().map(|(n, _)| n.to_string()))
        .collect();
    let rank_sets: Vec<Vec<usize>> = per_question
        .iter()
        .map(|values| {
            let single = values.iter().map(|v| rank_of(v[0], v));
            let cands: Vec<Candidate> = (0..values[0].len())
                .map(|f| Candidate {
                    answer: f == 0,
                    features: values.iter().map(|v| v[f]).collect(),
                })
                .collect();
            let fused = FUSED.iter().map(|(_, features)| {
                let s = fused(&cands, features);
                rank_of(s[0], &s)
            });
            single.chain(fused).collect()
        })
        .collect();
    let pool = background + 1;
    println!(
        "own file among {pool} (chance: top 1 {:.0}%, top 10 {:.0}%):",
        100.0 / pool as f32,
        1000.0 / pool as f32
    );
    for (i, name) in names.iter().enumerate() {
        let mut ranks: Vec<usize> = rank_sets.iter().map(|r| r[i]).collect();
        let (a, b, c, median) = summary(&mut ranks);
        println!(
            "  {name:<34} top 1 {:>3.0}%  top 5 {:>3.0}%  top 10 {:>3.0}%  median rank {median}",
            100.0 * a,
            100.0 * b,
            100.0 * c
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The summary counts ranks within each cut, and the median.**
    #[test]
    fn the_summary_counts_ranks_within_each_cut() {
        let mut r = vec![1, 12, 3, 7];
        assert_eq!(summary(&mut r), (0.25, 0.5, 0.75, 7));
    }
}
