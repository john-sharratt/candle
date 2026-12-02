//! Common probe tokens taken out, and the battery's questions scored again
//! without them: a signature IDF.
//!
//! A probe token is **common** when many other questions hold a token whose
//! signature agrees with it: question scaffolding ("where is … defined"),
//! chat framing, the words every question shares. Such a token votes on the
//! scan like any other and lends its votes to whatever matches scaffolding.
//! Its commonness is the share of a background's items holding at least one
//! token whose signature agrees with it at `at` or above.
//!
//! Two backgrounds are measured against, each a seeded pick of 100: the
//! substrate's calibration questions (what a question's scaffolding looks
//! like), and the code-reading kind's sections (what a token matches in the
//! gallery the scan reads — an IDF of the gallery itself).
//!
//! The battery's probes are cut into the parts a turn's reprojections read
//! (`battery_sample`), each part scored whole once and then again for each
//! background and each count swept, keeping that many of its rarest tokens,
//! against the same reported files; the rows are written as the battery
//! sample writes them with the background and the count ahead of each.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::Context;
use candle_conversation::persistence::content_hash::ContentHasher;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::provenance::{decode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;
use serde_json::json;

use crate::battery_sample::{
    probe_parts, read_questions, reported_files, score_into, Part, Probe, GROUP,
};
use crate::corpus::Question;
use crate::remote_gallery::Daemon;
use crate::sample_gate::ask;

/// Background questions the commonness is measured against.
const BACKGROUND: usize = 100;

/// How many of each probe's rarest tokens it keeps, swept; every probe is
/// also scored whole, as the baseline.
const KEEP: [usize; 8] = [128, 64, 32, 24, 16, 12, 8, 4];

/// The share of `a`'s sign bits `b` agrees with.
pub fn agreement(a: &WideQSig, b: &WideQSig) -> f32 {
    debug_assert_eq!(a.words.len(), b.words.len());
    let bits = a.words.len() * 64;
    let differ: u32 = a
        .words
        .iter()
        .zip(&b.words)
        .map(|(x, y)| (x ^ y).count_ones())
        .sum();
    1.0 - differ as f32 / bits as f32
}

/// The highest agreement `token` reaches in each of `background`'s questions.
pub fn best_per_question(token: &WideQSig, background: &[Vec<WideQSig>]) -> Vec<f32> {
    background
        .iter()
        .map(|q| q.iter().map(|t| agreement(token, t)).fold(0.0f32, f32::max))
        .collect()
}

/// The share of questions whose best agreement is `at` or above.
pub fn share_at(best: &[f32], at: f32) -> f32 {
    best.iter().filter(|&&b| b >= at).count() as f32 / best.len().max(1) as f32
}

/// A token's commonness: the share of background questions it hits, then
/// its mean best agreement across them, which orders tokens that hit as
/// many.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Commonness {
    pub share: f32,
    pub mean_best: f32,
}

impl Commonness {
    pub fn of(best: &[f32], at: f32) -> Self {
        Self {
            share: share_at(best, at),
            mean_best: best.iter().sum::<f32>() / best.len().max(1) as f32,
        }
    }
}

/// `sigs`' `n` rarest tokens by `common`, beside them, in their order in
/// the probe.
pub fn rarest(sigs: &[WideQSig], common: &[Commonness], n: usize) -> Vec<WideQSig> {
    let mut order: Vec<usize> = (0..sigs.len()).collect();
    order.sort_by(|&a, &b| {
        common[a]
            .share
            .total_cmp(&common[b].share)
            .then(common[a].mean_best.total_cmp(&common[b].mean_best))
    });
    let mut keep: Vec<usize> = order.into_iter().take(n).collect();
    keep.sort_unstable();
    keep.into_iter().map(|i| sigs[i].clone()).collect()
}

/// `key`'s rank under `seed`: a pick takes the lowest.
pub fn seeded(seed: u64, key: u64) -> u128 {
    let mut h = ContentHasher::new();
    h.update(&seed.to_le_bytes());
    h.update(&key.to_le_bytes());
    let k = h.finish();
    ((k.hi as u128) << 64) | k.lo as u128
}

/// `count` of `asked`'s questions, picked by `seed`, each its own words.
fn question_background(
    asked: &HashMap<u64, Vec<Question>>,
    count: usize,
    seed: u64,
) -> Vec<Vec<WideQSig>> {
    let mut all: Vec<(u128, &Question)> = asked
        .values()
        .flatten()
        .filter(|q| !q.body_sigs().is_empty())
        .map(|q| (seeded(seed, q.stream), q))
        .collect();
    all.sort_unstable_by_key(|(k, _)| *k);
    all.into_iter()
        .take(count)
        .map(|(_, q)| q.body_sigs().to_vec())
        .collect()
}

/// The path a section's stream is named by: its debug name is
/// `shared/files/<path>@<commit>#<lines>`.
pub fn section_path(debug_name: &str) -> &str {
    let name = debug_name
        .strip_prefix("shared/files/")
        .unwrap_or(debug_name);
    name.split(['@', '#']).next().unwrap_or(name)
}

/// `count` of the substrate's sections whose path is one of `paths` (the
/// code-reading kind's files), picked by `seed`, each its stored signatures;
/// and how many sections were there to pick from.
fn section_background(
    sub: &Substrate,
    paths: &HashSet<String>,
    count: usize,
    seed: u64,
) -> anyhow::Result<(Vec<Vec<WideQSig>>, usize)> {
    let mut held = Vec::new();
    let (mut sections, mut signed, mut names) = (0usize, 0usize, Vec::new());
    for (sid, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        sections += 1;
        signed += usize::from(e.wide_q_sigs.is_some());
        if names.len() < 8 && e.wide_q_sigs.is_some() {
            names.push(d.debug_name.clone());
        }
        if e.wide_q_sigs.is_some() && paths.contains(section_path(&d.debug_name)) {
            held.push((seeded(seed, sid.0), e));
        }
    }
    anyhow::ensure!(
        !held.is_empty(),
        "no section stream is named by a code-reading path: {sections} section streams, \
         {signed} with signatures, named like {names:?}"
    );
    let pool = held.len();
    held.sort_unstable_by_key(|(k, _)| *k);
    let picked = held
        .into_iter()
        .filter_map(|(_, e)| {
            let v = e.wide_q_sigs.as_ref()?;
            let sigs = decode_wide_sigs(&sub.located_bytes(v, e.ids.wide_q_sigs).ok()?)?;
            (!sigs.is_empty()).then_some(sigs)
        })
        .take(count)
        .collect();
    Ok((picked, pool))
}

/// `v`'s value at quantile `p`.
fn quantile(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(((v.len().max(1) - 1) as f32 * p) as usize)
        .copied()
        .unwrap_or(f32::NAN)
}

pub struct CommonRun<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub count: usize,
    pub seed: u64,
    pub at: f32,
    pub out: &'a Path,
    pub asked: &'a HashMap<u64, Vec<Question>>,
    pub sub: &'a Substrate,
    pub daemon: &'a Daemon,
}

/// Each of `probes`' tokens' commonness against `back`, and a summary line.
fn commonness(probes: &[Probe], back: &[Vec<WideQSig>], at: f32) -> Vec<Vec<Commonness>> {
    let (common, best): (Vec<Vec<Commonness>>, Vec<Vec<f32>>) = probes
        .iter()
        .map(|p| {
            p.sigs
                .par_iter()
                .map(|t| {
                    let per = best_per_question(t, back);
                    (
                        Commonness::of(&per, at),
                        per.iter().copied().fold(0.0, f32::max),
                    )
                })
                .unzip()
        })
        .unzip();
    let mut all_best: Vec<f32> = best.iter().flatten().copied().collect();
    let mut all_share: Vec<f32> = common.iter().flatten().map(|c| c.share).collect();
    println!(
        "  probe tokens {}: best background agreement p10 {:.3} p50 {:.3} p90 {:.3} | share of the background at ≥ {at:.2}: p50 {:.3} p75 {:.3} p90 {:.3} p99 {:.3}",
        all_best.len(),
        quantile(&mut all_best, 0.1),
        quantile(&mut all_best, 0.5),
        quantile(&mut all_best, 0.9),
        quantile(&mut all_share, 0.5),
        quantile(&mut all_share, 0.75),
        quantile(&mut all_share, 0.9),
        quantile(&mut all_share, 0.99),
    );
    common
}

pub fn run(r: CommonRun) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, r.limit)?;
    let agent = ureq::AgentBuilder::new().build();
    let reported = reported_files(r.daemon, &agent, &questions, r.count, r.seed)?;
    let probes = probe_parts(
        r.daemon,
        &questions,
        &[Part::Question, Part::Early, Part::Thinking],
    )?;
    let listed = ask(r.daemon, &agent, &json!({ "group": GROUP }))?;
    let paths: HashSet<String> = listed.sections.into_iter().map(|s| s.path).collect();
    let questions_back = question_background(r.asked, BACKGROUND, r.seed);
    let (sections_back, pool) = section_background(r.sub, &paths, BACKGROUND, r.seed)?;
    anyhow::ensure!(
        sections_back.len() == BACKGROUND,
        "only {} of {pool} code-reading sections hold signatures to pick from",
        sections_back.len()
    );
    let backgrounds = [("questions", questions_back), ("sections", sections_back)];

    if let Some(dir) = r.out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(r.out).with_context(|| format!("creating {}", r.out.display()))?;
    writeln!(
        w,
        "background,keep,id,category,part,sigs,section,path,raw,band,answer"
    )?;
    let mut written = score_into(
        r.daemon,
        &agent,
        &questions,
        &reported,
        &probes,
        "none,all,",
        &mut w,
    )?;
    for (name, back) in &backgrounds {
        println!(
            "background {name}: {} picked, {} tokens",
            back.len(),
            back.iter().map(Vec::len).sum::<usize>()
        );
        let common = commonness(&probes, back, r.at);
        for n in KEEP {
            let filtered: Vec<Probe> = probes
                .iter()
                .zip(&common)
                .map(|(p, c)| Probe {
                    question: p.question,
                    part: p.part,
                    sigs: rarest(&p.sigs, c, n),
                })
                .collect();
            let tokens: usize = filtered.iter().map(|p| p.sigs.len()).sum();
            println!("  keep {n}: {tokens} tokens over {} probes", filtered.len());
            written += score_into(
                r.daemon,
                &agent,
                &questions,
                &reported,
                &filtered,
                &format!("{name},{n},"),
                &mut w,
            )?;
        }
    }
    println!("wrote {written} rows to {}", r.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(words: &[u64]) -> WideQSig {
        WideQSig {
            n_heads: 1,
            words: words.to_vec(),
        }
    }

    /// **Agreement is the share of equal sign bits.**
    #[test]
    fn agreement_is_the_share_of_equal_bits() {
        let a = sig(&[0, 0]);
        assert_eq!(agreement(&a, &a), 1.0);
        assert_eq!(agreement(&a, &sig(&[u64::MAX, 0])), 0.5);
        assert_eq!(agreement(&a, &sig(&[0xFFFF, 0])), 1.0 - 16.0 / 128.0);
    }

    /// **A token's commonness is the share of questions it finds itself
    /// in**, each question counted once by its best token.
    #[test]
    fn commonness_is_the_share_of_questions_holding_it() {
        let t = sig(&[0]);
        let back = vec![
            vec![sig(&[u64::MAX]), sig(&[0])],
            vec![sig(&[u64::MAX])],
            vec![sig(&[0xFF]), sig(&[0xFFFF])],
            vec![],
        ];
        let best = best_per_question(&t, &back);
        assert_eq!(best, vec![1.0, 0.0, 1.0 - 8.0 / 64.0, 0.0]);
        assert_eq!(share_at(&best, 0.8), 0.5);
        assert_eq!(share_at(&best, 0.95), 0.25);
    }

    /// **A probe keeps its rarest tokens**, ties broken by mean agreement,
    /// in their order in the probe; asking for more keeps them all.
    #[test]
    fn a_probe_keeps_its_rarest_tokens() {
        let sigs = vec![sig(&[1]), sig(&[2]), sig(&[3]), sig(&[4])];
        let c = |share, mean_best| Commonness { share, mean_best };
        let common = [c(0.4, 0.7), c(0.01, 0.6), c(0.1, 0.5), c(0.01, 0.55)];
        assert_eq!(rarest(&sigs, &common, 2), vec![sig(&[2]), sig(&[4])]);
        assert_eq!(
            rarest(&sigs, &common, 3),
            vec![sig(&[2]), sig(&[3]), sig(&[4])]
        );
        assert_eq!(rarest(&sigs, &common, 9).len(), 4);
    }

    /// **A section's stream names its file's path**, between the shared
    /// files' prefix and the commit.
    #[test]
    fn a_sections_stream_names_its_path() {
        assert_eq!(
            section_path("shared/files/candle/candle-conversation/src/tree/patch.rs@80e92620#1-53"),
            "candle/candle-conversation/src/tree/patch.rs"
        );
        assert_eq!(
            section_path("candle/zend/src/a.rs#3"),
            "candle/zend/src/a.rs"
        );
    }
}
