//! Real attention as phase 2 (`docs/results/provenance_attention_2026-12-02.md`).
//!
//! Phase 1 is the scan, as `rerank` runs it. Each question's top `candidates`
//! files, and its answer files wherever they rank, are then read by real
//! attention ([`crate::attention`]): the question window's queries against
//! every token of every section of the file, at the two top capture layers,
//! from the keys the log holds ([`crate::key_reads`]). Each file keeps its own
//! log-sum-exps, so every filter on the attention's cost is evaluated after
//! the one pass:
//! - the pool the softmax runs over: the phase-1 top 30, 100 or 300;
//! - the layers: the upper, the top, or both;
//! - the dims: every one, or the position-free ones;
//! - the temperature.
//!
//! The queries are the probe's own: its signature bits as ±1, or, given a
//! directory of captured Q (`/v1/substrate/zend/probe-q`, one
//! `<question id>.json` a question), the raw Q values.
//!
//! A file is read three ways: the mass it draws in the pool, its mass per key
//! (free of its length) and its hardest key. Each reading ranks a pool's files
//! by that alone and fused with
//! phase 1 and the question's phase locks (§3 of the rerank results); each is
//! reported end to end over every question, with the keys the pool holds per
//! question — the attention's cost.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::{ProbeBand, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;
use serde::Deserialize;

use crate::attention::{
    aggregate, attend, chunk_scores, prefiltered, standardise_tokens, token_values, Agg,
    ChunkScores, FileAttn, Keys, Kind, Prefilter, Queries, Reading, CHUNK, DIMS, LH, TEMPS,
};
use crate::battery_sample::{is_answer, probe_parts, read_questions, Part};
use crate::fusion::{hit_rates, Candidate};
use crate::key_reads::{read_keys, section_streams, SectionStream};
use crate::phase_lock::Locks;
use crate::qk_score::{readable, signs, HEAD_DIM, N_KV_HEAD};
use crate::regions::reach;
use crate::remote_gallery::Daemon;
use crate::rerank::{file_locks, phase_one, ranked, sections_of};

/// Files whose keys are held at once.
const KEY_BATCH: usize = 32;
/// The pools the softmax is normalised over: phase 1's top files.
const POOLS: [usize; 3] = [30, 100, 300];
/// Layer-head subsets: the upper capture layer, the top one, both.
const LAYER_SETS: [(&str, &[usize]); 3] = [
    ("upper", &[0, 1]),
    ("top", &[2, 3]),
    ("both", &[0, 1, 2, 3]),
];

/// How a file is read from its attention summary, per query token.
#[derive(Debug, Clone, Copy)]
enum Read {
    /// Its softmax values ([`Kind`]).
    Tokens(Kind),
    /// Its hardest key's logit, no softmax.
    Max,
}

/// How the query tokens' values become one, and whether each token is first
/// standardised across the pool's files ([`standardise_tokens`]).
const AGGS: [(&str, Agg, bool); 6] = [
    ("mean", Agg::Mean, false),
    ("top3", Agg::Top(3), false),
    ("top1", Agg::Top(1), false),
    ("z-mean", Agg::Mean, true),
    ("z-top3", Agg::Top(3), true),
    ("z-top1", Agg::Top(1), true),
];

/// Readings shown per column; every one is in the CSV.
const TOP_SHOWN: usize = 8;

/// Chunks each query token keeps under the prefilter, of the whole pool's.
const PREFILTER_KEEPS: [usize; 6] = [4, 16, 64, 256, 1024, usize::MAX];

/// A query token's value for a file none of whose chunks it kept: below any
/// logit.
const UNREAD: f32 = -1.0e6;

/// A question's capture as the probe-q route answers it. A capture made
/// before the route returned K has none.
#[derive(Deserialize)]
struct CapturedQ {
    question: usize,
    layers: usize,
    n_kv_head: usize,
    head_dim: usize,
    q: String,
    #[serde(default)]
    k: String,
}

/// A question window's queries, `[token][layer-head][dim]`: the captured Q's
/// two top layers when there is one, else the signature's bits as ±1.
fn window_queries(
    sigs: &[WideQSig],
    captured: Option<&ProbeBand>,
    start: usize,
) -> anyhow::Result<Queries> {
    let n = sigs.len();
    let mut rows = Vec::with_capacity(n * LH * HEAD_DIM);
    match captured {
        Some(q) => {
            anyhow::ensure!(
                q.n_kv_head == N_KV_HEAD && q.head_dim == HEAD_DIM && q.layers >= 2,
                "captured Q of {} layers × {} heads × {} dims",
                q.layers,
                q.n_kv_head,
                q.head_dim
            );
            anyhow::ensure!(
                q.tokens() >= start + n,
                "captured Q holds {} tokens",
                q.tokens()
            );
            let w = q.width();
            for t in start..start + n {
                let row = &q.values[t * w..(t + 1) * w];
                // The top two layers, `[layer][head][dim]`, are the row's tail.
                rows.extend_from_slice(&row[w - LH * HEAD_DIM..]);
            }
        }
        None => {
            anyhow::ensure!(
                sigs.iter().all(readable),
                "a signature lacks the read groups"
            );
            for s in sigs {
                rows.extend(signs(s));
            }
        }
    }
    Ok(Queries::new(&rows, n)?)
}

/// `dir`'s capture for question `id`, when it holds one.
fn read_capture(dir: &Path, id: &str) -> anyhow::Result<Option<(CapturedQ, PathBuf)>> {
    let path = dir.join(format!("{id}.json"));
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(None);
    };
    let c: CapturedQ =
        serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
    Ok(Some((c, path)))
}

/// One band of a capture, decoded.
fn band(c: &CapturedQ, b64: &str, path: &Path) -> anyhow::Result<ProbeBand> {
    let bytes = STANDARD.decode(b64)?;
    ProbeBand::decode_f16(&bytes, c.layers, c.n_kv_head, c.head_dim)
        .with_context(|| format!("{}: a band of no whole tokens", path.display()))
}

/// `dir`'s captured Q for question `id`, and the tokens that are its question,
/// when it holds one.
pub fn read_captured(dir: &Path, id: &str) -> anyhow::Result<Option<(ProbeBand, usize)>> {
    let Some((c, path)) = read_capture(dir, id)? else {
        return Ok(None);
    };
    Ok(Some((band(&c, &c.q, &path)?, c.question)))
}

/// `dir`'s captured K for question `id`, when it holds a capture made with K.
pub fn read_captured_k(dir: &Path, id: &str) -> anyhow::Result<Option<ProbeBand>> {
    let Some((c, path)) = read_capture(dir, id)? else {
        return Ok(None);
    };
    if c.k.is_empty() {
        return Ok(None);
    }
    Ok(Some(band(&c, &c.k, &path)?))
}

pub struct Attend<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub candidates: usize,
    pub out: &'a Path,
    /// The window whose queries attend: the question's, or its reasoning's.
    pub window: Part,
    pub captured: Option<&'a Path>,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub daemon: &'a Daemon,
}

pub fn run(a: Attend) -> anyhow::Result<()> {
    let questions = read_questions(a.batteries, a.limit)?;
    let agent = ureq::AgentBuilder::new().build();
    let probes = probe_parts(
        a.daemon,
        &questions,
        &[Part::Question, Part::Early, Part::Thinking],
    )?;
    let t = Instant::now();
    let scores = phase_one(a.daemon, &agent, &probes, questions.len())?;
    let ranks: Vec<Vec<(String, f32, usize)>> = scores.iter().map(ranked).collect();
    println!("phase 1 in {:.1}s", t.elapsed().as_secs_f64());

    // Each question's rows: its candidates and its answer files.
    let rows: Vec<Vec<(String, f32, usize, bool)>> = questions
        .iter()
        .zip(&ranks)
        .map(|(q, r)| {
            r.iter()
                .filter(|(p, _, rank)| *rank <= a.candidates || is_answer(p, &q.files))
                .map(|(p, s, rank)| (p.clone(), *s, *rank, is_answer(p, &q.files)))
                .collect()
        })
        .collect();
    let paths: HashSet<String> = rows.iter().flatten().map(|(p, ..)| p.clone()).collect();
    let jobs: Vec<(usize, usize)> = rows
        .iter()
        .enumerate()
        .flat_map(|(qi, rs)| (0..rs.len()).map(move |k| (qi, k)))
        .collect();

    // The window's queries, and the question window's phase locks with each
    // file.
    let mut queries = Vec::with_capacity(questions.len());
    let mut windows = Vec::with_capacity(questions.len());
    let mut from_capture = 0usize;
    let part_sigs = |qi: usize, part: Part| -> Vec<WideQSig> {
        probes
            .iter()
            .find(|p| p.question == qi && p.part == part)
            .map(|p| p.sigs.clone())
            .unwrap_or_default()
    };
    for (qi, q) in questions.iter().enumerate() {
        let sigs = part_sigs(qi, a.window);
        let captured = match a.captured {
            Some(dir) => read_captured(dir, &q.id)?,
            None => None,
        };
        // Where the window starts in the turn the capture holds.
        let start = captured.as_ref().map_or(0, |(q, question)| {
            a.window.span(*question, q.tokens()).start
        });
        from_capture += usize::from(captured.is_some());
        queries.push(window_queries(
            &sigs,
            captured.as_ref().map(|c| &c.0),
            start,
        )?);
        windows.push(part_sigs(qi, Part::Question));
    }
    println!(
        "queries: {from_capture} of {} questions from captured Q, the rest from signature bits",
        questions.len()
    );
    let t = Instant::now();
    let sections = sections_of(a.sub, &paths);
    // The question window's phase locks and its best agreement with each
    // file: the signature readings phase 2 already has.
    let (locks, agree): (Vec<Locks>, Vec<f32>) = jobs
        .par_iter()
        .map(|&(qi, k)| {
            let none = Vec::new();
            let secs = sections.get(&rows[qi][k].0).unwrap_or(&none);
            (
                file_locks(&windows[qi], secs),
                reach(&windows[qi], secs).whole,
            )
        })
        .unzip();
    drop(sections);
    println!("locks in {:.1}s", t.elapsed().as_secs_f64());

    // Every job's attention, a batch of files' keys at a time.
    let streams = section_streams(a.sub, &paths);
    let mut by_path: HashMap<&str, Vec<&SectionStream>> = HashMap::new();
    for s in &streams {
        by_path.entry(s.path.as_str()).or_default().push(s);
    }
    let mut jobs_of: HashMap<&str, Vec<usize>> = HashMap::new();
    for (j, &(qi, k)) in jobs.iter().enumerate() {
        jobs_of.entry(rows[qi][k].0.as_str()).or_default().push(j);
    }
    let mut files: Vec<&str> = by_path.keys().copied().collect();
    files.sort_unstable();
    let mut tokens_of: HashMap<&str, usize> = HashMap::new();
    for s in &streams {
        *tokens_of.entry(s.path.as_str()).or_default() += s.tokens;
    }
    let mut attn: Vec<Option<FileAttn>> = vec![None; jobs.len()];
    let mut chunked: Vec<Option<ChunkScores>> = vec![None; jobs.len()];
    let (mut read_s, mut score_s, mut failed) = (0f64, 0f64, 0usize);
    let mut buf = Vec::new();
    for (b, batch) in files.chunks(KEY_BATCH).enumerate() {
        let t = Instant::now();
        let mut raw: Vec<(&str, Vec<f32>, usize)> = Vec::new();
        for &f in batch {
            for s in &by_path[f] {
                match read_keys(a.sp, a.sub, s, &mut buf) {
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
        let keys: Vec<(&str, Keys)> = raw
            .into_par_iter()
            .map(|(f, k, n)| Ok((f, Keys::new(&k, n)?)))
            .collect::<candle::Result<_>>()?;
        let mut of_file: HashMap<&str, Vec<&Keys>> = HashMap::new();
        for (f, k) in &keys {
            of_file.entry(f).or_default().push(k);
        }
        let batch_jobs: Vec<usize> = batch
            .iter()
            .filter_map(|f| jobs_of.get(f))
            .flatten()
            .copied()
            .collect();
        let done: Vec<(usize, FileAttn, ChunkScores)> = batch_jobs
            .par_iter()
            .map(|&j| {
                let (qi, k) = jobs[j];
                let secs = of_file
                    .get(rows[qi][k].0.as_str())
                    .map_or(&[][..], Vec::as_slice);
                Ok((
                    j,
                    attend(&queries[qi], secs)?,
                    chunk_scores(&queries[qi], secs)?,
                ))
            })
            .collect::<candle::Result<_>>()?;
        for (j, f, c) in done {
            attn[j] = Some(f);
            chunked[j] = Some(c);
        }
        score_s += t.elapsed().as_secs_f64();
        if b % 20 == 0 {
            println!(
                "  attention: {} of {} files — read {read_s:.1}s, attended {score_s:.1}s",
                b * KEY_BATCH + batch.len(),
                files.len()
            );
        }
    }
    println!(
        "attention: {} sections of {} files read in {read_s:.1}s, attended in {score_s:.1}s, {failed} unreadable",
        streams.len(),
        files.len()
    );

    // Every reading, every pool.
    let mut readings: Vec<(String, Read, (Agg, bool), Reading)> = Vec::new();
    for dims in 0..DIMS {
        let dn = if dims == 0 { "all" } else { "nope" };
        for (ln, lhs) in LAYER_SETS {
            for (an, agg, z) in AGGS {
                for (ti, temp) in TEMPS.iter().enumerate() {
                    let r = Reading {
                        dims,
                        temp: ti,
                        lhs,
                    };
                    for (kn, kind) in [("mass", Kind::Mass), ("per-key", Kind::PerKey)] {
                        readings.push((
                            format!("{kn} {ln} {dn} {an} t×{temp}"),
                            Read::Tokens(kind),
                            (agg, z),
                            r,
                        ));
                    }
                }
                let r = Reading { dims, temp: 0, lhs };
                readings.push((format!("max {ln} {dn} {an}"), Read::Max, (agg, z), r));
            }
        }
    }
    let mut w = fs::File::create(a.out).with_context(|| format!("creating {}", a.out.display()))?;
    writeln!(
        w,
        "pool,keys_per_question,reading,alone_1,alone_5,alone_10,agreed_1,agreed_5,agreed_10,locks_1,locks_5,locks_10"
    )?;
    for pool in POOLS.into_iter().filter(|&p| p <= a.candidates) {
        let mut keys_held = 0usize;
        let pools: Vec<Vec<usize>> = (0..questions.len())
            .map(|qi| {
                jobs.iter()
                    .enumerate()
                    .filter(|(j, &(q, k))| q == qi && rows[q][k].2 <= pool && attn[*j].is_some())
                    .map(|(j, _)| j)
                    .collect()
            })
            .collect();
        for p in pools.iter().flatten() {
            let (qi, k) = jobs[*p];
            keys_held += tokens_of.get(rows[qi][k].0.as_str()).copied().unwrap_or(0);
        }
        let per_question = keys_held / questions.len().max(1);
        let base = |qi: usize, features: &dyn Fn(usize) -> f32| -> Vec<Candidate> {
            pools[qi]
                .iter()
                .map(|&j| {
                    let (q, k) = jobs[j];
                    Candidate {
                        answer: rows[q][k].3,
                        // 0 phase 1, 1 lock peak, 2 long runs, 3 the
                        // reading, 4 best agreement.
                        features: vec![
                            rows[q][k].1,
                            locks[j].peak,
                            locks[j].long_runs as f32,
                            features(j),
                            agree[j],
                        ],
                    }
                })
                .collect()
        };
        let none = |_: usize| 0.0;
        let baseline: Vec<Vec<Candidate>> =
            (0..questions.len()).map(|qi| base(qi, &none)).collect();
        let p1 = hit_rates(&baseline, &[0], &[1, 5, 10]);
        let locked = hit_rates(&baseline, &[0, 1, 2], &[1, 5, 10]);
        let agreed = hit_rates(&baseline, &[0, 4, 1, 2], &[1, 5, 10]);
        println!(
            "\npool {pool} (≈{per_question} keys a question): phase 1 {:.0}/{:.0}/{:.0}%, phase 1 + locks {:.0}/{:.0}/{:.0}%, phase 1 + agreement + locks {:.0}/{:.0}/{:.0}%",
            100.0 * p1[0],
            100.0 * p1[1],
            100.0 * p1[2],
            100.0 * locked[0],
            100.0 * locked[1],
            100.0 * locked[2],
            100.0 * agreed[0],
            100.0 * agreed[1],
            100.0 * agreed[2]
        );
        let results: Vec<(&String, [Vec<f32>; 3])> = readings
            .par_iter()
            .map(|(name, read, (agg, z), r)| {
                let per: Vec<Vec<Candidate>> = (0..questions.len())
                    .map(|qi| {
                        let files: Vec<&FileAttn> =
                            pools[qi].iter().filter_map(|&j| attn[j].as_ref()).collect();
                        let mut values: Vec<Vec<f32>> = match read {
                            Read::Tokens(kind) => token_values(&files, *kind, *r),
                            Read::Max => files
                                .iter()
                                .map(|f| {
                                    (0..f.n)
                                        .map(|i| {
                                            r.lhs
                                                .iter()
                                                .map(|&lh| f.max_at(r.dims, lh, i))
                                                .sum::<f32>()
                                                / r.lhs.len().max(1) as f32
                                        })
                                        .collect()
                                })
                                .collect(),
                        };
                        if *z {
                            standardise_tokens(&mut values);
                        }
                        let at: HashMap<usize, f32> = pools[qi]
                            .iter()
                            .copied()
                            .zip(values.iter().map(|v| aggregate(v, *agg)))
                            .collect();
                        base(qi, &|j| at[&j])
                    })
                    .collect();
                (
                    name,
                    [
                        hit_rates(&per, &[3], &[1, 5, 10]),
                        hit_rates(&per, &[0, 4, 1, 2, 3], &[1, 5, 10]),
                        hit_rates(&per, &[0, 1, 2, 3], &[1, 5, 10]),
                    ],
                )
            })
            .collect();
        for (name, [alone, p1, locked]) in &results {
            writeln!(
                w,
                "{pool},{per_question},{name},{},{},{},{},{},{},{},{},{}",
                alone[0], alone[1], alone[2], p1[0], p1[1], p1[2], locked[0], locked[1], locked[2]
            )?;
        }
        let pct = |v: &[f32]| {
            format!(
                "{:>3.0} {:>3.0} {:>3.0}%",
                100.0 * v[0],
                100.0 * v[1],
                100.0 * v[2]
            )
        };
        for (title, col) in [
            ("alone", 0usize),
            ("+ phase 1 + agreement + locks", 1),
            ("+ phase 1 + locks", 2),
        ] {
            let mut best: Vec<&(&String, [Vec<f32>; 3])> = results.iter().collect();
            best.sort_by(|a, b| {
                let k = |x: &[Vec<f32>; 3]| (x[col][1] + x[col][2], x[col][0]);
                k(&b.1).partial_cmp(&k(&a.1)).unwrap_or(Ordering::Equal)
            });
            println!("  best {title}, by top 5 + top 10:");
            for (name, r) in best.iter().take(TOP_SHOWN) {
                println!(
                    "    {name:<34} alone {}   + p1 + agreement + locks {}   + p1 + locks {}",
                    pct(&r[0]),
                    pct(&r[1]),
                    pct(&r[2])
                );
            }
        }

        // The chunk prefilter: each query token reads exactly only the chunks
        // of the pool its prefilter ranks highest; a file reads the best key
        // of those it holds, over the top 3 query tokens. Unbounded, it is
        // the hardest-key reading over every chunk.
        let pool_chunks: usize = pools
            .iter()
            .flatten()
            .filter_map(|&j| chunked[j].as_ref())
            .map(|c| c.chunks)
            .sum::<usize>()
            / questions.len().max(1);
        println!(
            "  chunk prefilter (≈{pool_chunks} chunks a question; a query token reads its kept chunks' {CHUNK} keys each):"
        );
        for (pn, by) in [("centroid", Prefilter::Centroid), ("sign", Prefilter::Sign)] {
            for keep in PREFILTER_KEEPS {
                let per: Vec<Vec<Candidate>> = (0..questions.len())
                    .map(|qi| {
                        let files: Vec<&ChunkScores> = pools[qi]
                            .iter()
                            .filter_map(|&j| chunked[j].as_ref())
                            .collect();
                        let values = prefiltered(&files, by, keep);
                        let at: HashMap<usize, f32> = pools[qi]
                            .iter()
                            .copied()
                            .zip(values.iter().map(|v| {
                                let v: Vec<f32> = v.iter().map(|x| x.unwrap_or(UNREAD)).collect();
                                aggregate(&v, Agg::Top(3))
                            }))
                            .collect();
                        base(qi, &|j| at[&j])
                    })
                    .collect();
                let alone = hit_rates(&per, &[3], &[1, 5, 10]);
                let p1 = hit_rates(&per, &[0, 4, 1, 2, 3], &[1, 5, 10]);
                let locked = hit_rates(&per, &[0, 1, 2, 3], &[1, 5, 10]);
                let read = keep.saturating_mul(CHUNK).min(pool_chunks * CHUNK);
                let kept = if keep == usize::MAX {
                    "all".to_string()
                } else {
                    keep.to_string()
                };
                println!(
                    "    {pn:<8} keep {kept:>5} ({:>6.2}% of keys read exactly)  alone {}   + p1 + agreement + locks {}   + p1 + locks {}",
                    100.0 * read as f64 / (pool_chunks * CHUNK).max(1) as f64,
                    pct(&alone),
                    pct(&p1),
                    pct(&locked)
                );
                writeln!(
                    w,
                    "{pool},{per_question},prefilter {pn} keep {kept},{},{},{},{},{},{},{},{},{}",
                    alone[0],
                    alone[1],
                    alone[2],
                    p1[0],
                    p1[1],
                    p1[2],
                    locked[0],
                    locked[1],
                    locked[2]
                )?;
            }
        }
    }
    println!("wrote {}", a.out.display());
    Ok(())
}
