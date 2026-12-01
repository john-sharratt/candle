//! Real attention with the raw Q, layer by layer: which of the model's
//! attention layers finds the files a question is about.
//!
//! Each battery question's captured Q (`capture-q`) — every token's query at
//! every capture layer, the first query head of each KV group — attends over
//! the keys of its phase-1 candidates at the same layer, read from the log
//! ([`crate::key_reads::read_layer_keys`]). Per (question, file, layer, KV
//! head, query token) a file keeps the log-sum-exp of its keys' logits at each
//! temperature and its hardest key's logit, so every reading is taken after
//! the one pass:
//! - each layer alone, the two KV heads averaged;
//! - groups of layers averaged;
//! - per key (`lse − ln T`, free of the file's length) or the hardest key;
//! - over the mean, the top 3 or the top 1 query tokens.
//!
//! Each reading ranks the pool's files alone and fused with phase 1 and the
//! question's phase locks (§3 of the rerank results), end to end over every
//! question with a capture.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::{Device, Tensor};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::{ProbeQ, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attend::read_captured;
use crate::attention::{aggregate, log_add, Agg};
use crate::battery_sample::{is_answer, probe_parts, read_questions, Part};
use crate::fusion::{hit_rates, Candidate};
use crate::key_reads::{layout, read_layer_keys, section_streams, SectionStream, DRAFT_LAYERS};
use crate::phase_lock::Locks;
use crate::qk_score::{HEAD_DIM, N_KV_HEAD};
use crate::remote_gallery::Daemon;
use crate::rerank::{file_locks, phase_one, ranked, sections_of};

/// Temperatures, as multiples of `1 / √HEAD_DIM`.
pub const TEMPS: [f32; 4] = [1.0, 2.0, 4.0, 8.0];
/// Files whose keys are held at once.
const KEY_BATCH: usize = 16;
/// The pools ranked: phase 1's top files.
const POOLS: [usize; 2] = [30, 100];
/// Readings shown per pool; every one is in the CSV.
const TOP_SHOWN: usize = 12;

/// One section's keys at every capture layer: `[layer][head]` of
/// `[dim][token]`.
pub struct LayerKeys {
    tokens: usize,
    per: Vec<Tensor>,
}

impl LayerKeys {
    pub fn new(k: &[f32], layers: usize, tokens: usize) -> candle::Result<Self> {
        let per = (0..layers * N_KV_HEAD)
            .map(|lh| {
                let s = &k[lh * tokens * HEAD_DIM..(lh + 1) * tokens * HEAD_DIM];
                Tensor::from_slice(s, (tokens, HEAD_DIM), &Device::Cpu)?.t()
            })
            .collect::<candle::Result<_>>()?;
        Ok(Self { tokens, per })
    }
}

/// A question window's queries at every capture layer: `[layer][head]` of
/// `[query token][dim]`.
pub struct LayerQueries {
    n: usize,
    per: Vec<Tensor>,
}

impl LayerQueries {
    /// Tokens `start..start + n` of `q`.
    pub fn new(q: &ProbeQ, start: usize, n: usize) -> candle::Result<Self> {
        let w = q.width();
        let per = (0..q.layers * q.n_kv_head)
            .map(|lh| {
                let rows: Vec<f32> = (start..start + n)
                    .flat_map(|t| {
                        let at = t * w + lh * q.head_dim;
                        q.values[at..at + q.head_dim].iter().copied()
                    })
                    .collect();
                Tensor::from_vec(rows, (n, q.head_dim), &Device::Cpu)
            })
            .collect::<candle::Result<_>>()?;
        Ok(Self { n, per })
    }
}

/// A file's attention against one question at every layer: per (layer, head,
/// temperature, query token) the log-sum-exp of its keys' logits, and per
/// (layer, head, query token) its hardest key's logit at unit temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerAttn {
    pub n: usize,
    pub layers: usize,
    pub tokens: usize,
    /// `[layer][head][temp][query token]`.
    pub lse: Vec<f32>,
    /// `[layer][head][query token]`.
    pub max: Vec<f32>,
}

impl LayerAttn {
    fn lse_at(&self, l: usize, h: usize, t: usize, i: usize) -> f32 {
        self.lse[((l * N_KV_HEAD + h) * TEMPS.len() + t) * self.n + i]
    }

    fn max_at(&self, l: usize, h: usize, i: usize) -> f32 {
        self.max[(l * N_KV_HEAD + h) * self.n + i]
    }

    /// Per query token, averaged over `layers` and both heads: the per-key
    /// log weight at temperature `temp` (`lse − ln T`), or with `temp` `None`
    /// the hardest key's logit.
    pub fn token_values(&self, layers: &[usize], temp: Option<usize>) -> Vec<f32> {
        let k = (layers.len() * N_KV_HEAD).max(1) as f32;
        let ln_t = (self.tokens.max(1) as f32).ln();
        (0..self.n)
            .map(|i| {
                let mut s = 0f32;
                for &l in layers {
                    for h in 0..N_KV_HEAD {
                        s += match temp {
                            Some(t) => self.lse_at(l, h, t, i) - ln_t,
                            None => self.max_at(l, h, i),
                        };
                    }
                }
                s / k
            })
            .collect()
    }
}

/// `q` against every token of a file's `sections`, at every layer.
pub fn attend_layers(
    q: &LayerQueries,
    sections: &[&LayerKeys],
    layers: usize,
) -> candle::Result<LayerAttn> {
    let n = q.n;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut lse = vec![f32::NEG_INFINITY; layers * N_KV_HEAD * TEMPS.len() * n];
    let mut max = vec![f32::NEG_INFINITY; layers * N_KV_HEAD * n];
    for keys in sections {
        if keys.tokens == 0 {
            continue;
        }
        for lh in 0..layers * N_KV_HEAD {
            let logits: Vec<Vec<f32>> = q.per[lh].matmul(&keys.per[lh])?.to_vec2()?;
            for (i, row) in logits.iter().enumerate() {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
                let at = lh * n + i;
                max[at] = max[at].max(m);
                for (ti, &temp) in TEMPS.iter().enumerate() {
                    let s = scale * temp;
                    let top = m * temp;
                    let sum: f32 = row.iter().map(|&x| (x * s - top).exp()).sum();
                    let at = (lh * TEMPS.len() + ti) * n + i;
                    lse[at] = log_add(lse[at], top + sum.ln());
                }
            }
        }
    }
    Ok(LayerAttn {
        n,
        layers,
        tokens: sections.iter().map(|k| k.tokens).sum(),
        lse,
        max,
    })
}

pub struct LayerSweep<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub candidates: usize,
    pub out: &'a Path,
    pub captured: &'a Path,
    /// The one KV layer read, when not every capture layer.
    pub layer: Option<usize>,
    /// Whether the query is the captured Q's signs (±1, as a signature keeps
    /// them) rather than its values.
    pub sign: bool,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub daemon: &'a Daemon,
}

/// `q` cut to KV layer `layer` alone, when one is named, and taken as its
/// signs (`≥ 0` → +1, else −1, as `WideQSig::from_band` reads a bit) when
/// `sign`.
pub fn select(q: &ProbeQ, layer: Option<usize>, sign: bool) -> ProbeQ {
    let per_layer = q.n_kv_head * q.head_dim;
    let (layers, values): (usize, Vec<f32>) = match layer {
        Some(l) => (
            1,
            q.values
                .chunks_exact(q.width())
                .flat_map(|t| t[l * per_layer..(l + 1) * per_layer].iter().copied())
                .collect(),
        ),
        None => (q.layers, q.values.clone()),
    };
    let values = if sign {
        values
            .into_iter()
            .map(|x| if x >= 0.0 { 1.0 } else { -1.0 })
            .collect()
    } else {
        values
    };
    ProbeQ {
        layers,
        n_kv_head: q.n_kv_head,
        head_dim: q.head_dim,
        values,
    }
}

pub fn run(a: LayerSweep) -> anyhow::Result<()> {
    let all = read_questions(a.batteries, a.limit)?;
    // Only the questions with a capture.
    let mut captures = Vec::new();
    let mut questions = Vec::new();
    for q in all {
        if let Some(c) = read_captured(a.captured, &q.id)? {
            captures.push(c);
            questions.push(q);
        }
    }
    anyhow::ensure!(
        !questions.is_empty(),
        "no captured Q in {}",
        a.captured.display()
    );
    let captured_layers = captures[0].0.layers;
    anyhow::ensure!(
        captures.iter().all(|(q, _)| q.layers == captured_layers
            && q.n_kv_head == N_KV_HEAD
            && q.head_dim == HEAD_DIM),
        "captures of differing geometry"
    );
    if let Some(l) = a.layer {
        anyhow::ensure!(l < captured_layers, "no KV layer {l} of {captured_layers}");
    }
    // The layers read, from KV layer `first`, and the query each takes.
    let first = a.layer.unwrap_or(0);
    let captures: Vec<(ProbeQ, usize)> = captures
        .iter()
        .map(|(q, question)| (select(q, a.layer, a.sign), *question))
        .collect();
    let layers = captures[0].0.layers;
    println!(
        "{} questions with captured Q at {captured_layers} layers; reading {layers} from KV layer {first}, {}",
        questions.len(),
        if a.sign { "sign(Q)" } else { "raw Q" }
    );

    let agent = ureq::AgentBuilder::new().build();
    let probes = probe_parts(
        a.daemon,
        &questions,
        &[Part::Question, Part::Early, Part::Thinking],
    )?;
    let scores = phase_one(a.daemon, &agent, &probes, questions.len())?;
    let ranks: Vec<Vec<(String, f32, usize)>> = scores.iter().map(ranked).collect();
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

    // The question windows: the capture's own prefilled turn, and its
    // signatures for the locks.
    let mut queries = Vec::with_capacity(questions.len());
    let mut windows: Vec<Vec<WideQSig>> = Vec::with_capacity(questions.len());
    for (qi, (q, question)) in captures.iter().enumerate() {
        queries.push(LayerQueries::new(q, 0, *question)?);
        windows.push(
            probes
                .iter()
                .find(|p| p.question == qi && p.part == Part::Question)
                .map(|p| p.sigs.clone())
                .unwrap_or_default(),
        );
    }
    let t = Instant::now();
    let sections = sections_of(a.sub, &paths);
    let locks: Vec<Locks> = jobs
        .par_iter()
        .map(|&(qi, k)| {
            let none = Vec::new();
            file_locks(&windows[qi], sections.get(&rows[qi][k].0).unwrap_or(&none))
        })
        .collect();
    drop(sections);
    println!("locks in {:.1}s", t.elapsed().as_secs_f64());

    // Every job's attention at every layer, a batch of files' keys at a time.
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
    let mut attn: Vec<Option<LayerAttn>> = vec![None; jobs.len()];
    let (mut read_s, mut score_s, mut failed) = (0f64, 0f64, 0usize);
    let mut buf = Vec::new();
    for (b, batch) in files.chunks(KEY_BATCH).enumerate() {
        let t = Instant::now();
        let mut raw: Vec<(&str, Vec<f32>, usize)> = Vec::new();
        for &f in batch {
            for s in &by_path[f] {
                let read = layout(a.sub, s).and_then(|(_, total)| {
                    anyhow::ensure!(
                        total == captured_layers + DRAFT_LAYERS,
                        "{}: {total} KV layers",
                        s.path
                    );
                    read_layer_keys(a.sp, a.sub, s, first..first + layers, &mut buf)
                });
                match read {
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
        let keys: Vec<(&str, LayerKeys)> = raw
            .into_par_iter()
            .map(|(f, k, n)| Ok((f, LayerKeys::new(&k, layers, n)?)))
            .collect::<candle::Result<_>>()?;
        let mut of_file: HashMap<&str, Vec<&LayerKeys>> = HashMap::new();
        for (f, k) in &keys {
            of_file.entry(f).or_default().push(k);
        }
        let batch_jobs: Vec<usize> = batch
            .iter()
            .filter_map(|f| jobs_of.get(f))
            .flatten()
            .copied()
            .collect();
        let done: Vec<(usize, LayerAttn)> = batch_jobs
            .par_iter()
            .map(|&j| {
                let (qi, k) = jobs[j];
                let secs = of_file
                    .get(rows[qi][k].0.as_str())
                    .map_or(&[][..], Vec::as_slice);
                Ok((j, attend_layers(&queries[qi], secs, layers)?))
            })
            .collect::<candle::Result<_>>()?;
        for (j, f) in done {
            attn[j] = Some(f);
        }
        score_s += t.elapsed().as_secs_f64();
        if b % 25 == 0 {
            println!(
                "  attention: {} of {} files — read {read_s:.1}s, attended {score_s:.1}s",
                b * KEY_BATCH + batch.len(),
                files.len()
            );
        }
    }
    println!(
        "attention: {} sections of {} files at {layers} layers read in {read_s:.1}s, attended in {score_s:.1}s, {failed} unreadable",
        streams.len(),
        files.len()
    );

    // The layer sets read: each layer alone, then groups.
    let mut sets: Vec<(String, Vec<usize>)> = (0..layers)
        .map(|l| (format!("L{}", 4 * (first + l) + 3), vec![l]))
        .collect();
    if layers > 2 {
        sets.push(("top two".into(), vec![layers - 2, layers - 1]));
        sets.push(("upper half".into(), (layers / 2..layers).collect()));
        sets.push(("lower half".into(), (0..layers / 2).collect()));
        sets.push(("all layers".into(), (0..layers).collect()));
    }
    let aggs = [
        ("mean", Agg::Mean),
        ("top3", Agg::Top(3)),
        ("top1", Agg::Top(1)),
    ];
    let temps: Vec<(String, Option<usize>)> = TEMPS
        .iter()
        .enumerate()
        .map(|(i, t)| (format!("per-key t×{t}"), Some(i)))
        .chain([("hardest key".to_string(), None)])
        .collect();

    let mut w = fs::File::create(a.out).with_context(|| format!("creating {}", a.out.display()))?;
    writeln!(
        w,
        "pool,layers,reading,agg,alone_1,alone_5,alone_10,fused_1,fused_5,fused_10"
    )?;
    for pool in POOLS.into_iter().filter(|&p| p <= a.candidates) {
        let pools: Vec<Vec<usize>> = (0..questions.len())
            .map(|qi| {
                jobs.iter()
                    .enumerate()
                    .filter(|(j, &(q, k))| q == qi && rows[q][k].2 <= pool && attn[*j].is_some())
                    .map(|(j, _)| j)
                    .collect()
            })
            .collect();
        let base = |qi: usize, f: &dyn Fn(usize) -> f32| -> Vec<Candidate> {
            pools[qi]
                .iter()
                .map(|&j| {
                    let (q, k) = jobs[j];
                    Candidate {
                        answer: rows[q][k].3,
                        features: vec![
                            rows[q][k].1,
                            locks[j].peak,
                            locks[j].long_runs as f32,
                            f(j),
                        ],
                    }
                })
                .collect()
        };
        let baseline: Vec<Vec<Candidate>> =
            (0..questions.len()).map(|qi| base(qi, &|_| 0.0)).collect();
        let p1 = hit_rates(&baseline, &[0], &[1, 5, 10]);
        let locked = hit_rates(&baseline, &[0, 1, 2], &[1, 5, 10]);
        println!(
            "\npool {pool}: phase 1 {:.0}/{:.0}/{:.0}%, phase 1 + locks {:.0}/{:.0}/{:.0}%",
            100.0 * p1[0],
            100.0 * p1[1],
            100.0 * p1[2],
            100.0 * locked[0],
            100.0 * locked[1],
            100.0 * locked[2]
        );
        let mut results: Vec<(String, String, &str, Vec<f32>, Vec<f32>)> = Vec::new();
        for (sn, set) in &sets {
            for (tn, temp) in &temps {
                for (an, agg) in aggs {
                    let per: Vec<Vec<Candidate>> = (0..questions.len())
                        .map(|qi| {
                            let at: HashMap<usize, f32> = pools[qi]
                                .iter()
                                .map(|&j| {
                                    let f = attn[j].as_ref().expect("pooled jobs are attended");
                                    (j, aggregate(&f.token_values(set, *temp), agg))
                                })
                                .collect();
                            base(qi, &|j| at[&j])
                        })
                        .collect();
                    let alone = hit_rates(&per, &[3], &[1, 5, 10]);
                    let fused = hit_rates(&per, &[0, 1, 2, 3], &[1, 5, 10]);
                    writeln!(
                        w,
                        "{pool},{sn},{tn},{an},{},{},{},{},{},{}",
                        alone[0], alone[1], alone[2], fused[0], fused[1], fused[2]
                    )?;
                    results.push((sn.clone(), tn.clone(), an, alone, fused));
                }
            }
        }
        // Each layer alone at its best reading, then the overall leaders.
        let score = |v: &[f32]| v[1] + v[2];
        println!("  each layer alone, its best reading (alone 1/5/10 | + phase 1 + locks 1/5/10):");
        for (sn, _) in &sets {
            if let Some(best) = results
                .iter()
                .filter(|r| &r.0 == sn)
                .max_by(|x, y| score(&x.3).total_cmp(&score(&y.3)))
            {
                println!(
                    "    {sn:<18} {:<16} {:<5} {:>3.0} {:>3.0} {:>3.0}%  | {:>3.0} {:>3.0} {:>3.0}%",
                    best.1, best.2,
                    100.0 * best.3[0], 100.0 * best.3[1], 100.0 * best.3[2],
                    100.0 * best.4[0], 100.0 * best.4[1], 100.0 * best.4[2]
                );
            }
        }
        results.sort_by(|x, y| score(&y.4).total_cmp(&score(&x.4)));
        println!("  best fused with phase 1 + locks:");
        for r in results.iter().take(TOP_SHOWN) {
            println!(
                "    {:<18} {:<16} {:<5} alone {:>3.0} {:>3.0} {:>3.0}%  fused {:>3.0} {:>3.0} {:>3.0}%",
                r.0, r.1, r.2,
                100.0 * r.3[0], 100.0 * r.3[1], 100.0 * r.3[2],
                100.0 * r.4[0], 100.0 * r.4[1], 100.0 * r.4[2]
            );
        }
    }
    println!("wrote {}", a.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A selected layer is that layer's values alone, signed when asked**:
    /// two tokens of two layers, layer 1 cut out and signed (0 reads +1).
    #[test]
    fn a_selected_layer_is_its_values_signed_when_asked() {
        let q = ProbeQ {
            layers: 2,
            n_kv_head: 1,
            head_dim: 2,
            values: vec![1.0, 2.0, -3.0, 0.0, 5.0, 6.0, 0.5, -0.5],
        };
        let raw = select(&q, Some(1), false);
        assert_eq!(
            (raw.layers, raw.values.clone()),
            (1, vec![-3.0, 0.0, 0.5, -0.5])
        );
        assert_eq!(select(&q, Some(1), true).values, vec![-1.0, 1.0, 1.0, -1.0]);
        assert_eq!(select(&q, None, false), q);
    }

    /// **Each layer reads its own keys, and a file's value averages the
    /// heads.** One query token, `+1` on dim 40 at every layer-head; two
    /// layers of one key each, logit 16 / 16 = 1 at layer 0 head 0 and 0
    /// elsewhere. Layer 0 reads (1 + 0) / 2 by its hardest key; layer 1, 0;
    /// per key at ×1 over one token, (lse − ln 1) averaged: (1 + 0) / 2.
    #[test]
    fn each_layer_reads_its_own_keys() {
        let layers = 2;
        let q = ProbeQ {
            layers,
            n_kv_head: N_KV_HEAD,
            head_dim: HEAD_DIM,
            values: (0..layers * N_KV_HEAD * HEAD_DIM)
                .map(|i| if i % HEAD_DIM == 40 { 1.0 } else { 0.0 })
                .collect(),
        };
        let queries = LayerQueries::new(&q, 0, 1).unwrap();
        let mut k = vec![0f32; layers * N_KV_HEAD * HEAD_DIM];
        k[40] = 16.0;
        let keys = LayerKeys::new(&k, layers, 1).unwrap();
        let a = attend_layers(&queries, &[&keys], layers).unwrap();
        assert_eq!(a.token_values(&[0], None), vec![0.5]);
        assert_eq!(a.token_values(&[1], None), vec![0.0]);
        assert_eq!(a.token_values(&[0], Some(0)), vec![0.5]);
        assert_eq!(a.token_values(&[0, 1], None), vec![0.25]);
    }
}
