//! Whether stored queries and stored keys meet at all: each sampled section's
//! own query signs attended over a pool of sections, its own among them.
//!
//! A token's query, in the forward that produced it, attended over its own
//! context. Its stored sign bits and the section's stored keys are taken from
//! the same layers, heads and dims, so if they are read in the same space a
//! section's own queries draw far more attention to its own keys than to any
//! other section's — position aside, since both are read un-rotated. If the
//! own section ranks among the others at chance, the reading of the query or
//! of the key is wrong, and no ranking built on them means anything.
//!
//! Each section is read three ways: its attention mass in the pool, its mass
//! per key (`lse − ln T`, free of its length) and its hardest key.

use std::collections::BTreeMap;

use candle::{Device, Tensor};
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::{decode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attention::{attend, masses, FileAttn, Keys, Queries, Reading, LH};
use crate::battery_common::{section_path, seeded};
use crate::key_reads::{layout, read_keys, read_layer_keys, SectionStream};
use crate::qk_score::{readable, signs, HEAD_DIM, N_KV_HEAD};

/// Query tokens taken from each section, from its middle.
const QUERIES: usize = 32;
/// Least tokens a sampled section holds.
const MIN_TOKENS: usize = 256;

/// Group `g` head `h`'s signs of `sig`, ±1 a dim.
fn group_signs(sig: &WideQSig, g: usize, h: usize) -> Vec<f32> {
    let per_head = HEAD_DIM / 64;
    let base = (g * N_KV_HEAD + h) * per_head;
    (0..HEAD_DIM)
        .map(|d| {
            if (sig.words[base + d / 64] >> (d % 64)) & 1 == 1 {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

/// `x`'s 1-based rank among `all`, highest first.
pub fn rank_of(x: f32, all: &[f32]) -> usize {
    1 + all.iter().filter(|&&v| v > x).count()
}

pub fn run(
    sub: &Substrate,
    sp: &mut SubstratePersistence,
    n: usize,
    seed: u64,
) -> anyhow::Result<()> {
    // Sampled sections with their signatures.
    let mut all: Vec<(SectionStream, Vec<WideQSig>)> = Vec::new();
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
        if sigs.len() < MIN_TOKENS || !sigs.iter().all(readable) {
            continue;
        }
        all.push((
            SectionStream {
                path: section_path(&d.debug_name).to_string(),
                stream: sid,
                tokens: sigs.len(),
            },
            sigs,
        ));
    }
    all.sort_by_key(|(s, _)| seeded(seed, s.stream.0));
    all.truncate(n);
    println!("{} sections sampled", all.len());
    let mut layers: BTreeMap<usize, usize> = BTreeMap::new();
    for (s, _) in &all {
        *layers.entry(layout(sub, s)?.1).or_default() += 1;
    }
    println!("KV layers per section stream: {layers:?}");

    let mut buf = Vec::new();
    let mut keys: Vec<Keys> = Vec::new();
    let mut queries: Vec<Queries> = Vec::new();
    for (s, sigs) in &all {
        let (k, t) = read_keys(sp, sub, s, &mut buf)?;
        keys.push(Keys::new(&k, t)?);
        let mid = sigs.len() / 2 - QUERIES / 2;
        let rows: Vec<f32> = sigs[mid..mid + QUERIES].iter().flat_map(signs).collect();
        debug_assert_eq!(rows.len(), QUERIES * LH * HEAD_DIM);
        queries.push(Queries::new(&rows, QUERIES)?);
    }

    // Which layer each signature group's queries belong to: every group
    // against every KV layer, by the own section's median rank.
    let total = layout(sub, &all[0].0)?.1;
    let mut by_layer: Vec<Vec<Tensor>> = Vec::with_capacity(all.len());
    for (s, _) in &all {
        let (k, t) = read_layer_keys(sp, sub, s, 0..total, &mut buf)?;
        let per: Vec<Tensor> = (0..total * N_KV_HEAD)
            .map(|lh| {
                Tensor::from_slice(
                    &k[lh * t * HEAD_DIM..(lh + 1) * t * HEAD_DIM],
                    (t, HEAD_DIM),
                    &Device::Cpu,
                )?
                .t()
            })
            .collect::<candle::Result<_>>()?;
        by_layer.push(per);
    }
    println!(
        "own section's median rank of {} by group × KV layer (per-key mass / hardest key):",
        all.len()
    );
    for g in 0..3 {
        let mut line = format!("  group {g}:");
        for layer in 0..total {
            let (mut per_key, mut hardest) = (Vec::new(), Vec::new());
            for (i, (_, sigs)) in all.iter().enumerate() {
                let mid = sigs.len() / 2 - QUERIES / 2;
                let scores: Vec<(f32, f32)> = by_layer
                    .iter()
                    .map(|keys| {
                        let mut lse = 0f32;
                        let mut max = 0f32;
                        for h in 0..N_KV_HEAD {
                            let rows: Vec<f32> = sigs[mid..mid + QUERIES]
                                .iter()
                                .flat_map(|s| group_signs(s, g, h))
                                .collect();
                            let q = Tensor::from_vec(rows, (QUERIES, HEAD_DIM), &Device::Cpu)?;
                            let logits: Vec<Vec<f32>> =
                                (q.matmul(&keys[layer * N_KV_HEAD + h])? / 16.0)?.to_vec2()?;
                            for row in &logits {
                                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                let s: f32 = row.iter().map(|x| (x - m).exp()).sum();
                                lse += m + s.ln() - (row.len() as f32).ln();
                                max += m;
                            }
                        }
                        Ok((lse, max))
                    })
                    .collect::<candle::Result<_>>()?;
                let a: Vec<f32> = scores.iter().map(|s| s.0).collect();
                let b: Vec<f32> = scores.iter().map(|s| s.1).collect();
                per_key.push(rank_of(a[i], &a));
                hardest.push(rank_of(b[i], &b));
            }
            per_key.sort_unstable();
            hardest.sort_unstable();
            line += &format!(
                " L{layer} {}/{}",
                per_key[per_key.len() / 2],
                hardest[hardest.len() / 2]
            );
        }
        println!("{line}");
    }
    drop(by_layer);

    // Every section's queries against every section's keys.
    let attn: Vec<Vec<FileAttn>> = queries
        .par_iter()
        .map(|q| {
            keys.iter()
                .map(|k| attend(q, &[k]))
                .collect::<candle::Result<_>>()
        })
        .collect::<candle::Result<_>>()?;
    let both: &'static [usize] = &[0, 1, 2, 3];
    for (name, dims) in [("all dims", 0), ("nope", 1)] {
        let (mut mass_ranks, mut per_key_ranks, mut max_ranks) =
            (Vec::new(), Vec::new(), Vec::new());
        for (i, row) in attn.iter().enumerate() {
            let pool: Vec<&FileAttn> = row.iter().collect();
            let r = Reading {
                dims,
                temp: 0,
                lhs: both,
            };
            let m = masses(&pool, r);
            mass_ranks.push(rank_of(m[i], &m));
            let per_key: Vec<f32> = row.iter().map(|f| f.per_key(r)).collect();
            per_key_ranks.push(rank_of(per_key[i], &per_key));
            let max: Vec<f32> = row
                .iter()
                .map(|f| {
                    let mut s = 0f32;
                    for lh in 0..LH {
                        for t in 0..f.n {
                            s += f.max_at(dims, lh, t);
                        }
                    }
                    s / (f.n * LH) as f32
                })
                .collect();
            max_ranks.push(rank_of(max[i], &max));
        }
        for (reading, ranks) in [
            ("mass", &mut mass_ranks),
            ("mass per key", &mut per_key_ranks),
            ("hardest key", &mut max_ranks),
        ] {
            ranks.sort_unstable();
            let first = ranks.iter().filter(|&&r| r == 1).count();
            println!(
                "{name:<9} {reading:<13} own section first {first} of {}; median rank {} of {} (chance {})",
                ranks.len(),
                ranks[ranks.len() / 2],
                ranks.len(),
                ranks.len() / 2
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A rank counts what stands strictly above**, ties sharing the better.
    #[test]
    fn a_rank_counts_what_stands_above() {
        assert_eq!(rank_of(0.5, &[0.1, 0.5, 0.9, 0.5]), 2);
        assert_eq!(rank_of(1.0, &[1.0]), 1);
    }
}
