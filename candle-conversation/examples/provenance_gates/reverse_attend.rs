//! Attention the other way: the content's queries against the question's
//! keys, over every file of the knowledge base.
//!
//! Forward attention reads a file by what the question looks for in it, and
//! needs every file's keys from the log. Reversed, a file is read by what its
//! own tokens look for in the question: each content token's stored
//! `sign(Q)` — a signature's groups 1 and 2, each one layer unfolded (L43,
//! L47) — against the question's captured keys at the same layers. The
//! content side is the signatures already held, so no key is read from disk,
//! and the question's side is a few dozen keys.
//!
//! Per content token and (layer, KV head), its logit against each question
//! key is `sign(q)·k / √d`; the token keeps its best question key, averaged
//! over the four (layer, head) pairs. The question's keys are taken three
//! ways, since a few keys of very large norm (sink-like chat framing) would
//! otherwise draw every content token:
//! - **raw**: as captured;
//! - **unit**: each key scaled to unit norm;
//! - **z**: each question key's logits standardised by their mean and spread
//!   over a sample of the corpus, so a key every token meets counts for
//!   nothing.
//!
//! A file is its tokens' values aggregated — mean, or the mean of its best 3,
//! 10 or 32 tokens — and is judged as phase 1 and phase 2
//! ([`crate::whole_kind`]).

use std::path::Path;
use std::time::Instant;

use candle::{Device, Tensor};
use candle_conversation::provenance::{ProbeBand, WideQSig};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attend::{read_captured, read_captured_k};
use crate::attention::{aggregate, Agg};
use crate::battery_common::seeded;
use crate::battery_sample::read_questions;
use crate::qk_score::{HEAD_DIM, N_KV_HEAD};
use crate::remote_gallery::Daemon;
use crate::rerank::sections_of;
use crate::whole_kind::{evaluate, prepare};

/// The signature groups read, each with the KV layer it is the `sign(Q)` of.
const GROUPS: [(usize, usize); 2] = [(1, 10), (2, 11)];
/// Layer-head pairs: the groups × KV heads.
const LH: usize = GROUPS.len() * N_KV_HEAD;
/// Key forms: raw, unit, z.
const KEY_FORMS: [&str; 3] = ["raw K", "unit K", "z K"];
/// How a file's content tokens become one value.
const AGGS: [(&str, Agg); 4] = [
    ("mean", Agg::Mean),
    ("top 3", Agg::Top(3)),
    ("top 10", Agg::Top(10)),
    ("top 32", Agg::Top(32)),
];
/// Files sampled for the z form's per-key statistics.
const Z_SAMPLE: usize = 300;

/// A section's content `sign(Q)` at layer-head `lh`, `[token][dim]` ±1.
fn content_signs(sigs: &[WideQSig], lh: usize) -> Vec<f32> {
    let (g, _) = GROUPS[lh / N_KV_HEAD];
    let h = lh % N_KV_HEAD;
    let per_head = HEAD_DIM / 64;
    let base = (g * N_KV_HEAD + h) * per_head;
    sigs.iter()
        .flat_map(|s| {
            (0..HEAD_DIM).map(move |d| {
                if (s.words[base + d / 64] >> (d % 64)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                }
            })
        })
        .collect()
}

/// One question's keys at layer-head `lh`: its question window's tokens,
/// `[token][dim]`.
fn question_keys(k: &ProbeBand, question: usize, lh: usize) -> Vec<f32> {
    let (_, layer) = GROUPS[lh / N_KV_HEAD];
    let h = lh % N_KV_HEAD;
    let w = k.width();
    (0..question)
        .flat_map(|t| {
            let at = t * w + (layer * N_KV_HEAD + h) * HEAD_DIM;
            k.values[at..at + HEAD_DIM].iter().copied()
        })
        .collect()
}

/// Each row of `rows` (`[row][dim]`) scaled to unit norm; a zero row stays.
pub fn unit_rows(rows: &[f32], dim: usize) -> Vec<f32> {
    rows.chunks_exact(dim)
        .flat_map(|r| {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter().map(move |&x| if n > 0.0 { x / n } else { 0.0 })
        })
        .collect()
}

/// The questions' stacked keys at one layer-head, in one key form, as a
/// `[dim][Σ keys]` tensor for the product.
fn stacked(keys: &[Vec<f32>], unit: bool) -> candle::Result<Tensor> {
    let rows: Vec<f32> = keys
        .iter()
        .flat_map(|k| {
            if unit {
                unit_rows(k, HEAD_DIM)
            } else {
                k.clone()
            }
        })
        .collect();
    let n = rows.len() / HEAD_DIM;
    Tensor::from_vec(rows, (n, HEAD_DIM), &Device::Cpu)?.t()
}

/// A file's per-question, per-content-token values in each key form,
/// averaged over the layer-heads: `[form][question][content token]`.
fn file_values(
    sections: &[Vec<WideQSig>],
    keys: &[[Tensor; 2]],
    spans: &[(usize, usize)],
    z: &[(Vec<f32>, Vec<f32>)],
) -> candle::Result<Vec<Vec<Vec<f32>>>> {
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let tokens: usize = sections.iter().map(Vec::len).sum();
    let mut out = vec![vec![vec![0f32; tokens]; spans.len()]; KEY_FORMS.len()];
    for (lh, [raw, unit]) in keys.iter().enumerate() {
        let mut at = 0usize;
        for sigs in sections {
            let t = sigs.len();
            if t == 0 {
                continue;
            }
            let s = Tensor::from_vec(content_signs(sigs, lh), (t, HEAD_DIM), &Device::Cpu)?;
            let lr: Vec<Vec<f32>> = s.matmul(raw)?.to_vec2()?;
            let lu: Vec<Vec<f32>> = s.matmul(unit)?.to_vec2()?;
            let (mu, sd) = &z[lh];
            for j in 0..t {
                for (qi, &(o, n)) in spans.iter().enumerate() {
                    let r = &lr[j][o..o + n];
                    let u = &lu[j][o..o + n];
                    let best_raw = r.iter().copied().fold(f32::MIN, f32::max) * scale;
                    let best_unit = u.iter().copied().fold(f32::MIN, f32::max);
                    let best_z = r
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| (x - mu[o + i]) / sd[o + i].max(1e-6))
                        .fold(f32::MIN, f32::max);
                    out[0][qi][at + j] += best_raw / LH as f32;
                    out[1][qi][at + j] += best_unit / LH as f32;
                    out[2][qi][at + j] += best_z / LH as f32;
                }
            }
            at += t;
        }
    }
    Ok(out)
}

/// Each stacked key's raw logit mean and spread over `sample`'s content
/// tokens, at every layer-head: `[lh](mean, sd)` over `Σ keys`.
fn key_stats(
    sample: &[&Vec<Vec<WideQSig>>],
    keys: &[[Tensor; 2]],
    total: usize,
) -> candle::Result<Vec<(Vec<f32>, Vec<f32>)>> {
    keys.iter()
        .enumerate()
        .map(|(lh, [raw, _])| {
            let (mut sum, mut sq, mut n) = (vec![0f64; total], vec![0f64; total], 0f64);
            for file in sample {
                for sigs in file.iter() {
                    if sigs.is_empty() {
                        continue;
                    }
                    let s = Tensor::from_vec(
                        content_signs(sigs, lh),
                        (sigs.len(), HEAD_DIM),
                        &Device::Cpu,
                    )?;
                    for row in s.matmul(raw)?.to_vec2::<f32>()? {
                        for (i, x) in row.into_iter().enumerate() {
                            sum[i] += x as f64;
                            sq[i] += (x as f64) * (x as f64);
                        }
                        n += 1.0;
                    }
                }
            }
            let n = n.max(1.0);
            let mu: Vec<f32> = sum.iter().map(|s| (s / n) as f32).collect();
            let sd: Vec<f32> = sum
                .iter()
                .zip(&sq)
                .map(|(s, q)| ((q / n - (s / n).powi(2)).max(0.0)).sqrt() as f32)
                .collect();
            Ok((mu, sd))
        })
        .collect()
}

pub struct ReverseAttend<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub captured: &'a Path,
    pub seed: u64,
    pub sub: &'a Substrate,
    pub daemon: &'a Daemon,
}

pub fn run(a: ReverseAttend) -> anyhow::Result<()> {
    // The questions with a capture that holds K.
    let mut questions = Vec::new();
    let mut per_q: Vec<Vec<Vec<f32>>> = Vec::new(); // [question][lh] keys
    for q in read_questions(a.batteries, a.limit)? {
        let (Some((_, question)), Some(k)) = (
            read_captured(a.captured, &q.id)?,
            read_captured_k(a.captured, &q.id)?,
        ) else {
            continue;
        };
        per_q.push((0..LH).map(|lh| question_keys(&k, question, lh)).collect());
        questions.push(q);
    }
    anyhow::ensure!(
        !questions.is_empty(),
        "no captured K in {}",
        a.captured.display()
    );
    println!(
        "{} questions: content sign(Q) at L43, L47 against the question's keys",
        questions.len()
    );
    let spans: Vec<(usize, usize)> = {
        let mut o = 0;
        per_q
            .iter()
            .map(|lhs| {
                let n = lhs[0].len() / HEAD_DIM;
                let s = (o, n);
                o += n;
                s
            })
            .collect()
    };
    let total: usize = spans.iter().map(|s| s.1).sum();
    let keys: Vec<[Tensor; 2]> = (0..LH)
        .map(|lh| {
            let k: Vec<Vec<f32>> = per_q.iter().map(|q| q[lh].clone()).collect();
            Ok([stacked(&k, false)?, stacked(&k, true)?])
        })
        .collect::<candle::Result<_>>()?;

    let wk = prepare(a.daemon, questions)?;
    let t = Instant::now();
    let paths = wk.all.iter().cloned().collect();
    let sections = sections_of(a.sub, &paths);
    println!(
        "{} files' signatures in {:.1}s",
        sections.len(),
        t.elapsed().as_secs_f64()
    );
    let empty = Vec::new();
    let files: Vec<&Vec<Vec<WideQSig>>> = wk
        .all
        .iter()
        .map(|p| sections.get(p).unwrap_or(&empty))
        .collect();

    // The z form's per-key statistics, from a seeded sample of files.
    let t = Instant::now();
    let mut order: Vec<usize> = (0..files.len()).collect();
    order.sort_by_key(|&f| seeded(a.seed, f as u64));
    let sample: Vec<&Vec<Vec<WideQSig>>> = order.iter().take(Z_SAMPLE).map(|&f| files[f]).collect();
    let z = key_stats(&sample, &keys, total)?;
    println!(
        "key statistics over {} files in {:.1}s",
        sample.len(),
        t.elapsed().as_secs_f64()
    );

    // Every file's readings.
    let t = Instant::now();
    let names: Vec<String> = KEY_FORMS
        .iter()
        .flat_map(|f| AGGS.iter().map(move |(a, _)| format!("reverse {f}, {a}")))
        .collect();
    let per_file: Vec<Vec<Vec<f32>>> = files
        .par_iter()
        .map(|secs| -> candle::Result<Vec<Vec<f32>>> {
            // `[question][reading]`
            let v = file_values(secs, &keys, &spans, &z)?;
            Ok((0..spans.len())
                .map(|qi| {
                    (0..KEY_FORMS.len())
                        .flat_map(|form| {
                            let tokens = &v[form][qi];
                            AGGS.iter().map(move |(_, agg)| {
                                if tokens.is_empty() {
                                    f32::MIN
                                } else {
                                    aggregate(tokens, *agg)
                                }
                            })
                        })
                        .collect()
                })
                .collect())
        })
        .collect::<candle::Result<_>>()?;
    println!(
        "{} files read in reverse in {:.1}s",
        files.len(),
        t.elapsed().as_secs_f64()
    );
    // `values[qi][f][r]`.
    let values: Vec<Vec<Vec<f32>>> = (0..spans.len())
        .map(|qi| per_file.iter().map(|f| f[qi].clone()).collect())
        .collect();
    evaluate(&wk, a.sub, &names, &values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Signature groups a signature holds.
    const SIG_GROUPS: usize = 3;

    /// **A content token's signs are its signature's bits at the read group
    /// and head**, ±1, and unit rows have unit norm.
    #[test]
    fn content_signs_read_the_group_and_head() {
        let per_head = HEAD_DIM / 64;
        let mut words = vec![0u64; SIG_GROUPS * N_KV_HEAD * per_head];
        // Group 2 head 1, dim 3 set.
        words[(2 * N_KV_HEAD + 1) * per_head] = 1 << 3;
        let sig = WideQSig {
            n_heads: (SIG_GROUPS * N_KV_HEAD) as u16,
            words,
        };
        let s = content_signs(&[sig.clone()], 3);
        assert_eq!(s[3], 1.0);
        assert_eq!(s.iter().filter(|&&x| x == 1.0).count(), 1);
        assert!(content_signs(&[sig], 0).iter().all(|&x| x == -1.0));
        assert_eq!(
            unit_rows(&[3.0, 4.0, 0.0, 0.0], 2),
            vec![0.6, 0.8, 0.0, 0.0]
        );
    }
}
