//! Reverse attention (`docs/provenance_selection_v2.md` §6): the content
//! attends to the question.
//!
//! Every section's stored version-2 signatures, rebuilt as Q
//! ([`crate::queries::signature_rows`]), are the queries; each captured
//! question's raw K at the signed layers are the keys. Nothing is read from the
//! log but the signatures the gallery holds.
//!
//! For content token `t` and question key `j` at layer-head `lh`, the logit is
//! `x = q_t · k_j / √d`. A section's density at key `j` is §6.3's
//! `D(j) = (lse_t(T·x) − ln |T_s|) / T`, at each temperature `T`, and its
//! limit, the hardest content token's `max_t x`. A section's reading at a
//! layer-head is its question keys' densities made one — the mean of the best
//! three, as §6.4 has it, or the mean, or the best — and a file takes its best
//! section. Each layer-head's file readings are standardised across the pool
//! or left raw, then averaged over the layer set read.
//!
//! Every question's keys sit side by side in one matrix, so a section costs one
//! matmul a layer-head for all of them.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::{Device, Tensor};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::{decode_history, SigParams};
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use candle_conversation::provenance::three_phase::attn::TEMPS;
use candle_conversation::provenance::three_phase::readings::{aggregate, standardise_tokens, Agg};

use crate::attention::{HEAD_DIM, LH};
use crate::battery::{kb_path, read_questions, BatteryQuestion};
use crate::captured::{read_captured, read_captured_k};
use crate::key_reads::section_streams;
use crate::queries::{raw_rows, signature_rows};
use crate::readings::{answer_rank, LAYER_SETS};
use crate::summary::Record;

/// Readings shown a query; every one is in the CSV.
const TOP_SHOWN: usize = 12;

/// How a section's densities over a question's keys become one.
pub(crate) const KEY_AGGS: [(&str, Agg); 3] = [
    ("top3", Agg::Top(3)),
    ("mean", Agg::Mean),
    ("top1", Agg::Top(1)),
];

/// A section's densities against every question key, per layer-head: for
/// each temperature, `[temp][lh][key]`; the hardest token's logit, `[lh][key]`.
pub(crate) struct SectionDensity {
    lse: Vec<f32>,
    max: Vec<f32>,
}

/// One reading of the reverse score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Reading {
    /// `Some(temperature index)`, or `None` for the hardest token.
    pub(crate) temp: Option<usize>,
    pub(crate) agg: usize,
    pub(crate) z: bool,
    pub(crate) layers: usize,
}

impl Reading {
    pub(crate) fn all() -> Vec<Reading> {
        let mut out = Vec::new();
        for temp in (0..TEMPS.len()).map(Some).chain([None]) {
            for agg in 0..KEY_AGGS.len() {
                for z in [true, false] {
                    for layers in 0..LAYER_SETS.len() {
                        out.push(Reading {
                            temp,
                            agg,
                            z,
                            layers,
                        });
                    }
                }
            }
        }
        out
    }

    pub(crate) fn name(&self) -> String {
        let density = match self.temp {
            Some(t) => format!("lse x{}", TEMPS[t]),
            None => "max".to_string(),
        };
        format!(
            "{density} {} {}{}",
            KEY_AGGS[self.agg].0,
            if self.z { "z " } else { "" },
            LAYER_SETS[self.layers].0
        )
    }
}

/// A section's `D(j)` for key `j` of `n_keys` at layer-head `lh` under `temp`.
pub(crate) fn density(
    d: &SectionDensity,
    temp: Option<usize>,
    lh: usize,
    j: usize,
    n_keys: usize,
) -> f32 {
    match temp {
        Some(t) => d.lse[(t * LH + lh) * n_keys + j],
        None => d.max[lh * n_keys + j],
    }
}

/// `rows` (`[token][lh][dim]`) against `keys` (`[lh]` of `[dim][key]`), each
/// key's log-sum-exps over the tokens at every temperature, less `ln T_s`,
/// over the temperature; and each key's hardest token.
pub(crate) fn section_density(
    rows: &[f32],
    tokens: usize,
    keys: &[Tensor],
) -> candle::Result<SectionDensity> {
    let n_keys = keys[0].dim(1)?;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let ln_t = (tokens.max(1) as f32).ln();
    let mut lse = vec![f32::NEG_INFINITY; TEMPS.len() * LH * n_keys];
    let mut max = vec![f32::NEG_INFINITY; LH * n_keys];
    for (lh, k) in keys.iter().enumerate() {
        let mut q = Vec::with_capacity(tokens * HEAD_DIM);
        for t in 0..tokens {
            let at = (t * LH + lh) * HEAD_DIM;
            q.extend_from_slice(&rows[at..at + HEAD_DIM]);
        }
        let q = Tensor::from_vec(q, (tokens, HEAD_DIM), &Device::Cpu)?;
        // `[key][token]`: one row a key.
        let logits: Vec<Vec<f32>> = q.matmul(k)?.t()?.to_vec2()?;
        for (j, row) in logits.iter().enumerate() {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
            max[lh * n_keys + j] = m;
            for (ti, &temp) in TEMPS.iter().enumerate() {
                let s = scale * temp;
                let top = m * temp;
                let sum: f32 = row.iter().map(|&x| (x * s - top).exp()).sum();
                lse[(ti * LH + lh) * n_keys + j] = (top + sum.ln() - ln_t) / temp;
            }
        }
    }
    Ok(SectionDensity { lse, max })
}

/// A captured question's keys: its question tokens' raw K at the signed layers.
pub(crate) struct QuestionKeys {
    pub(crate) question: BatteryQuestion,
    /// Where its keys start among every question's, and how many.
    pub(crate) at: usize,
    pub(crate) n: usize,
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    out_csv: &Path,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let (questions, keys) = read_keys(captured, questions_file, &params)?;
    anyhow::ensure!(!questions.is_empty(), "no question is captured with K");
    let n_keys = questions.iter().map(|q| q.n).sum::<usize>();
    println!(
        "{} question(s), {n_keys} question keys; signed layers L15, L43, L47",
        questions.len()
    );

    let t = Instant::now();
    let mut sub = Substrate::new();
    SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let sections = section_streams(&sub, None);
    // Every section's records, decoded from the substrate's memory.
    let mut records = Vec::with_capacity(sections.len());
    for s in &sections {
        let e = sub
            .stream_of(s.stream)
            .with_context(|| format!("{}: no stream", s.path))?;
        let bytes = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .with_context(|| format!("{}: no signatures", s.path))?;
        let recs =
            decode_history(&params, &bytes).map_err(|e| anyhow::anyhow!("{}: {e:?}", s.path))?;
        records.push(recs);
    }
    let tokens: usize = records.iter().map(Vec::len).sum();
    println!(
        "opened {} read-only and decoded {} sections' signatures, {tokens} tokens, in {:.1}s",
        workspace.display(),
        sections.len(),
        t.elapsed().as_secs_f64()
    );

    let t = Instant::now();
    let densities: Vec<SectionDensity> = records
        .par_iter()
        .map(|recs| {
            let rows = signature_rows(recs, &params);
            section_density(&rows, recs.len(), &keys)
        })
        .collect::<candle::Result<_>>()?;
    println!(
        "attended {tokens} content tokens to {n_keys} question keys in {:.1}s",
        t.elapsed().as_secs_f64()
    );

    // Each file's sections, by index.
    let mut files: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, s) in sections.iter().enumerate() {
        files.entry(s.path.as_str()).or_default().push(i);
    }
    let paths: Vec<&str> = files.keys().copied().collect();

    let readings = Reading::all();
    let mut ranks: Vec<Vec<usize>> = vec![Vec::new(); readings.len()];
    let mut csv = String::from("question,reading,answer_rank,top_file\n");
    for q in &questions {
        let answers: HashSet<String> = q.question.files.iter().map(|f| kb_path(f)).collect();
        let is_answer: Vec<bool> = paths.iter().map(|p| answers.contains(*p)).collect();
        if !is_answer.iter().any(|&a| a) {
            println!(
                "{}: none of its answer files is in the knowledge base",
                q.question.id
            );
            continue;
        }
        for (ri, r) in readings.iter().enumerate() {
            // `[lh][file]`: each file's best section's reading.
            let mut per_lh: Vec<Vec<f32>> = (0..LH)
                .map(|lh| {
                    paths
                        .iter()
                        .map(|p| {
                            files[p]
                                .iter()
                                .map(|&si| {
                                    let d = &densities[si];
                                    let v: Vec<f32> = (q.at..q.at + q.n)
                                        .map(|j| density(d, r.temp, lh, j, n_keys))
                                        .collect();
                                    aggregate(&v, KEY_AGGS[r.agg].1)
                                })
                                .fold(f32::NEG_INFINITY, f32::max)
                        })
                        .collect()
                })
                .collect();
            if r.z {
                // Each layer-head standardised across the files: transposed
                // so each layer-head is one "token" of `standardise_tokens`.
                let mut by_file: Vec<Vec<f32>> = (0..paths.len())
                    .map(|f| per_lh.iter().map(|v| v[f]).collect())
                    .collect();
                standardise_tokens(&mut by_file);
                for (lh, v) in per_lh.iter_mut().enumerate() {
                    for (f, x) in v.iter_mut().enumerate() {
                        *x = by_file[f][lh];
                    }
                }
            }
            let lhs = LAYER_SETS[r.layers].1;
            let scores: Vec<f32> = (0..paths.len())
                .map(|f| lhs.iter().map(|&lh| per_lh[lh][f]).sum::<f32>() / lhs.len() as f32)
                .collect();
            let rank = answer_rank(&scores, &is_answer).expect("an answer is in the pool");
            ranks[ri].push(rank);
            let top = (0..scores.len())
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .map_or("", |i| paths[i]);
            csv.push_str(&format!("{},{},{rank},{top}\n", q.question.id, r.name()));
        }
    }

    let mut records: Vec<(Record, &Reading, &Vec<usize>)> = readings
        .iter()
        .zip(&ranks)
        .filter(|(_, r)| !r.is_empty())
        .map(|(reading, r)| (Record::of(r), reading, r))
        .collect();
    records.sort_by(|a, b| b.0.mrr.total_cmp(&a.0.mrr));
    println!(
        "\nreverse attention over {} question(s) and {} files, the best readings by mean reciprocal rank:",
        records.first().map_or(0, |r| r.2.len()),
        paths.len()
    );
    println!("  top1 top5 top10   MRR   reading   (ranks e01..)");
    for (rec, reading, r) in records.iter().take(TOP_SHOWN) {
        println!(
            "  {:>4} {:>4} {:>5}  {:.3}  {}   {:?}",
            rec.top1,
            rec.top5,
            rec.top10,
            rec.mrr,
            reading.name(),
            r
        );
    }
    fs::write(out_csv, csv).with_context(|| format!("writing {}", out_csv.display()))?;
    println!("\nevery reading's rank: {}", out_csv.display());
    Ok(())
}

/// The captured questions of `questions_file` with K, and every question's
/// keys side by side, `[lh]` of `[dim][key]`.
pub(crate) fn read_keys(
    captured: &Path,
    questions_file: &Path,
    params: &SigParams,
) -> anyhow::Result<(Vec<QuestionKeys>, Vec<Tensor>)> {
    let mut questions = Vec::new();
    let mut rows: Vec<f32> = Vec::new();
    for question in read_questions(&[questions_file], usize::MAX)? {
        let Some((_, n)) = read_captured(captured, &question.id)? else {
            continue;
        };
        let Some(k) = read_captured_k(captured, &question.id)? else {
            anyhow::bail!("{}: the capture holds no K", question.id);
        };
        let at = rows.len() / (LH * HEAD_DIM);
        rows.extend(raw_rows(&k, params, 0..n)?);
        questions.push(QuestionKeys { question, at, n });
    }
    let total = rows.len() / (LH * HEAD_DIM);
    let keys = (0..LH)
        .map(|lh| {
            let mut col = Vec::with_capacity(total * HEAD_DIM);
            for j in 0..total {
                let at = (j * LH + lh) * HEAD_DIM;
                col.extend_from_slice(&rows[at..at + HEAD_DIM]);
            }
            Tensor::from_vec(col, (total, HEAD_DIM), &Device::Cpu)?
                .t()?
                .contiguous()
        })
        .collect::<candle::Result<_>>()?;
    Ok((questions, keys))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer-head's rows, the others zero: `[token][lh][dim]`.
    fn rows(tokens: &[(usize, usize, f32)], n: usize) -> Vec<f32> {
        let mut r = vec![0f32; n * LH * HEAD_DIM];
        for &(t, d, x) in tokens {
            r[t * LH * HEAD_DIM + d] = x;
        }
        r
    }

    /// One key, `+1` on dim `d` of every layer-head.
    fn key(d: usize) -> Vec<Tensor> {
        (0..LH)
            .map(|_| {
                let mut k = vec![0f32; HEAD_DIM];
                k[d] = 1.0;
                Tensor::from_vec(k, (HEAD_DIM, 1), &Device::Cpu).unwrap()
            })
            .collect()
    }

    /// **A section's density is its tokens' log-sum-exp less `ln T`, over the
    /// temperature, and its max the hardest token.** Two tokens, logits 16/16
    /// = 1 and 0 on layer-head 0: at ×1 the density is ln(e + 1) − ln 2, the
    /// max 1.
    #[test]
    fn a_sections_density_is_its_length_free_lse() {
        let d = section_density(&rows(&[(0, 40, 16.0)], 2), 2, &key(40)).unwrap();
        let want = 1.0 + (1.0 + (-1f32).exp()).ln() - 2f32.ln();
        assert_eq!(density(&d, Some(0), 0, 0, 1), want);
        assert_eq!(density(&d, None, 0, 0, 1), 1.0);
    }

    /// **The density is free of length**: a section of one matching token
    /// and one of the same token twice read alike at every temperature.
    #[test]
    fn the_density_is_free_of_length() {
        let one = section_density(&rows(&[(0, 7, 16.0)], 1), 1, &key(7)).unwrap();
        let two = section_density(&rows(&[(0, 7, 16.0), (1, 7, 16.0)], 2), 2, &key(7)).unwrap();
        for t in 0..TEMPS.len() {
            let (a, b) = (
                density(&one, Some(t), 0, 0, 1),
                density(&two, Some(t), 0, 0, 1),
            );
            assert!((a - b).abs() < 1e-6, "x{}: {a} against {b}", TEMPS[t]);
        }
    }

    /// **Every reading is listed once**: five temperatures and the max × three
    /// key aggregates × standardised or raw × five layer sets.
    #[test]
    fn every_reverse_reading_is_listed_once() {
        let all = Reading::all();
        assert_eq!(all.len(), (TEMPS.len() + 1) * 3 * 2 * LAYER_SETS.len());
        assert_eq!(all[0].name(), "lse x1 top3 z all");
    }
}
