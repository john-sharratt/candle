//! Phase 3 on keys requantized (`docs/provenance_selection_v2.md` §6.6): how
//! far the stored K at the late signed layers can be compressed before
//! forward attention stops placing the answer.
//!
//! The candidate files are a selection-probe dump's — what production's cut
//! kept for each question — and the queries each question's raw Q from a
//! capture directory, so every format is scored on the same files and the same
//! queries. Each kept section's stored K at L43 and L47 is decoded to floats
//! (`decode_cold_keys`), then each (token, head) row of 256 dims is quantized
//! to the format and back. The formats run from ggml's Q8_0 down to Q2_K, then
//! one bit a value: its sign, times the mean magnitude of each 32 to 256 values,
//! or its sign alone. "stored" is the keys as the substrate holds them.
//!
//! For each format, phase 3 is read per key at ×1 to ×16, on L43, L47 and
//! both, the question's tokens averaged: where the answer ranks among the kept
//! files, and whether the 57,344-token budget places it.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::quantized::{GgmlDType, QTensor};
use candle::{Device, Tensor};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::three_phase::attn::{Attn, AttnAcc};
use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::dump::Dump;
use candle_conversation::provenance::three_phase::formulas::{best_first, fill, BUDGET};
use candle_conversation::provenance::three_phase::forward::cold_view;
use candle_conversation::provenance::three_phase::place::{file_tokens, place};
use candle_conversation::provenance::three_phase::readings::Kind;
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::decode_cold_keys;
use rayon::prelude::*;

use crate::attention::{HEAD_DIM, LH, N_KV_HEAD};
use crate::forward_cut::raw_queries;
use crate::key_reads::{read_signed_records, section_streams};
use crate::queries::layer_queries;
use crate::readings::{answer_rank, Reading};
use crate::summary::Record;

/// The signed layers read: L43 and L47.
const LAYERS: [usize; 2] = [1, 2];
/// Temperatures read, as indices: ×1 to ×16.
const TEMPS_READ: [usize; 5] = [0, 1, 2, 3, 4];

/// A key format: the stored keys as they are, a ggml type, one bit a value
/// with a scale (f16) over `group` values, or one bit a value alone.
#[derive(Debug, Clone, Copy)]
enum Format {
    Stored,
    Ggml(GgmlDType, &'static str, f32),
    Sign(usize),
    Bare,
}

impl Format {
    fn name(&self) -> String {
        match self {
            Self::Stored => "stored".into(),
            Self::Ggml(_, n, _) => (*n).into(),
            Self::Sign(g) => format!("sign/{g}"),
            Self::Bare => "sign".into(),
        }
    }

    /// Bits a value, its scales included.
    fn bits(&self) -> String {
        match self {
            Self::Stored => "mixed".into(),
            Self::Ggml(_, _, b) => format!("{b:.2}"),
            Self::Sign(g) => format!("{:.2}", 1.0 + 16.0 / *g as f32),
            Self::Bare => "1.00".into(),
        }
    }
}

const FORMATS: [Format; 11] = [
    Format::Stored,
    Format::Ggml(GgmlDType::Q8_0, "Q8_0", 8.5),
    Format::Ggml(GgmlDType::Q4_0, "Q4_0", 4.5),
    Format::Ggml(GgmlDType::Q4_K, "Q4_K", 4.5),
    Format::Ggml(GgmlDType::Q3_K, "Q3_K", 3.4375),
    Format::Ggml(GgmlDType::Q2_K, "Q2_K", 2.625),
    Format::Sign(32),
    Format::Sign(64),
    Format::Sign(128),
    Format::Sign(256),
    Format::Bare,
];

/// `rows` (`[row][256]`) through `format` and back.
fn requantize(rows: &[f32], format: Format) -> anyhow::Result<Vec<f32>> {
    Ok(match format {
        Format::Stored => rows.to_vec(),
        Format::Ggml(dtype, _, _) => {
            let t = Tensor::from_slice(rows, (rows.len() / HEAD_DIM, HEAD_DIM), &Device::Cpu)?;
            QTensor::quantize(&t, dtype)?
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1()?
        }
        Format::Sign(g) => rows
            .chunks(g)
            .flat_map(|c| {
                let s = c.iter().map(|x| x.abs()).sum::<f32>() / c.len() as f32;
                c.iter().map(move |&x| if x >= 0.0 { s } else { -s })
            })
            .collect(),
        Format::Bare => rows
            .iter()
            .map(|&x| if x >= 0.0 { 1.0 } else { -1.0 })
            .collect(),
    })
}

pub fn run(dump_path: &Path, captured: &Path, workspace: &Path) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let bytes = fs::read(dump_path).with_context(|| format!("reading {}", dump_path.display()))?;
    let dump = Dump::decode(&bytes)?;
    let production = Dials::production();
    let placements: Vec<_> = dump
        .questions
        .iter()
        .map(|q| place(&dump, q, &production))
        .collect();
    let all_tokens = file_tokens(&dump);
    let kept_paths: HashSet<String> = placements
        .iter()
        .flat_map(|p| p.kept.iter().map(|&f| dump.files[f as usize].clone()))
        .collect();

    let t = Instant::now();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let sections = section_streams(&sub, Some(&kept_paths));
    // Each kept section's K at the layers read, `[layer]` of `[head][token][dim]`.
    let mut buf = Vec::new();
    let mut keys: Vec<(String, usize, Vec<Vec<f32>>)> = Vec::with_capacity(sections.len());
    for s in &sections {
        let per_layer = LAYERS
            .iter()
            .map(|&l| -> anyhow::Result<Vec<f32>> {
                let records = read_signed_records(&mut sp, &sub, s, &params, l, &mut buf)?;
                let mut k = vec![0f32; N_KV_HEAD * s.tokens * HEAD_DIM];
                let mut at = 0usize;
                for (p, n) in &records {
                    let n = *n as usize;
                    let d = decode_cold_keys(&cold_view(p, n as u64), N_KV_HEAD, HEAD_DIM)?;
                    for h in 0..N_KV_HEAD {
                        let dst = (h * s.tokens + at) * HEAD_DIM;
                        k[dst..dst + n * HEAD_DIM]
                            .copy_from_slice(&d[h * n * HEAD_DIM..(h + 1) * n * HEAD_DIM]);
                    }
                    at += n;
                }
                Ok(k)
            })
            .collect::<anyhow::Result<_>>()?;
        keys.push((s.path.clone(), s.tokens, per_layer));
    }
    println!(
        "{} kept sections, {} tokens, keys read and decoded in {:.1}s",
        keys.len(),
        keys.iter().map(|k| k.1).sum::<usize>(),
        t.elapsed().as_secs_f64()
    );

    // Each question's queries at the layers read, `[head][query][dim]`.
    let queries: Vec<(Vec<Vec<f32>>, usize)> = dump
        .questions
        .iter()
        .map(|q| {
            let (rows, n) = raw_queries(captured, &q.id, &params)?;
            Ok(((0..3).map(|l| layer_queries(&rows, n, l)).collect(), n))
        })
        .collect::<anyhow::Result<_>>()?;
    // Each kept file's questions.
    let mut readers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (qi, p) in placements.iter().enumerate() {
        for &f in &p.kept {
            readers
                .entry(dump.files[f as usize].as_str())
                .or_default()
                .push(qi);
        }
    }

    println!("\n  format   bits   layers  temp  top1   MRR   placed in {BUDGET}   ranks");
    for format in FORMATS {
        let t = Instant::now();
        // Each (question, file) summary under this format.
        let done: Vec<Vec<(usize, &str, Attn)>> = keys
            .par_iter()
            .map(|(path, tokens, per_layer)| -> anyhow::Result<_> {
                let quant: Vec<Vec<f32>> = per_layer
                    .iter()
                    .map(|k| requantize(k, format))
                    .collect::<anyhow::Result<_>>()?;
                let mut out = Vec::new();
                for &qi in readers.get(path.as_str()).into_iter().flatten() {
                    let (q, n) = &queries[qi];
                    let mut acc = AttnAcc::new(*n, LH, HEAD_DIM, TEMPS_READ.to_vec());
                    acc.keys(*tokens);
                    for (li, &l) in LAYERS.iter().enumerate() {
                        for h in 0..N_KV_HEAD {
                            let qh = Tensor::from_slice(
                                &q[l][h * n * HEAD_DIM..(h + 1) * n * HEAD_DIM],
                                (*n, HEAD_DIM),
                                &Device::Cpu,
                            )?;
                            let kh = Tensor::from_slice(
                                &quant[li][h * tokens * HEAD_DIM..(h + 1) * tokens * HEAD_DIM],
                                (*tokens, HEAD_DIM),
                                &Device::Cpu,
                            )?;
                            let logits: Vec<Vec<f32>> = qh.matmul(&kh.t()?)?.to_vec2()?;
                            for (i, row) in logits.iter().enumerate() {
                                acc.add(l * N_KV_HEAD + h, i, row);
                            }
                        }
                    }
                    out.push((qi, path.as_str(), acc.finish()));
                }
                Ok(out)
            })
            .collect::<anyhow::Result<_>>()?;
        let mut files: BTreeMap<(usize, &str), Attn> = BTreeMap::new();
        for (qi, path, a) in done.into_iter().flatten() {
            files
                .entry((qi, path))
                .and_modify(|m| m.merge(&a))
                .or_insert(a);
        }
        for layers in [2usize, 3, 4] {
            for &temp in &TEMPS_READ {
                let r = Reading {
                    kind: Kind::PerKey,
                    temp,
                    layers,
                    agg: 0,
                    z: false,
                };
                let mut ranks = Vec::new();
                let mut placed = 0usize;
                for ((q, p), qi) in dump.questions.iter().zip(&placements).zip(0..) {
                    if p.kept.is_empty() {
                        ranks.push(usize::MAX);
                        continue;
                    }
                    let answers: HashSet<&str> = q.answers.iter().map(String::as_str).collect();
                    let names: Vec<&str> = p
                        .kept
                        .iter()
                        .map(|&f| dump.files[f as usize].as_str())
                        .collect();
                    let pool: Vec<&Attn> = names.iter().map(|n| &files[&(qi, *n)]).collect();
                    let scores = r.scores(&pool);
                    let is_answer: Vec<bool> = names.iter().map(|n| answers.contains(n)).collect();
                    ranks.push(answer_rank(&scores, &is_answer).unwrap_or(usize::MAX));
                    let toks: Vec<usize> = p.kept.iter().map(|&f| all_tokens[f as usize]).collect();
                    let taken = fill(&best_first(&scores), &toks, usize::MAX, BUDGET);
                    placed += taken.iter().any(|&i| is_answer[i]) as usize;
                }
                let rec = Record::of(&ranks);
                println!(
                    "  {:<7} {:>5}   {:<6}  x{:<3}  {:>3}  {:.3}  {:>2} of {}           {:?}",
                    format.name(),
                    format.bits(),
                    ["", "", "L43", "L47", "both"][layers],
                    [1, 2, 4, 8, 16][temp],
                    rec.top1,
                    rec.mrr,
                    placed,
                    dump.questions.len(),
                    ranks
                        .iter()
                        .map(|&r| if r == usize::MAX { 0 } else { r })
                        .collect::<Vec<_>>()
                );
            }
        }
        println!("  ({} in {:.1}s)", format.name(), t.elapsed().as_secs_f64());
    }
    Ok(())
}
