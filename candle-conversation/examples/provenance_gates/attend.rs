//! Real attention over the knowledge base, on version-2 captures
//! (`docs/results/provenance_attention_2026-12-02.md`, `docs/provenance_selection_v2.md`
//! §6).
//!
//! Each captured question's window — its question tokens — attends to every
//! token of every section of every file the knowledge base holds, at the three
//! signed layers, from the keys the log holds ([`crate::key_reads`]). It
//! attends twice: with its raw Q, and with its own version-2 signature rebuilt
//! as Q ([`crate::queries`]), so the two can be set side by side. The keys are
//! read once for every question. Each file keeps its own log-sum-exps, so
//! every reading ([`crate::readings`]) is evaluated after the one pass, over
//! the whole knowledge base as the pool.
//!
//! The report gives, per question and query, where its answer ranks under
//! each reading — the best readings first, with the files above the answer
//! under the best — and writes every reading's rank to a CSV.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::three_phase::attn::Attn;
use candle_conversation::provenance::SigParams;
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attention::{attend, Keys, Queries, HEAD_DIM, LH};
use crate::battery::{kb_path, read_questions, BatteryQuestion};
use crate::captured::{read_captured, read_captured_sigs};
use crate::key_reads::{read_signed_keys, section_streams, SectionStream};
use crate::queries::{raw_rows, signature_rows};
use crate::readings::{answer_rank, Reading};
use crate::summary::Record;

/// Files whose keys are held at once.
const KEY_BATCH: usize = 32;
/// Readings shown a question and query; every one is in the CSV.
const TOP_SHOWN: usize = 12;
/// Files shown above the answer under the best reading.
const ABOVE_SHOWN: usize = 8;

/// The two queries a question attends with.
const QUERIES: [&str; 2] = ["raw Q", "signature Q"];

/// One question's queries, as they attend.
struct Probe {
    question: BatteryQuestion,
    queries: [Queries; 2],
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    out_csv: &Path,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let probes = read_probes(captured, questions_file, &params)?;
    anyhow::ensure!(
        !probes.is_empty(),
        "no question of {} is captured",
        questions_file.display()
    );
    println!(
        "{} question(s) captured; signed layers L0=L{}, L1=L{}, L2=L{} (KV {}, {}, {})",
        probes.len(),
        params.layers[0],
        params.layers[1],
        params.layers[2],
        params.capture[0],
        params.capture[1],
        params.capture[2]
    );

    let t = Instant::now();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let sections = section_streams(&sub, None);
    let mut files: BTreeMap<String, Vec<SectionStream>> = BTreeMap::new();
    for s in sections {
        files.entry(s.path.clone()).or_default().push(s);
    }
    println!(
        "opened {} read-only in {:.1}s: {} files of {} sections",
        workspace.display(),
        t.elapsed().as_secs_f64(),
        files.len(),
        files.values().map(Vec::len).sum::<usize>()
    );

    // `[file][question][query]`.
    let t = Instant::now();
    let paths: Vec<&String> = files.keys().collect();
    let mut attn: Vec<Vec<[Attn; 2]>> = Vec::with_capacity(paths.len());
    let mut buf = Vec::new();
    let mut keys_read = 0usize;
    for batch in paths.chunks(KEY_BATCH) {
        let mut held: Vec<Vec<Keys>> = Vec::with_capacity(batch.len());
        for path in batch {
            let mut file_keys = Vec::new();
            for s in &files[*path] {
                let k = read_signed_keys(&mut sp, &sub, s, &params, &mut buf)?;
                file_keys.push(Keys::new(&k, s.tokens)?);
                keys_read += s.tokens;
            }
            held.push(file_keys);
        }
        let done: Vec<Vec<[Attn; 2]>> = held
            .par_iter()
            .map(|file_keys| {
                let refs: Vec<&Keys> = file_keys.iter().collect();
                probes
                    .iter()
                    .map(|p| Ok([attend(&p.queries[0], &refs)?, attend(&p.queries[1], &refs)?]))
                    .collect::<candle::Result<Vec<_>>>()
            })
            .collect::<candle::Result<_>>()?;
        attn.extend(done);
        print!(
            "\r  attended {} of {} files, {keys_read} keys, {:.0}s",
            attn.len(),
            paths.len(),
            t.elapsed().as_secs_f64()
        );
        std::io::stdout().flush().ok();
    }
    println!();

    let readings = Reading::all();
    // `[query][reading]`: the answer's rank on each question.
    let mut ranks: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); readings.len()]; QUERIES.len()];
    let mut csv = String::from("question,query,reading,answer_rank,top_file\n");
    for (qi, probe) in probes.iter().enumerate() {
        let answers: HashSet<String> = probe.question.files.iter().map(|f| kb_path(f)).collect();
        let is_answer: Vec<bool> = paths.iter().map(|p| answers.contains(p.as_str())).collect();
        if !is_answer.iter().any(|&a| a) {
            println!(
                "\n{}: none of its answer files ({}) is in the knowledge base",
                probe.question.id,
                probe.question.files.join(", ")
            );
            continue;
        }
        for (vi, query) in QUERIES.iter().enumerate() {
            let pool: Vec<&Attn> = attn.iter().map(|f| &f[qi][vi]).collect();
            let mut ranked: Vec<(usize, Reading, Vec<f32>)> = readings
                .iter()
                .map(|r| {
                    let scores = r.scores(&pool);
                    let rank = answer_rank(&scores, &is_answer).expect("an answer is in the pool");
                    (rank, *r, scores)
                })
                .collect();
            for (ri, (rank, r, scores)) in ranked.iter().enumerate() {
                ranks[vi][ri].push(*rank);
                let top = argmax(scores).map_or("", |i| paths[i].as_str());
                csv.push_str(&format!(
                    "{},{query},{},{rank},{top}\n",
                    probe.question.id,
                    r.name()
                ));
            }
            ranked.sort_by_key(|(rank, _, _)| *rank);
            println!(
                "\n{} — {query}, {} files: the answer's rank under the best readings",
                probe.question.id,
                paths.len()
            );
            for (rank, r, _) in ranked.iter().take(TOP_SHOWN) {
                println!("  {rank:>4}  {}", r.name());
            }
            let (_, best, scores) = &ranked[0];
            println!("  under {}:", best.name());
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            for &i in order.iter().take(ABOVE_SHOWN) {
                let mark = if is_answer[i] { "*" } else { " " };
                println!("    {mark} {:>10.4}  {}", scores[i], paths[i]);
            }
        }
    }
    for (vi, query) in QUERIES.iter().enumerate() {
        let mut records: Vec<(Record, &Reading)> = readings
            .iter()
            .zip(&ranks[vi])
            .filter(|(_, r)| !r.is_empty())
            .map(|(reading, r)| (Record::of(r), reading))
            .collect();
        let Some(questions) = ranks[vi].first().map(Vec::len) else {
            continue;
        };
        records.sort_by(|a, b| b.0.mrr.total_cmp(&a.0.mrr));
        println!(
            "\n{query} over {questions} question(s), the best readings by mean reciprocal rank:"
        );
        println!("  top1 top5 top10   MRR   reading");
        for (rec, reading) in records.iter().take(TOP_SHOWN) {
            println!(
                "  {:>4} {:>4} {:>5}  {:.3}  {}",
                rec.top1,
                rec.top5,
                rec.top10,
                rec.mrr,
                reading.name()
            );
        }
    }
    fs::write(out_csv, csv).with_context(|| format!("writing {}", out_csv.display()))?;
    println!("\nevery reading's rank: {}", out_csv.display());
    Ok(())
}

/// The captured questions of `questions_file`, each with its two queries over
/// its question tokens.
fn read_probes(
    captured: &Path,
    questions_file: &Path,
    params: &SigParams,
) -> anyhow::Result<Vec<Probe>> {
    let mut probes = Vec::new();
    for question in read_questions(&[questions_file], usize::MAX)? {
        let Some((band, n)) = read_captured(captured, &question.id)? else {
            continue;
        };
        let Some(records) = read_captured_sigs(captured, &question.id)? else {
            anyhow::bail!("{}: the capture holds no signatures", question.id);
        };
        anyhow::ensure!(
            records.len() >= n,
            "{}: {} signatures for a question of {n} tokens",
            question.id,
            records.len()
        );
        let raw = raw_rows(&band, params, 0..n)?;
        let sig = signature_rows(&records[..n], params);
        debug_assert_eq!(raw.len(), n * LH * HEAD_DIM);
        probes.push(Probe {
            question,
            queries: [Queries::new(&raw, n)?, Queries::new(&sig, n)?],
        });
    }
    Ok(probes)
}

/// The index of `v`'s largest value.
fn argmax(v: &[f32]) -> Option<usize> {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]))
}
