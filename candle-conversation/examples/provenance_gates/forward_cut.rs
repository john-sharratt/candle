//! Phase 3: forward attention over what phase 2 kept, filled into the
//! projection's budget (`docs/provenance_selection_v2.md` §8).
//!
//! Each question's raw Q attends to every stored key of the files phase 2
//! kept for it — a handful of files, so their keys are read from the log —
//! under every forward reading (`crate::readings`), the survivors the pool —
//! or under one chosen reading, computing only its layers and temperature.
//! Every section any question keeps is one task, read by every question that
//! keeps it in one pass, a file's sections merged after.
//! The keys are never decoded: each chunk's logits come from its stored codes
//! with the block's scale folded into the query (`cold_key_logits`,
//! `docs/provenance_selection_v2.md` §6.6).
//!
//! The survivors are taken in that order into a budget: a number of files, or
//! a number of tokens, each file costing its sections' tokens, a file too
//! large for what remains passed over for the next. The answer counts as
//! placed when one of its files is taken.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::time::Instant;

use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::{SigParams, SIG_LAYERS};
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::{cold_key_logits_into, ColdLogitScratch};
use rayon::prelude::*;

use crate::attention::{AttnAcc, FileAttn, Kind, HEAD_DIM, N_KV_HEAD, TEMPS};
use crate::captured::read_captured;
use crate::key_reads::{cold_view, read_signed_records, SectionStream};
use crate::queries::{layer_queries, raw_rows};
use crate::readings::{answer_rank, Reading, LAYER_SETS};
use crate::summary::Record;

/// One section's stored chunk records at every signed layer, each with its
/// tokens: `[layer]` of records in token order.
type SectionRecords = Vec<Vec<(ChunkPayload, u64)>>;

/// What phase 3 computes: the signed layers it reads and the temperatures
/// (indices into `TEMPS`) it sums at — every one for the full sweep, one
/// reading's alone when phase 3's reading is chosen.
pub struct Need {
    layers: Vec<usize>,
    temps: Vec<usize>,
}

impl Need {
    /// Every signed layer at every temperature.
    pub fn all() -> Self {
        Self {
            layers: (0..SIG_LAYERS).collect(),
            temps: (0..TEMPS.len()).collect(),
        }
    }

    /// What `r` reads: its layer-heads' signed layers, and its temperature
    /// unless it reads the hardest key alone.
    pub fn of(r: &Reading) -> Self {
        let layers: BTreeSet<usize> = LAYER_SETS[r.layers]
            .1
            .iter()
            .map(|lh| lh / N_KV_HEAD)
            .collect();
        Self {
            layers: layers.into_iter().collect(),
            temps: if r.kind == Kind::Max {
                Vec::new()
            } else {
                vec![r.temp]
            },
        }
    }
}

/// One section attended by every question that keeps it: each one's summary
/// with its (question, kept file) indices and the CPU seconds spent summing
/// its logits, and the CPU seconds of the logits all of them shared.
struct Attended {
    each: Vec<(usize, usize, FileAttn, f64)>,
    logits_s: f64,
}

/// The questions that keep one section: `(question, kept file)` indices, the
/// queries of each (`[signed layer]` of `[head][query][dim]`) and their
/// counts.
struct Readers<'q> {
    who: Vec<(usize, usize)>,
    queries: Vec<&'q [Vec<f32>]>,
    ns: Vec<usize>,
}

/// Every reader's raw Q against every stored key of one section, at what
/// `need` asks, from the stored codes: the readers' queries stacked into one
/// call a chunk, so each chunk's codes are decoded once for all of them, and
/// each chunk's logits folded into every reader's softmax while they are
/// still in cache.
fn attend_section(
    readers: &Readers<'_>,
    layers: &SectionRecords,
    need: &Need,
) -> anyhow::Result<Attended> {
    let total: usize = readers.ns.iter().sum();
    let tokens: usize = layers[need.layers[0]]
        .iter()
        .map(|(_, c)| *c as usize)
        .sum();
    let mut accs: Vec<AttnAcc> = readers
        .ns
        .iter()
        .map(|&n| {
            let mut acc = AttnAcc::at(n, need.temps.clone());
            acc.keys(tokens);
            acc
        })
        .collect();
    let mut summing = vec![0f64; accs.len()];
    let mut logits_s = 0f64;
    let mut scratch = ColdLogitScratch::default();
    let mut logits = Vec::new();
    for &l in &need.layers {
        // Every reader's queries at this layer, `[head][reader's query][dim]`.
        let mut stacked = Vec::with_capacity(N_KV_HEAD * total * HEAD_DIM);
        for h in 0..N_KV_HEAD {
            for (q, &n) in readers.queries.iter().zip(&readers.ns) {
                stacked.extend_from_slice(&q[l][h * n * HEAD_DIM..(h + 1) * n * HEAD_DIM]);
            }
        }
        for (p, count) in &layers[l] {
            let c = *count as usize;
            let t = Instant::now();
            logits.resize(N_KV_HEAD * total * c, 0.0);
            cold_key_logits_into(
                &cold_view(p, *count),
                N_KV_HEAD,
                HEAD_DIM,
                &stacked,
                total,
                &mut scratch,
                &mut logits,
            )?;
            logits_s += t.elapsed().as_secs_f64();
            let mut first = 0usize;
            for ((acc, &n), spent) in accs.iter_mut().zip(&readers.ns).zip(&mut summing) {
                let t = Instant::now();
                for h in 0..N_KV_HEAD {
                    for i in 0..n {
                        let row = (h * total + first + i) * c;
                        acc.add(l * N_KV_HEAD + h, i, &logits[row..row + c]);
                    }
                }
                *spent += t.elapsed().as_secs_f64();
                first += n;
            }
        }
    }
    Ok(Attended {
        each: readers
            .who
            .iter()
            .zip(accs)
            .zip(summing)
            .map(|((&(qi, fi), acc), s)| (qi, fi, acc.finish(), s))
            .collect(),
        logits_s,
    })
}

/// File budgets.
const FILE_BUDGETS: [usize; 4] = [1, 2, 3, 5];

/// Token budgets: a quarter, half and the whole of what the files range
/// leaves past the seed's half of its 114,688 tokens (`projection.yaml`).
const TOKEN_BUDGETS: [usize; 3] = [16_384, 32_768, 57_344];

/// Forward readings shown; the best by mean reciprocal rank.
const TOP_SHOWN: usize = 8;

/// Forward readings whose budgets are tabled.
const BUDGETS_SHOWN: usize = 3;

/// The files of `order` (indices into `tokens`, best first) a budget of
/// `files` files and `limit` tokens takes: in order, a file too large for what
/// remains passed over.
pub fn fill(order: &[usize], tokens: &[usize], files: usize, limit: usize) -> Vec<usize> {
    let mut taken = Vec::new();
    let mut used = 0usize;
    for &i in order {
        if taken.len() == files {
            break;
        }
        if used + tokens[i] <= limit {
            used += tokens[i];
            taken.push(i);
        }
    }
    taken
}

/// One question's phase-3 inputs: its raw Q (`[query][layer-head][dim]`, `n`
/// queries), its answers, and the files phase 2 kept for it.
pub struct Kept<'a> {
    pub id: String,
    pub rows: Vec<f32>,
    pub n: usize,
    pub answers: HashSet<String>,
    pub files: Vec<&'a str>,
}

/// The raw Q of `dir`'s capture of question `id`, `[query][layer-head][dim]`,
/// and its query count.
pub fn raw_queries(dir: &Path, id: &str, params: &SigParams) -> anyhow::Result<(Vec<f32>, usize)> {
    let (band, n) = read_captured(dir, id)?.ok_or_else(|| anyhow::anyhow!("{id}: not captured"))?;
    Ok((raw_rows(&band, params, 0..n)?, n))
}

pub fn run(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    params: &SigParams,
    sections: &[SectionStream],
    files: &BTreeMap<&str, Vec<usize>>,
    kept: &[Kept<'_>],
    chosen: Option<Reading>,
) -> anyhow::Result<()> {
    let need = chosen.as_ref().map(Need::of).unwrap_or_else(Need::all);
    // Every kept file's stored records at the layers needed, read once,
    // undecoded; a layer not needed is left empty.
    let t = Instant::now();
    let wanted: BTreeSet<&str> = kept.iter().flat_map(|k| k.files.iter().copied()).collect();
    let mut buf = Vec::new();
    let mut stored: BTreeMap<&str, Vec<SectionRecords>> = BTreeMap::new();
    let mut read = 0usize;
    for &path in &wanted {
        let mut file_records = Vec::new();
        for &si in &files[path] {
            let s = &sections[si];
            file_records.push(
                (0..SIG_LAYERS)
                    .map(|l| {
                        if need.layers.contains(&l) {
                            read_signed_records(sp, sub, s, params, l, &mut buf)
                        } else {
                            Ok(Vec::new())
                        }
                    })
                    .collect::<anyhow::Result<SectionRecords>>()?,
            );
            read += s.tokens;
        }
        stored.insert(path, file_records);
    }
    let file_tokens = |p: &str| {
        files[p]
            .iter()
            .map(|&si| sections[si].tokens)
            .sum::<usize>()
    };
    println!(
        "\nphase 3: {} kept files' stored keys, {read} tokens, read in {:.1}s",
        wanted.len(),
        t.elapsed().as_secs_f64()
    );

    // Every section any question keeps, one task each, read by every
    // question that keeps it in one pass from the stored codes; a file's
    // sections merged after.
    let t = Instant::now();
    let queries: Vec<Vec<Vec<f32>>> = kept
        .iter()
        .map(|k| {
            (0..SIG_LAYERS)
                .map(|l| layer_queries(&k.rows, k.n, l))
                .collect()
        })
        .collect();
    let mut by_section: BTreeMap<(&str, usize), Readers<'_>> = BTreeMap::new();
    for (qi, k) in kept.iter().enumerate() {
        for (fi, &p) in k.files.iter().enumerate() {
            for si in 0..stored[p].len() {
                let r = by_section.entry((p, si)).or_insert_with(|| Readers {
                    who: Vec::new(),
                    queries: Vec::new(),
                    ns: Vec::new(),
                });
                r.who.push((qi, fi));
                r.queries.push(&queries[qi]);
                r.ns.push(k.n);
            }
        }
    }
    let items: Vec<(&(&str, usize), &Readers<'_>)> = by_section.iter().collect();
    let done: Vec<Attended> = items
        .par_iter()
        .map(|((p, si), readers)| attend_section(readers, &stored[p][*si], &need))
        .collect::<anyhow::Result<_>>()?;
    let wall = t.elapsed().as_secs_f64();
    let mut attn: Vec<Vec<FileAttn>> = kept
        .iter()
        .map(|k| k.files.iter().map(|_| FileAttn::empty(k.n)).collect())
        .collect();
    let mut summing = vec![0f64; kept.len()];
    let mut logits_s = 0f64;
    for d in &done {
        logits_s += d.logits_s;
        for (qi, fi, a, s) in &d.each {
            attn[*qi][*fi].merge(a);
            summing[*qi] += s;
        }
    }
    let pairs: usize = items.iter().map(|(_, r)| r.who.len()).sum();
    println!(
        "phase 3: {} sections ({pairs} question-section pairs) attended in {wall:.1}s wall, \
         {:.1}s CPU on logits, {:.1}s on summing them; {} layers at {} temperatures; \
         kept files a question {:.1}, their tokens {:.0}",
        items.len(),
        logits_s,
        summing.iter().sum::<f64>(),
        need.layers.len(),
        need.temps.len(),
        kept.iter().map(|k| k.files.len()).sum::<usize>() as f64 / kept.len().max(1) as f64,
        kept.iter()
            .flat_map(|k| k.files.iter().map(|p| file_tokens(p)))
            .sum::<usize>() as f64
            / kept.len().max(1) as f64
    );
    println!("  question   queries   kept tokens   summing CPU s");
    for (k, s) in kept.iter().zip(&summing) {
        println!(
            "  {:<9} {:>8} {:>13} {:>15.2}",
            k.id,
            k.n,
            k.files.iter().map(|p| file_tokens(p)).sum::<usize>(),
            s
        );
    }

    // Every forward reading, or the one chosen: the answer's rank among the
    // kept, and what each budget places.
    struct Outcome {
        reading: Reading,
        ranks: Vec<usize>,
        /// `[budget]`: answers placed, files placed summed, tokens summed.
        by_files: Vec<(usize, usize, usize)>,
        by_tokens: Vec<(usize, usize, usize)>,
    }
    let readings = chosen.map(|r| vec![r]).unwrap_or_else(Reading::all);
    let outcomes: Vec<Outcome> = readings
        .into_iter()
        .map(|r| {
            let mut ranks = Vec::with_capacity(kept.len());
            let mut by_files = vec![(0, 0, 0); FILE_BUDGETS.len()];
            let mut by_tokens = vec![(0, 0, 0); TOKEN_BUDGETS.len()];
            for (k, a) in kept.iter().zip(&attn) {
                let is_answer: Vec<bool> = k.files.iter().map(|p| k.answers.contains(*p)).collect();
                let tokens: Vec<usize> = k.files.iter().map(|p| file_tokens(p)).collect();
                if k.files.is_empty() {
                    ranks.push(usize::MAX);
                    continue;
                }
                let pool: Vec<&FileAttn> = a.iter().collect();
                let scores = r.scores(&pool);
                ranks.push(answer_rank(&scores, &is_answer).unwrap_or(usize::MAX));
                let mut order: Vec<usize> = (0..scores.len()).collect();
                order.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
                let tally = |out: &mut (usize, usize, usize), taken: Vec<usize>| {
                    if taken.iter().any(|&i| is_answer[i]) {
                        out.0 += 1;
                    }
                    out.1 += taken.len();
                    out.2 += taken.iter().map(|&i| tokens[i]).sum::<usize>();
                };
                for (bi, &n) in FILE_BUDGETS.iter().enumerate() {
                    tally(&mut by_files[bi], fill(&order, &tokens, n, usize::MAX));
                }
                for (bi, &limit) in TOKEN_BUDGETS.iter().enumerate() {
                    tally(&mut by_tokens[bi], fill(&order, &tokens, usize::MAX, limit));
                }
            }
            Outcome {
                reading: r,
                ranks,
                by_files,
                by_tokens,
            }
        })
        .collect();

    let mut order: Vec<(Record, &Outcome)> =
        outcomes.iter().map(|o| (Record::of(&o.ranks), o)).collect();
    order.sort_by(|a, b| b.0.mrr.total_cmp(&a.0.mrr));
    println!("\nphase 3, forward attention over the kept files, the best readings by MRR:");
    println!("  top1 top2 top3   MRR   reading   (ranks e01.., 0 = not kept)");
    for (_, o) in order.iter().take(TOP_SHOWN) {
        let within = |n: usize| o.ranks.iter().filter(|&&r| r <= n).count();
        println!(
            "  {:>4} {:>4} {:>4}  {:.3}  {}   {:?}",
            within(1),
            within(2),
            within(3),
            Record::of(&o.ranks).mrr,
            o.reading.name(),
            o.ranks
                .iter()
                .map(|&r| if r == usize::MAX { 0 } else { r })
                .collect::<Vec<_>>()
        );
    }
    let n_q = kept.len().max(1) as f64;
    for (_, o) in order.iter().take(BUDGETS_SHOWN) {
        println!("\nbudgets under {}:", o.reading.name());
        println!("  budget          answers placed   files placed a question   tokens a question");
        for (bi, &n) in FILE_BUDGETS.iter().enumerate() {
            let (a, f, t) = o.by_files[bi];
            println!(
                "  {n:>2} files         {a:>2} of {}            {:>5.1}                {:>8.0}",
                kept.len(),
                f as f64 / n_q,
                t as f64 / n_q
            );
        }
        for (bi, &limit) in TOKEN_BUDGETS.iter().enumerate() {
            let (a, f, t) = o.by_tokens[bi];
            println!(
                "  {:>6} tokens    {a:>2} of {}            {:>5.1}                {:>8.0}",
                limit,
                kept.len(),
                f as f64 / n_q,
                t as f64 / n_q
            );
        }
    }
    // Each question under the best reading: the order phase 3 puts its kept
    // files in, each with its tokens, and which token budgets place the answer.
    if let Some((_, best)) = order.first() {
        println!(
            "\neach question under {}, its kept files best first (* the answer):",
            best.reading.name()
        );
        for (k, a) in kept.iter().zip(&attn) {
            let answer_tokens: Vec<String> = k
                .answers
                .iter()
                .filter(|a| files.contains_key(a.as_str()))
                .map(|a| format!("{a} ({} tokens)", file_tokens(a)))
                .collect();
            if k.files.is_empty() {
                println!(
                    "  {}: nothing kept; answer {}",
                    k.id,
                    answer_tokens.join(", ")
                );
                continue;
            }
            let pool: Vec<&FileAttn> = a.iter().collect();
            let scores = best.reading.scores(&pool);
            let mut ord: Vec<usize> = (0..scores.len()).collect();
            ord.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
            let tokens: Vec<usize> = k.files.iter().map(|p| file_tokens(p)).collect();
            let placed: Vec<String> = TOKEN_BUDGETS
                .iter()
                .map(|&limit| {
                    let taken = fill(&ord, &tokens, usize::MAX, limit);
                    let hit = taken.iter().any(|&i| k.answers.contains(k.files[i]));
                    format!("{}K {}", limit / 1024, if hit { "yes" } else { "no" })
                })
                .collect();
            let shown: Vec<String> = ord
                .iter()
                .take(5)
                .map(|&i| {
                    let mark = if k.answers.contains(k.files[i]) {
                        "*"
                    } else {
                        ""
                    };
                    format!("{mark}{} ({})", k.files[i], tokens[i])
                })
                .collect();
            println!(
                "  {}: placed at {}; {}",
                k.id,
                placed.join(", "),
                shown.join(", ")
            );
            if !k.files.iter().any(|p| k.answers.contains(*p)) {
                println!("      the answer was cut: {}", answer_tokens.join(", "));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A budget takes files in order, passing over one too large for what
    /// remains**: files of 10, 55, 20 and 30 tokens, best first, into 60
    /// tokens take the 10, pass the 55, take the 20 and the 30.
    #[test]
    fn a_budget_passes_over_a_file_too_large() {
        let tokens = [10, 55, 20, 30];
        assert_eq!(fill(&[0, 1, 2, 3], &tokens, usize::MAX, 60), vec![0, 2, 3]);
        assert_eq!(fill(&[0, 1, 2, 3], &tokens, 2, usize::MAX), vec![0, 1]);
        assert_eq!(fill(&[1, 0], &tokens, usize::MAX, 40), vec![0]);
        assert!(fill(&[], &tokens, 3, 100).is_empty());
    }
}
