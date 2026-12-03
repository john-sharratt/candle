//! Phase 3: forward attention over what phase 2 kept, filled into the
//! projection's budget (`docs/provenance_selection_v2.md` §8).
//!
//! Each question's raw Q attends to every stored key of the files phase 2
//! kept for it — a handful of files, so their keys are read from the log —
//! under every forward reading (`crate::readings`), the survivors the pool —
//! or under one chosen reading, computing only its layers and temperature.
//! Every section any question keeps is one task, read by every question that
//! keeps it in one pass (`three_phase::forward::attend_section`, the daemon's
//! own phase 3), a file's sections merged after.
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
use candle_conversation::provenance::three_phase::attn::{Attn, TEMPS};
use candle_conversation::provenance::three_phase::formulas::fill;
use candle_conversation::provenance::three_phase::forward::{attend_section, Reader};
use candle_conversation::provenance::three_phase::readings::Kind;
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attention::{HEAD_DIM, LH, N_KV_HEAD};
use crate::captured::read_captured;
use crate::key_reads::{read_signed_records, SectionStream};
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

/// File budgets.
const FILE_BUDGETS: [usize; 4] = [1, 2, 3, 5];

/// Token budgets: a quarter, half and the whole of what the files range
/// leaves past the seed's half of its 114,688 tokens (`projection.yaml`).
const TOKEN_BUDGETS: [usize; 3] = [16_384, 32_768, 57_344];

/// Forward readings shown; the best by mean reciprocal rank.
const TOP_SHOWN: usize = 8;

/// Forward readings whose budgets are tabled.
const BUDGETS_SHOWN: usize = 3;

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
    // Each section's readers: `(question, kept file)`.
    let mut by_section: BTreeMap<(&str, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (qi, k) in kept.iter().enumerate() {
        for (fi, &p) in k.files.iter().enumerate() {
            for si in 0..stored[p].len() {
                by_section.entry((p, si)).or_default().push((qi, fi));
            }
        }
    }
    let items: Vec<(&(&str, usize), &Vec<(usize, usize)>)> = by_section.iter().collect();
    let done: Vec<Vec<Attn>> = items
        .par_iter()
        .map(|((p, si), who)| {
            let records = &stored[p][*si];
            let tokens: usize = records[need.layers[0]]
                .iter()
                .map(|(_, c)| *c as usize)
                .sum();
            let readers: Vec<Reader<'_>> = who
                .iter()
                .map(|&(qi, _)| Reader {
                    queries: &queries[qi],
                    n: kept[qi].n,
                })
                .collect();
            Ok(attend_section(
                &readers,
                records,
                tokens,
                N_KV_HEAD,
                HEAD_DIM,
                &need.temps,
            )?)
        })
        .collect::<anyhow::Result<_>>()?;
    let wall = t.elapsed().as_secs_f64();
    let mut attn: Vec<Vec<Attn>> = kept
        .iter()
        .map(|k| k.files.iter().map(|_| Attn::empty(k.n, LH)).collect())
        .collect();
    for ((_, who), each) in items.iter().zip(&done) {
        for (&(qi, fi), a) in who.iter().zip(each) {
            attn[qi][fi].merge(a);
        }
    }
    let pairs: usize = items.iter().map(|(_, w)| w.len()).sum();
    println!(
        "phase 3: {} sections ({pairs} question-section pairs) attended in {wall:.1}s wall; \
         {} layers at {} temperatures; kept files a question {:.1}, their tokens {:.0}",
        items.len(),
        need.layers.len(),
        need.temps.len(),
        kept.iter().map(|k| k.files.len()).sum::<usize>() as f64 / kept.len().max(1) as f64,
        kept.iter()
            .flat_map(|k| k.files.iter().map(|p| file_tokens(p)))
            .sum::<usize>() as f64
            / kept.len().max(1) as f64
    );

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
                let pool: Vec<&Attn> = a.iter().collect();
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
            let pool: Vec<&Attn> = a.iter().collect();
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
