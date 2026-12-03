//! Phase 3: forward attention over what phase 2 kept, filled into the
//! projection's budget (`docs/provenance_selection_v2.md` §8).
//!
//! Each question's raw Q attends to every stored key of the files phase 2
//! kept for it — a handful of files, so their keys are read from the log —
//! under every forward reading (`crate::readings`), the survivors the pool.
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
use candle_nn::kv_cache::cold_key_logits;
use rayon::prelude::*;

use crate::attention::{AttnAcc, FileAttn, HEAD_DIM, N_KV_HEAD};
use crate::captured::read_captured;
use crate::key_reads::{cold_view, read_signed_records, SectionStream};
use crate::queries::{layer_queries, raw_rows};
use crate::readings::{answer_rank, Reading};
use crate::summary::Record;

/// One section's stored chunk records at every signed layer, each with its
/// tokens: `[layer]` of records in token order.
type SectionRecords = Vec<Vec<(ChunkPayload, u64)>>;

/// The raw Q `rows` (`[query][layer-head][dim]`, `n` queries) against every
/// stored key of a file's `sections`, from the stored codes.
fn attend_stored(rows: &[f32], n: usize, sections: &[&SectionRecords]) -> anyhow::Result<FileAttn> {
    let mut acc = AttnAcc::new(n);
    let queries: Vec<Vec<f32>> = (0..SIG_LAYERS).map(|l| layer_queries(rows, n, l)).collect();
    for layers in sections {
        let tokens: usize = layers[0].iter().map(|(_, c)| *c as usize).sum();
        acc.keys(tokens);
        // A section's logits at a layer, `[head][query][token]`, its chunks
        // laid end to end, then folded in a row at a time.
        let mut x = vec![0f32; N_KV_HEAD * n * tokens];
        for (l, records) in layers.iter().enumerate() {
            let mut at = 0usize;
            for (p, count) in records {
                let c = *count as usize;
                let y =
                    cold_key_logits(&cold_view(p, *count), N_KV_HEAD, HEAD_DIM, &queries[l], n)?;
                for row in 0..N_KV_HEAD * n {
                    x[row * tokens + at..row * tokens + at + c]
                        .copy_from_slice(&y[row * c..(row + 1) * c]);
                }
                at += c;
            }
            for h in 0..N_KV_HEAD {
                for i in 0..n {
                    let row = (h * n + i) * tokens;
                    acc.add(l * N_KV_HEAD + h, i, &x[row..row + tokens]);
                }
            }
        }
    }
    Ok(acc.finish())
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
) -> anyhow::Result<()> {
    // Every kept file's stored records, read once, undecoded.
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
                    .map(|l| read_signed_records(sp, sub, s, params, l, &mut buf))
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

    // Each question's queries against each of its kept files, from the
    // stored codes.
    let t = Instant::now();
    let attn: Vec<Vec<FileAttn>> = kept
        .par_iter()
        .map(|k| {
            k.files
                .iter()
                .map(|p| {
                    let refs: Vec<&SectionRecords> = stored[p].iter().collect();
                    attend_stored(&k.rows, k.n, &refs)
                })
                .collect::<anyhow::Result<_>>()
        })
        .collect::<anyhow::Result<_>>()?;
    println!(
        "phase 3: attended in {:.1}s; kept files a question {:.1}, their tokens {:.0}",
        t.elapsed().as_secs_f64(),
        kept.iter().map(|k| k.files.len()).sum::<usize>() as f64 / kept.len().max(1) as f64,
        kept.iter()
            .flat_map(|k| k.files.iter().map(|p| file_tokens(p)))
            .sum::<usize>() as f64
            / kept.len().max(1) as f64
    );

    // Every forward reading: the answer's rank among the kept, and what each
    // budget places.
    struct Outcome {
        reading: Reading,
        ranks: Vec<usize>,
        /// `[budget]`: answers placed, files placed summed, tokens summed.
        by_files: Vec<(usize, usize, usize)>,
        by_tokens: Vec<(usize, usize, usize)>,
    }
    let outcomes: Vec<Outcome> = Reading::all()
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
