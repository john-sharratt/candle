//! A selection-probe dump evaluated (`docs/provenance_selection_v2.md` §9.10):
//! production's placement computed again from the data and checked against
//! what the daemon placed, each question's answer followed through the three
//! phases, then every reading of phase 2 over the same data — the tables of
//! `docs/results/provenance_hit_maps_2026-12-01.md` §7.7, from the real path —
//! and phase 3's cut at each τ, with and without what it read.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use anyhow::Context;
use candle_conversation::provenance::three_phase::attn::{Attn, TEMPS};
use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::dump::{Dump, QuestionDump};
use candle_conversation::provenance::three_phase::formulas::{
    file_locks, file_locks_corrected, standardised, CUT_TAU, ORDER_TAU, REVERSE_LAYERS,
    REVERSE_TEMP,
};
use candle_conversation::provenance::three_phase::place::{by_file, file_tokens, place, Placement};
use candle_conversation::provenance::three_phase::readings::{aggregate, standardise_tokens};

use crate::readings::{answer_rank, lock_rank, LAYER_SETS};
use crate::reverse::{Reading as ReverseReading, KEY_AGGS};
use crate::summary::Record;

/// The cuts tabled, in standard deviations across the shortlist.
const TAUS: [f32; 7] = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];
/// Strengths of phase 1's correction for a file's sections tabled.
const SECTION_ALPHAS: [f64; 6] = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25];
/// Readings shown, the best by mean reciprocal rank.
const TOP_SHOWN: usize = 8;
/// Readings whose cuts are tabled.
const TABLED: usize = 3;
/// Phase 3's cuts tabled; the first cuts nothing.
const PHASE3_TAUS: [f32; 6] = [f32::NEG_INFINITY, -1.0, -0.5, 0.0, 0.5, 1.0];

/// A section's phase-2 value at key `j`, layer-head `lh` under `r`: its
/// density at `r`'s temperature, or its hardest token.
fn reverse_value(a: &Attn, r: &ReverseReading, lh: usize, j: usize) -> f32 {
    match r.temp {
        Some(t) => (a.lse_at(t, lh, j) - (a.tokens.max(1) as f32).ln()) / TEMPS[t],
        None => a.max_at(lh, j),
    }
}

/// Each file's reverse score under `r`: per layer-head its best section's
/// values made one over the keys, standardised across the files where `r`
/// says, averaged over `r`'s layer set.
fn reverse_scores(r: &ReverseReading, files: &[Vec<&Attn>]) -> Vec<f32> {
    let lh = files
        .iter()
        .find_map(|s| s.first().map(|a| a.lh))
        .unwrap_or(0);
    let mut per_lh: Vec<Vec<f32>> = (0..lh)
        .map(|h| {
            files
                .iter()
                .map(|sections| {
                    sections
                        .iter()
                        .map(|a| {
                            let v: Vec<f32> = (0..a.n).map(|j| reverse_value(a, r, h, j)).collect();
                            aggregate(&v, KEY_AGGS[r.agg].1)
                        })
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect()
        })
        .collect();
    if r.z {
        let mut by_file: Vec<Vec<f32>> = (0..files.len())
            .map(|f| per_lh.iter().map(|v| v[f]).collect())
            .collect();
        standardise_tokens(&mut by_file);
        for (h, v) in per_lh.iter_mut().enumerate() {
            for (f, x) in v.iter_mut().enumerate() {
                *x = by_file[f][h];
            }
        }
    }
    let lhs = LAYER_SETS[r.layers].1;
    (0..files.len())
        .map(|f| lhs.iter().map(|&h| per_lh[h][f]).sum::<f32>() / lhs.len() as f32)
        .collect()
}

/// A question's answer files as indices into the dump's files.
fn answers_of(dump: &Dump, q: &QuestionDump) -> HashSet<u32> {
    q.answers
        .iter()
        .filter_map(|a| dump.files.iter().position(|f| f == a).map(|i| i as u32))
        .collect()
}

/// How many files score strictly above the best-scoring answer; `usize::MAX`
/// when no file is an answer.
fn rank_above(scores: &[f64], is_answer: impl Fn(u32) -> bool) -> usize {
    let best = (0..scores.len() as u32)
        .filter(|&f| is_answer(f))
        .map(|f| scores[f as usize])
        .fold(f64::NEG_INFINITY, f64::max);
    if best == f64::NEG_INFINITY {
        return usize::MAX;
    }
    scores.iter().filter(|&&s| s > best).count()
}

/// Evaluate the dump at `path`, its placements computed again under
/// production's dials with phase 1's exact-match weight `exact_weight` —
/// the weight the probe ran at.
pub fn run(path: &Path, exact_weight: f64) -> anyhow::Result<()> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let dump = Dump::decode(&bytes).with_context(|| format!("decoding {}", path.display()))?;
    let section_file: Vec<u32> = dump.sections.iter().map(|s| s.file).collect();
    let all_tokens = file_tokens(&dump);
    println!(
        "{}: {} questions; pool {} files, {} sections, {} tokens",
        path.display(),
        dump.questions.len(),
        dump.files.len(),
        dump.sections.len(),
        all_tokens.iter().sum::<usize>()
    );

    // Production, again from the data, and each answer through the phases.
    let production = Dials {
        exact_weight,
        ..Dials::production()
    };
    let placements: Vec<Placement> = dump
        .questions
        .iter()
        .map(|q| place(&dump, q, &production))
        .collect();
    let differ = dump
        .questions
        .iter()
        .zip(&placements)
        .filter(|(q, p)| q.placed != p.placed)
        .count();
    println!(
        "production computed again from the data: {} of {} placements as the daemon placed them",
        dump.questions.len() - differ,
        dump.questions.len()
    );
    let n_q = dump.questions.len().max(1) as f64;
    let (mut in_short, mut in_kept, mut in_placed, mut kept, mut tokens) = (0, 0, 0, 0, 0usize);
    let mut lock_ranks = Vec::new();
    println!("\neach question: phase-1 rank, then where the answer stands after each phase");
    for (q, p) in dump.questions.iter().zip(&placements) {
        let answers = answers_of(&dump, q);
        let locks = file_locks(&q.locks, &section_file, dump.files.len());
        let is_answer: Vec<bool> = (0..dump.files.len() as u32)
            .map(|f| answers.contains(&f))
            .collect();
        let rank = lock_rank(
            &locks.iter().map(|&s| s as f32).collect::<Vec<_>>(),
            &is_answer,
        );
        lock_ranks.push(rank.unwrap_or(usize::MAX));
        let hit = |list: &[u32]| list.iter().any(|f| answers.contains(f));
        in_short += hit(&p.shortlist) as usize;
        in_kept += hit(&p.kept) as usize;
        in_placed += hit(&p.placed) as usize;
        kept += p.kept.len();
        // A file placed in part counts its placed sections alone.
        let placed_tokens: usize = p
            .sections
            .iter()
            .flatten()
            .map(|&s| dump.sections[s as usize].tokens as usize)
            .sum();
        tokens += placed_tokens;
        println!(
            "  {:<5} lock rank {:>4}  shortlisted {:<3} kept {:<3} ({:>2} files) placed {:<3} ({} files, {} tokens)",
            q.id,
            rank.map_or("none".into(), |r| r.to_string()),
            if hit(&p.shortlist) { "yes" } else { "no" },
            if hit(&p.kept) { "yes" } else { "no" },
            p.kept.len(),
            if hit(&p.placed) { "yes" } else { "no" },
            p.placed.len(),
            placed_tokens
        );
    }
    let p1 = Record::of(&lock_ranks);
    println!(
        "phase 1: top1 {} top5 {} top10 {} MRR {:.3}",
        p1.top1, p1.top5, p1.top10, p1.mrr
    );
    println!(
        "production: the answer shortlisted on {in_short}, kept on {in_kept}, placed on {in_placed} \
         of {}; {:.1} files kept and {:.0} tokens placed a question",
        dump.questions.len(),
        kept as f64 / n_q,
        tokens as f64 / n_q
    );

    // Phase 1 corrected for each file's sections, at each strength.
    println!("\nphase 1 corrected for a file's sections (α 0 is production's):");
    println!("     α   top1 top5 top10 top50 top100");
    for alpha in SECTION_ALPHAS {
        let ranks: Vec<usize> = dump
            .questions
            .iter()
            .map(|q| {
                let answers = answers_of(&dump, q);
                let scores = file_locks_corrected(&q.locks, &section_file, dump.files.len(), alpha);
                rank_above(&scores, |f| answers.contains(&f))
            })
            .collect();
        let within = |k: usize| ranks.iter().filter(|&&r| r < k).count();
        println!(
            "  {alpha:>4.2}   {:>4} {:>4} {:>5} {:>5} {:>6}",
            within(1),
            within(5),
            within(10),
            within(50),
            within(100)
        );
    }

    if dump.questions.iter().all(|q| q.reverse.is_empty()) {
        println!("\nphase 1 alone: the probe read no section for phases 2 and 3");
        return Ok(());
    }

    // Phase 2: every reverse reading within each shortlist.
    struct Cut {
        reading: ReverseReading,
        ranks: Vec<usize>,
        cuts: Vec<(usize, usize)>,
    }
    let shortlists: Vec<Vec<Vec<&Attn>>> = dump
        .questions
        .iter()
        .zip(&placements)
        .map(|(q, p)| {
            let rev = by_file(&dump, &q.reverse);
            p.shortlist
                .iter()
                .map(|f| rev.get(f).cloned().unwrap_or_default())
                .collect()
        })
        .collect();
    let mut cuts: Vec<Cut> = ReverseReading::all()
        .into_iter()
        .map(|r| {
            let mut ranks = Vec::new();
            let mut cuts = vec![(0usize, 0usize); TAUS.len()];
            for ((q, p), files) in dump.questions.iter().zip(&placements).zip(&shortlists) {
                let answers = answers_of(&dump, q);
                let is_answer: Vec<bool> =
                    p.shortlist.iter().map(|f| answers.contains(f)).collect();
                let scores = reverse_scores(&r, files);
                ranks.push(answer_rank(&scores, &is_answer).unwrap_or(usize::MAX));
                let z = standardised(&scores);
                for (ti, &tau) in TAUS.iter().enumerate() {
                    let k: Vec<usize> = (0..z.len()).filter(|&i| z[i] >= tau).collect();
                    cuts[ti].0 += k.len();
                    cuts[ti].1 += k.iter().any(|&i| is_answer[i]) as usize;
                }
            }
            Cut {
                reading: r,
                ranks,
                cuts,
            }
        })
        .collect();
    cuts.sort_by(|a, b| {
        Record::of(&b.ranks)
            .mrr
            .total_cmp(&Record::of(&a.ranks).mrr)
    });
    println!("\nphase 2, reverse attention within each shortlist, the best readings by MRR:");
    println!("  top1 top5 top10   MRR   reading   (ranks e01.., 0 = not shortlisted)");
    for c in cuts.iter().take(TOP_SHOWN) {
        let rec = Record::of(&c.ranks);
        println!(
            "  {:>4} {:>4} {:>5}  {:.3}  {}   {:?}",
            rec.top1,
            rec.top5,
            rec.top10,
            rec.mrr,
            c.reading.name(),
            c.ranks
                .iter()
                .map(|&r| if r == usize::MAX { 0 } else { r })
                .collect::<Vec<_>>()
        );
    }
    for c in cuts.iter().take(TABLED) {
        println!("\ncuts on {}:", c.reading.name());
        println!("     τ   files kept a question   answers kept");
        for (ti, &tau) in TAUS.iter().enumerate() {
            let (k, a) = c.cuts[ti];
            println!(
                "  {tau:>4.1}   {:>8.1}                 {a:>2} of {}",
                k as f64 / n_q,
                dump.questions.len()
            );
        }
    }
    println!(
        "(production cuts at τ {CUT_TAU} on lse x{} mean {:?})",
        TEMPS[REVERSE_TEMP], REVERSE_LAYERS
    );

    // Phase 3: its cut at each τ, by production's score and by the cut score
    // alone, as if no question's index had been read.
    println!("\nphase 3 over the kept files (answers placed, files and tokens placed a question):");
    println!("     τ   the index and the cut score        the cut score alone");
    for tau in PHASE3_TAUS {
        let dials = Dials {
            order_tau: tau,
            ..production.clone()
        };
        let placed = |read: bool| {
            let (mut answers_in, mut files, mut tokens) = (0usize, 0usize, 0usize);
            for q in &dump.questions {
                let unread;
                let asked = if read {
                    q
                } else {
                    unread = QuestionDump {
                        index: Vec::new(),
                        ..q.clone()
                    };
                    &unread
                };
                let p = place(&dump, asked, &dials);
                let answers = answers_of(&dump, q);
                answers_in += usize::from(p.placed.iter().any(|f| answers.contains(f)));
                files += p.placed.len();
                tokens += p
                    .sections
                    .iter()
                    .flatten()
                    .map(|&s| dump.sections[s as usize].tokens as usize)
                    .sum::<usize>();
            }
            format!(
                "{answers_in:>3}  {:>5.1}  {:>8.0}",
                files as f64 / n_q,
                tokens as f64 / n_q
            )
        };
        println!("  {tau:>4.1}   {}          {}", placed(true), placed(false));
    }
    println!(
        "(production cuts at τ {ORDER_TAU}); phase 3 read {:.0} sections a question",
        dump.questions.iter().map(|q| q.index.len()).sum::<usize>() as f64 / n_q
    );
    anyhow::ensure!(
        differ == 0,
        "{differ} placements differ from what the daemon placed"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An answer ranks behind the files strictly above its best**: answers
    /// 1 and 3 score 2 and 5, and one file scores above 5; with no answer
    /// there is no rank.
    #[test]
    fn an_answer_ranks_behind_the_files_above_its_best() {
        let scores = [7.0, 2.0, 5.0, 5.0, 1.0];
        assert_eq!(rank_above(&scores, |f| f == 1 || f == 3), 1);
        assert_eq!(rank_above(&scores, |_| false), usize::MAX);
    }
}
