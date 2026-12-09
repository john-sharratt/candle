//! Every host-side dial of the three phases (`three_phase::dials`) swept over
//! selection-probe dumps: each dial alone around production first, then
//! every combination, chosen on a tuning set and reported on a held-out one.
//!
//! A question's reverse scores are computed once per temperature and layer set
//! over its whole read shortlist, and its forward scores once per temperature
//! and reading over every file of it: phase 3's per-key reading of a file does
//! not depend on which other files the cut kept, and a shorter shortlist is a
//! prefix of a longer one. A setting is then a cut, a sort and a fill.
//!
//! Given one dump, the tuning set is every other question of each class (the
//! id's letter) and the held-out set the rest; given two, the first tunes and
//! the second is held out.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Context;
use candle_conversation::provenance::three_phase::attn::{Attn, TEMPS};
use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::dump::{Dump, QuestionDump};
use candle_conversation::provenance::three_phase::formulas::{
    best_first, cut, cut_scores, fill, forward_scores, layer_heads, lock_first, order_scores,
    reverse_scores,
};
use candle_conversation::provenance::three_phase::place::{by_file, file_tokens, shortlist_scores};
use candle_conversation::provenance::three_phase::readings::Agg;

/// Shortlists tried, each at most the dump's.
const SHORTLISTS: [usize; 7] = [10, 20, 30, 50, 75, 100, 150];
/// Layer sets tried for phase 2.
const REVERSE_LAYER_SETS: [&[usize]; 4] = [&[0, 1, 2], &[1, 2], &[2], &[1]];
/// Cuts tried; `NEG_INFINITY` keeps the whole shortlist.
const TAUS: [f32; 10] = [
    f32::NEG_INFINITY,
    -1.0,
    -0.5,
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
];
/// Readings tried for phase 3: the mean of every query token, or of the best 3.
const FORWARD_AGGS: [Agg; 3] = [Agg::Mean, Agg::Top(3), Agg::Top(8)];
/// Budgets tried, in tokens.
const BUDGETS: [usize; 3] = [16_384, 32_768, 57_344];
/// Phase 1's best files placed before phase 3's order, tried.
const LOCK_RESERVES: [usize; 6] = [0, 1, 2, 3, 5, 8];
/// Weights of phase 1's joined score beside the reverse score in phase 2's
/// cut, both standardised over the shortlist.
const PRIOR_WEIGHTS: [f32; 5] = [0.0, 0.25, 0.5, 1.0, 2.0];
/// Weights of phase 2's cut score beside the forward score in phase 3's
/// order, both standardised over the kept files.
const ORDER_PRIORS: [f32; 5] = [0.0, 0.25, 0.5, 1.0, 2.0];
/// Weights of a kept file's size (its tokens' log, standardised over the
/// kept files) taken from phase 3's order.
const SIZE_WEIGHTS: [f32; 4] = [0.0, 0.25, 0.5, 1.0];

/// One question's precomputed readings over its read shortlist.
struct Prepared {
    class: char,
    /// The read shortlist, file indices, best lock first.
    files: Vec<u32>,
    /// `[temp][layer set]`: each shortlisted file's reverse score.
    reverse: Vec<Vec<Vec<f32>>>,
    /// `[temp][reading]`: each shortlisted file's forward score.
    forward: Vec<Vec<Vec<f32>>>,
    /// Each shortlisted file's phase-1 joined score.
    prior: Vec<f32>,
    /// Each shortlisted file's tokens.
    tokens: Vec<usize>,
    /// Each shortlisted file's sections, what phases 2 and 3 read of it.
    sections: Vec<usize>,
    /// Whether each shortlisted file is an answer.
    answer: Vec<bool>,
}

/// One setting of the swept dials.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Setting {
    pub shortlist: usize,
    pub reverse_temp: usize,
    pub reverse_layers: usize,
    pub tau: f32,
    pub prior_weight: usize,
    pub forward_temp: usize,
    pub forward_agg: usize,
    pub order_prior: usize,
    pub size_weight: usize,
    pub budget: usize,
    pub lock_reserve: usize,
}

/// What a setting did over a set of questions.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Outcome {
    pub placed: usize,
    pub kept: usize,
    pub questions: usize,
    pub files_kept: f64,
    pub sections_read: f64,
    pub tokens_placed: f64,
}

fn prepare(dump: &Dump, q: &QuestionDump, n: usize, all_tokens: &[usize]) -> Prepared {
    let nh = dump.n_kv_head as usize;
    let reverse_map = by_file(dump, &q.reverse);
    // The shortlist as far as the probe read it: a file past what it read
    // holds no phase-2 data.
    let weight = Dials::production().exact_weight;
    let (files, prior): (Vec<u32>, Vec<f32>) =
        shortlist_scores(dump, &q.locks, &q.exact, weight, n)
            .into_iter()
            .take_while(|(f, _)| reverse_map.contains_key(f))
            .map(|(f, s)| (f, s as f32))
            .unzip();
    let answers: HashSet<&str> = q.answers.iter().map(String::as_str).collect();
    let forward_map = by_file(dump, &q.forward);
    let rev_files: Vec<Vec<&Attn>> = files
        .iter()
        .map(|f| reverse_map.get(f).cloned().unwrap_or_default())
        .collect();
    let reverse = (0..TEMPS.len())
        .map(|t| {
            REVERSE_LAYER_SETS
                .iter()
                .map(|ls| reverse_scores(&rev_files, t, &layer_heads(ls, nh)))
                .collect()
        })
        .collect();
    let fwd_lhs = layer_heads(&Dials::production().forward_layers, nh);
    let merged: Vec<Attn> = files
        .iter()
        .map(|f| {
            let sections = forward_map.get(f).cloned().unwrap_or_default();
            let mut m = Attn::empty(
                q.tokens as usize,
                sections.first().map_or(fwd_lhs.len(), |s| s.lh),
            );
            for s in sections {
                m.merge(s);
            }
            m
        })
        .collect();
    let refs: Vec<&Attn> = merged.iter().collect();
    let forward = (0..TEMPS.len())
        .map(|t| {
            FORWARD_AGGS
                .iter()
                .map(|&agg| forward_scores(&refs, t, &fwd_lhs, agg))
                .collect()
        })
        .collect();
    let mut sections = vec![0usize; dump.files.len()];
    for s in &dump.sections {
        sections[s.file as usize] += 1;
    }
    Prepared {
        class: q.id.chars().next().unwrap_or('?'),
        prior,
        tokens: files.iter().map(|&f| all_tokens[f as usize]).collect(),
        sections: files.iter().map(|&f| sections[f as usize]).collect(),
        answer: files
            .iter()
            .map(|&f| answers.contains(dump.files[f as usize].as_str()))
            .collect(),
        files,
        reverse,
        forward,
    }
}

/// What `s` does for one prepared question: (answer placed, answer kept,
/// files kept, sections read, tokens placed).
fn run_one(p: &Prepared, s: &Setting) -> (bool, bool, usize, usize, usize) {
    let n = s.shortlist.min(p.files.len());
    let z = cut_scores(
        &p.reverse[s.reverse_temp][s.reverse_layers][..n],
        &p.prior[..n],
        PRIOR_WEIGHTS[s.prior_weight],
    );
    let kept = cut(&z, s.tau);
    let fwd = &p.forward[s.forward_temp][s.forward_agg];
    let at = |v: &[f32]| kept.iter().map(|&i| v[i]).collect::<Vec<f32>>();
    let ln_tokens: Vec<f32> = p.tokens.iter().map(|&t| (t.max(1) as f32).ln()).collect();
    let score = order_scores(
        &at(fwd),
        &at(&z),
        &at(&ln_tokens),
        ORDER_PRIORS[s.order_prior],
        SIZE_WEIGHTS[s.size_weight],
    );
    let forward: Vec<usize> = best_first(&score).into_iter().map(|i| kept[i]).collect();
    let order = lock_first(&forward, s.lock_reserve, n);
    let tokens: Vec<usize> = order.iter().map(|&i| p.tokens[i]).collect();
    let ranks: Vec<usize> = (0..order.len()).collect();
    let placed: Vec<usize> = fill(&ranks, &tokens, usize::MAX, s.budget)
        .into_iter()
        .map(|i| order[i])
        .collect();
    (
        placed.iter().any(|&i| p.answer[i]),
        kept.iter().any(|&i| p.answer[i]),
        kept.len(),
        p.sections[..n].iter().sum(),
        placed.iter().map(|&i| p.tokens[i]).sum(),
    )
}

/// `s` over `set`.
fn outcome(set: &[&Prepared], s: &Setting) -> Outcome {
    let mut o = Outcome {
        questions: set.len(),
        ..Outcome::default()
    };
    for p in set {
        let (placed, kept, files, sections, tokens) = run_one(p, s);
        o.placed += usize::from(placed);
        o.kept += usize::from(kept);
        o.files_kept += files as f64;
        o.sections_read += sections as f64;
        o.tokens_placed += tokens as f64;
    }
    let n = set.len().max(1) as f64;
    o.files_kept /= n;
    o.sections_read /= n;
    o.tokens_placed /= n;
    o
}

/// Production's setting in the sweep's terms.
fn production() -> Setting {
    let d = Dials::production();
    Setting {
        shortlist: d.shortlist,
        reverse_temp: d.reverse_temp,
        reverse_layers: REVERSE_LAYER_SETS
            .iter()
            .position(|ls| *ls == d.reverse_layers.as_slice())
            .unwrap_or(0),
        tau: d.cut_tau,
        prior_weight: PRIOR_WEIGHTS
            .iter()
            .position(|&w| w == d.cut_prior)
            .unwrap_or(0),
        forward_temp: d.forward_temp,
        forward_agg: FORWARD_AGGS
            .iter()
            .position(|&a| a == d.forward_agg)
            .unwrap_or(0),
        order_prior: ORDER_PRIORS
            .iter()
            .position(|&w| w == d.order_prior)
            .unwrap_or(0),
        size_weight: SIZE_WEIGHTS
            .iter()
            .position(|&w| w == d.order_size)
            .unwrap_or(0),
        budget: d.budget,
        lock_reserve: d.lock_reserve,
    }
}

fn describe(s: &Setting) -> String {
    format!(
        "short {:>3} rev x{:<2} {:<7} τ {:>5} prior {:<4} fwd x{:<2} {:<6} oprior {:<4} size \
         {:<4} budget {:>5} lock {}",
        s.shortlist,
        TEMPS[s.reverse_temp],
        format!("{:?}", REVERSE_LAYER_SETS[s.reverse_layers]),
        if s.tau.is_finite() {
            format!("{:.2}", s.tau)
        } else {
            "none".into()
        },
        PRIOR_WEIGHTS[s.prior_weight],
        TEMPS[s.forward_temp],
        match FORWARD_AGGS[s.forward_agg] {
            Agg::Mean => "mean".to_string(),
            Agg::Top(k) => format!("top{k}"),
        },
        ORDER_PRIORS[s.order_prior],
        SIZE_WEIGHTS[s.size_weight],
        s.budget,
        s.lock_reserve
    )
}

fn row(label: &str, tune: &Outcome, held: &Outcome) {
    println!(
        "  {label}  tune {:>3}/{:<3} held {:>3}/{:<3} (kept {:>3}/{:>3}) | kept {:>5.1} files, \
         {:>6.0} sections read, {:>6.0} tokens placed",
        tune.placed,
        tune.questions,
        held.placed,
        held.questions,
        tune.kept,
        held.kept,
        (tune.files_kept + held.files_kept) / 2.0,
        (tune.sections_read + held.sections_read) / 2.0,
        (tune.tokens_placed + held.tokens_placed) / 2.0,
    );
}

pub fn run(dumps: &[&Path]) -> anyhow::Result<()> {
    let mut loaded = Vec::new();
    for path in dumps {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        loaded.push(Dump::decode(&bytes).with_context(|| format!("decoding {}", path.display()))?);
    }
    let mut sets: Vec<Vec<Prepared>> = Vec::new();
    for dump in &loaded {
        let all_tokens = file_tokens(dump);
        let read = dump.questions.iter().flat_map(|q| q.reverse.iter()).count();
        anyhow::ensure!(read > 0, "a dump holds no phase-2 data");
        sets.push(
            dump.questions
                .iter()
                .map(|q| prepare(dump, q, *SHORTLISTS.last().unwrap(), &all_tokens))
                .collect(),
        );
    }
    let (tune, held): (Vec<&Prepared>, Vec<&Prepared>) = if sets.len() >= 2 {
        (sets[0].iter().collect(), sets[1].iter().collect())
    } else {
        let mut tune = Vec::new();
        let mut held = Vec::new();
        let mut seen: HashMap<char, usize> = HashMap::new();
        for p in &sets[0] {
            let i = seen.entry(p.class).or_default();
            if i.is_multiple_of(2) {
                tune.push(p);
            } else {
                held.push(p);
            }
            *i += 1;
        }
        (tune, held)
    };
    println!(
        "tuning on {} questions, held out {}",
        tune.len(),
        held.len()
    );
    let prod = production();
    let pt = outcome(&tune, &prod);
    let ph = outcome(&held, &prod);
    println!("\nproduction: {}", describe(&prod));
    row("production", &pt, &ph);

    // Each dial alone, the others at production's.
    println!("\neach dial alone:");
    let mut alone: Vec<(String, Setting)> = Vec::new();
    for &n in &SHORTLISTS {
        alone.push((
            format!("shortlist {n}"),
            Setting {
                shortlist: n,
                ..prod
            },
        ));
    }
    for (t, temp) in TEMPS.iter().enumerate() {
        alone.push((
            format!("reverse x{temp}"),
            Setting {
                reverse_temp: t,
                ..prod
            },
        ));
    }
    for (i, ls) in REVERSE_LAYER_SETS.iter().enumerate() {
        alone.push((
            format!("reverse {ls:?}"),
            Setting {
                reverse_layers: i,
                ..prod
            },
        ));
    }
    for &tau in &TAUS {
        alone.push((format!("τ {tau}"), Setting { tau, ..prod }));
    }
    for (i, w) in PRIOR_WEIGHTS.iter().enumerate() {
        alone.push((
            format!("prior {w}"),
            Setting {
                prior_weight: i,
                ..prod
            },
        ));
    }
    // Phase 2 alone: every cut at every prior weight, the other dials at
    // production's.
    println!("\nphase 2's cut by prior weight, tune then held kept/placed at each τ of {TAUS:?}:");
    for (i, w) in PRIOR_WEIGHTS.iter().enumerate() {
        let cells: Vec<String> = TAUS
            .iter()
            .map(|&tau| {
                let s = Setting {
                    tau,
                    prior_weight: i,
                    ..prod
                };
                let (t, h) = (outcome(&tune, &s), outcome(&held, &s));
                format!("{}/{} {}/{}", t.kept, t.placed, h.kept, h.placed)
            })
            .collect();
        println!("  prior {w:<4} {}", cells.join(" | "));
    }
    for (t, temp) in TEMPS.iter().enumerate() {
        alone.push((
            format!("forward x{temp}"),
            Setting {
                forward_temp: t,
                ..prod
            },
        ));
    }
    for (i, a) in FORWARD_AGGS.iter().enumerate() {
        alone.push((
            format!("forward {a:?}"),
            Setting {
                forward_agg: i,
                ..prod
            },
        ));
    }
    for &b in &BUDGETS {
        alone.push((format!("budget {b}"), Setting { budget: b, ..prod }));
    }
    for &k in &LOCK_RESERVES {
        alone.push((
            format!("lock reserve {k}"),
            Setting {
                lock_reserve: k,
                ..prod
            },
        ));
    }
    for (i, w) in ORDER_PRIORS.iter().enumerate() {
        alone.push((
            format!("order prior {w}"),
            Setting {
                order_prior: i,
                ..prod
            },
        ));
    }
    for (i, w) in SIZE_WEIGHTS.iter().enumerate() {
        alone.push((
            format!("order size {w}"),
            Setting {
                size_weight: i,
                ..prod
            },
        ));
    }
    for (label, s) in &alone {
        row(
            &format!("{label:<18}"),
            &outcome(&tune, s),
            &outcome(&held, s),
        );
    }

    // Phase 3 alone: its order's prior and size weights at each reserve,
    // phases 1 and 2 and the budget at production's.
    println!(
        "\nphase 3's order, tune/held placed, by lock reserve, then order prior (rows) and size \
         {SIZE_WEIGHTS:?} (columns):"
    );
    for &lock_reserve in &LOCK_RESERVES {
        println!("  lock reserve {lock_reserve}:");
        for (i, w) in ORDER_PRIORS.iter().enumerate() {
            let cells: Vec<String> = (0..SIZE_WEIGHTS.len())
                .map(|j| {
                    let s = Setting {
                        order_prior: i,
                        size_weight: j,
                        lock_reserve,
                        ..prod
                    };
                    format!(
                        "{:>2}/{:>2}",
                        outcome(&tune, &s).placed,
                        outcome(&held, &s).placed
                    )
                })
                .collect();
            println!("    prior {w:<4} {}", cells.join(" | "));
        }
    }
    let mut phase3: Vec<(Setting, Outcome)> = Vec::new();
    for forward_temp in 0..TEMPS.len() {
        for forward_agg in 0..FORWARD_AGGS.len() {
            for order_prior in 0..ORDER_PRIORS.len() {
                for size_weight in 0..SIZE_WEIGHTS.len() {
                    for &lock_reserve in &LOCK_RESERVES {
                        let s = Setting {
                            forward_temp,
                            forward_agg,
                            order_prior,
                            size_weight,
                            lock_reserve,
                            ..prod
                        };
                        phase3.push((s, outcome(&tune, &s)));
                    }
                }
            }
        }
    }
    phase3.sort_by_key(|a| Reverse(a.1.placed));
    println!(
        "\nphase 3's dials together ({}), phases 1 and 2 and the budget at production's, best on \
         the tuning set:",
        phase3.len()
    );
    for (s, t) in phase3.iter().take(25) {
        row(&describe(s), t, &outcome(&held, s));
    }

    // Every combination, ranked on the tuning set.
    // A shortlist longer than any the dumps read is the longest they read.
    let read = sets
        .iter()
        .flatten()
        .map(|p| p.files.len())
        .max()
        .unwrap_or(0);
    let mut all: Vec<(Setting, Outcome)> = Vec::new();
    for &shortlist in SHORTLISTS.iter().filter(|&&n| n <= read) {
        for reverse_temp in 0..TEMPS.len() {
            for reverse_layers in 0..REVERSE_LAYER_SETS.len() {
                for &tau in &TAUS {
                    for prior_weight in 0..PRIOR_WEIGHTS.len() {
                        for forward_temp in 0..TEMPS.len() {
                            for forward_agg in 0..FORWARD_AGGS.len() {
                                for &budget in &BUDGETS {
                                    for &lock_reserve in &LOCK_RESERVES {
                                        let s = Setting {
                                            shortlist,
                                            reverse_temp,
                                            reverse_layers,
                                            tau,
                                            prior_weight,
                                            forward_temp,
                                            forward_agg,
                                            order_prior: prod.order_prior,
                                            size_weight: prod.size_weight,
                                            budget,
                                            lock_reserve,
                                        };
                                        all.push((s, outcome(&tune, &s)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Most placed on the tuning set; of equals, the fewest sections read.
    all.sort_by(|a, b| {
        b.1.placed.cmp(&a.1.placed).then(
            a.1.sections_read
                .partial_cmp(&b.1.sections_read)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    println!(
        "\nevery combination ({}), best on the tuning set:",
        all.len()
    );
    for (s, t) in all.iter().take(30) {
        row(&describe(s), t, &outcome(&held, s));
    }
    // The cheapest setting within one placement of the best, per budget.
    println!("\nthe cheapest within one placement of the best, by budget:");
    for &b in &BUDGETS {
        let best = all
            .iter()
            .filter(|(s, _)| s.budget == b)
            .map(|(_, o)| o.placed)
            .max()
            .unwrap_or(0);
        if let Some((s, t)) = all
            .iter()
            .filter(|(s, o)| s.budget == b && o.placed + 1 >= best)
            .min_by(|a, b| {
                a.1.sections_read
                    .partial_cmp(&b.1.sections_read)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        {
            row(&describe(s), t, &outcome(&held, s));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepared(answer_at: usize, rev: Vec<f32>, fwd: Vec<f32>, tokens: Vec<usize>) -> Prepared {
        let n = rev.len();
        Prepared {
            class: 'd',
            files: (0..n as u32).collect(),
            prior: vec![0.0; n],
            reverse: vec![vec![rev; 1]; 1],
            forward: vec![vec![fwd; 1]; 1],
            sections: vec![1; n],
            answer: (0..n).map(|i| i == answer_at).collect(),
            tokens,
        }
    }

    fn setting(shortlist: usize, tau: f32, budget: usize) -> Setting {
        Setting {
            shortlist,
            reverse_temp: 0,
            reverse_layers: 0,
            tau,
            prior_weight: 0,
            forward_temp: 0,
            forward_agg: 0,
            order_prior: 0,
            size_weight: 0,
            budget,
            lock_reserve: 0,
        }
    }

    /// **A setting cuts, orders and fills**: reverse 0, 0, 0, 3 stand file 3
    /// alone at √3 spreads; with no cut every file is kept, forward puts file
    /// 2 first, and a budget of 15 takes it (10 tokens) and passes the rest
    /// (10 each) after the first.
    #[test]
    fn a_setting_cuts_orders_and_fills() {
        let p = prepared(
            2,
            vec![0.0, 0.0, 0.0, 3.0],
            vec![0.1, 0.2, 0.9, 0.3],
            vec![10, 10, 10, 10],
        );
        let cut_hard = run_one(&p, &setting(4, 1.0, 100));
        assert_eq!(cut_hard, (false, false, 1, 4, 10));
        let keep_all = run_one(&p, &setting(4, f32::NEG_INFINITY, 15));
        assert_eq!(keep_all, (true, true, 4, 4, 10));
        // A shortlist of 2 never reads file 2.
        let short = run_one(&p, &setting(2, f32::NEG_INFINITY, 100));
        assert_eq!(short, (false, false, 2, 2, 20));
    }
}
