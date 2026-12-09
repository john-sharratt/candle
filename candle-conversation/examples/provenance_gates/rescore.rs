//! Phase 1 scored again offline under every formula of
//! [`crate::rescore_formulas`] (`docs/provenance_selection_v2.md` §5.8), from
//! two lock dumps: each formula alone, then a grid of the promising ones,
//! chosen on the tuning dump by how often the answer reaches the top 50 and
//! reported on the held-out one.
//!
//! A dump holds each question's best files by the lock, its answers and the
//! files of its rarest exact matches — not the whole pool — so a formula's
//! rank is among those: a file past them that it would lift is not seen. The
//! numbers screen formulas; a live probe measures the one chosen.

use std::path::Path;

use crate::rescore_data::{read, Question};
use crate::rescore_formulas::{answer_rank, scores, Formula, Join, Shape, Weights};

/// What a formula did over a set of questions: answers at rank 1, within 5,
/// 10 and 50, and the questions.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Hits {
    top1: usize,
    top5: usize,
    top10: usize,
    top50: usize,
    questions: usize,
}

fn hits(set: &[Question], fm: Formula) -> Hits {
    let mut h = Hits {
        questions: set.len(),
        ..Hits::default()
    };
    for q in set {
        let (s, _) = scores(q, fm);
        if let Some(r) = answer_rank(q, &s) {
            h.top1 += usize::from(r <= 1);
            h.top5 += usize::from(r <= 5);
            h.top10 += usize::from(r <= 10);
            h.top50 += usize::from(r <= 50);
        }
    }
    h
}

/// With `slots` of the 50 kept for the best exact matches: answers in the
/// lock's best `50 − slots` or the exact matches' best `slots`.
fn hits_with_slots(set: &[Question], slots: usize) -> usize {
    set.iter()
        .filter(|q| {
            let (lock, exact) = scores(q, Formula::RAW);
            let rank_in = |s: &[f64]| answer_rank(q, s).unwrap_or(usize::MAX);
            rank_in(&lock) <= 50 - slots || (slots > 0 && rank_in(&exact) <= slots)
        })
        .count()
}

fn describe(fm: &Formula) -> String {
    let w = match fm.weights {
        Weights::Flat => "flat".to_string(),
        Weights::Scale { gamma, layer } => match layer {
            Some(l) => format!("|Q| L{l} ^{gamma}"),
            None => format!("|Q| ^{gamma}"),
        },
        Weights::Coverage { k, beta } => format!("shared top{k} ^-{beta}"),
        Weights::Rarity { gamma } => format!("rarity ^{gamma}"),
        Weights::Count { beta } => format!("count ^-{beta}"),
    };
    let s = match fm.shape {
        Shape::Sum => "sum".to_string(),
        Shape::Cap(l) => format!("cap {l}"),
        Shape::Decay(r) => format!("decay {r}"),
        Shape::MeanLen(l) => format!("mean×len≤{l}"),
        Shape::Rarity => "row rarity".to_string(),
    };
    let j = match fm.join {
        Join::Best => "best".to_string(),
        Join::Runs(m) => format!("{m} runs"),
        Join::Second(l) => format!("+{l}·2nd"),
    };
    format!("{w:<18} {s:<12} {j:<9} exact {:<4}", fm.exact)
}

fn line(fm: &Formula, tune: &[Question], held: &[Question]) -> (Hits, String) {
    let (t, h) = (hits(tune, *fm), hits(held, *fm));
    (
        t,
        format!(
            "  {}  tune {:>3} {:>3} {:>3} {:>3}/{:<3}  held {:>3} {:>3} {:>3} {:>3}/{:<3}",
            describe(fm),
            t.top1,
            t.top5,
            t.top10,
            t.top50,
            t.questions,
            h.top1,
            h.top5,
            h.top10,
            h.top50,
            h.questions
        ),
    )
}

/// Each knob alone around the raw lock.
fn alone() -> Vec<Formula> {
    let raw = Formula::RAW;
    let mut out = vec![raw];
    for gamma in [-1.0, -0.5, 0.5, 1.0, 2.0] {
        out.push(Formula {
            weights: Weights::Scale { gamma, layer: None },
            ..raw
        });
    }
    for layer in 0..3 {
        out.push(Formula {
            weights: Weights::Scale {
                gamma: 1.0,
                layer: Some(layer),
            },
            ..raw
        });
    }
    for k in [20, 50, 100, 200] {
        for beta in [0.5, 1.0, 2.0] {
            out.push(Formula {
                weights: Weights::Coverage { k, beta },
                ..raw
            });
        }
    }
    for gamma in [0.5, 1.0, 2.0] {
        out.push(Formula {
            weights: Weights::Rarity { gamma },
            ..raw
        });
    }
    for beta in [0.25, 0.5, 1.0] {
        out.push(Formula {
            weights: Weights::Count { beta },
            ..raw
        });
    }
    for shape in [
        Shape::Cap(3),
        Shape::Cap(5),
        Shape::Cap(8),
        Shape::Decay(0.5),
        Shape::Decay(0.7),
        Shape::Decay(0.9),
        Shape::MeanLen(3),
        Shape::MeanLen(5),
        Shape::MeanLen(8),
        Shape::Rarity,
    ] {
        out.push(Formula { shape, ..raw });
    }
    for join in [
        Join::Runs(2),
        Join::Runs(3),
        Join::Second(0.25),
        Join::Second(0.5),
    ] {
        out.push(Formula { join, ..raw });
    }
    for exact in [0.25, 0.5, 1.0, 2.0, 4.0] {
        out.push(Formula { exact, ..raw });
    }
    out
}

/// The promising knobs together.
fn grid() -> Vec<Formula> {
    let weights = [
        Weights::Flat,
        Weights::Scale {
            gamma: 1.0,
            layer: None,
        },
        Weights::Scale {
            gamma: -1.0,
            layer: None,
        },
        Weights::Coverage { k: 50, beta: 1.0 },
        Weights::Coverage { k: 100, beta: 1.0 },
        Weights::Coverage { k: 200, beta: 1.0 },
        Weights::Coverage { k: 100, beta: 2.0 },
        Weights::Rarity { gamma: 1.0 },
        Weights::Rarity { gamma: 2.0 },
    ];
    let shapes = [Shape::Sum, Shape::Cap(5), Shape::Rarity];
    let joins = [Join::Best, Join::Runs(2)];
    let exacts = [0.0, 0.5, 1.0, 2.0];
    let mut out = Vec::new();
    for &weights in &weights {
        for &shape in &shapes {
            for &join in &joins {
                for &exact in &exacts {
                    out.push(Formula {
                        weights,
                        shape,
                        join,
                        exact,
                    });
                }
            }
        }
    }
    out
}

pub fn run(tune_path: &Path, held_path: &Path) -> anyhow::Result<()> {
    let tune = read(tune_path)?;
    let held = read(held_path)?;
    println!(
        "tuning on {} questions, held out {}; ranks among each question's candidates",
        tune.len(),
        held.len()
    );
    println!(
        "  {:<18} {:<12} {:<9} {:<10}  tune top1 top5 top10 top50   held top1 top5 top10 top50",
        "row weights", "run", "join", "exact"
    );
    println!("\neach alone:");
    for fm in alone() {
        println!("{}", line(&fm, &tune, &held).1);
    }
    println!("\nthe exact matches' best given slots of the 50:");
    for slots in [0, 5, 10, 20] {
        println!(
            "  {slots:>2} slots   tune {:>3}/{}   held {:>3}/{}",
            hits_with_slots(&tune, slots),
            tune.len(),
            hits_with_slots(&held, slots),
            held.len()
        );
    }
    let mut all: Vec<(Hits, String)> = grid().iter().map(|fm| line(fm, &tune, &held)).collect();
    all.sort_by(|a, b| b.0.top50.cmp(&a.0.top50).then(b.0.top1.cmp(&a.0.top1)));
    println!("\nthe grid ({}), best on the tuning set:", all.len());
    for (_, l) in all.iter().take(25) {
        println!("{l}");
    }
    Ok(())
}
