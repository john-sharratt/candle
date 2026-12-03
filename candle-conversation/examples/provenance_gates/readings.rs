//! The ways a file is read from its attention summary, and where an answer
//! ranks under each: every [`Kind`] at every temperature (the hardest key at
//! unit temperature alone), over each set of signed layers, its query tokens
//! made one by each aggregate, raw or standardised per token across the pool.

use candle_conversation::provenance::three_phase::attn::{Attn, TEMPS};
use candle_conversation::provenance::three_phase::readings::{
    aggregate, standardise_tokens, token_values, Agg, Kind,
};

/// The layer-head sets read: every signed layer, then each alone, then the
/// top two together. Layer-head `l·2 + h` is signed layer `l`, KV head `h`.
pub const LAYER_SETS: [(&str, &[usize]); 5] = [
    ("all", &[0, 1, 2, 3, 4, 5]),
    ("L0", &[0, 1]),
    ("L1", &[2, 3]),
    ("L2", &[4, 5]),
    ("L1+L2", &[2, 3, 4, 5]),
];

/// The aggregates, each raw and standardised per query token
/// ([`standardise_tokens`]).
const AGGS: [(&str, Agg); 3] = [
    ("mean", Agg::Mean),
    ("top3", Agg::Top(3)),
    ("top1", Agg::Top(1)),
];

/// One way a file is read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    pub kind: Kind,
    pub temp: usize,
    pub layers: usize,
    pub agg: usize,
    pub z: bool,
}

impl Reading {
    /// Every reading, in a fixed order.
    pub fn all() -> Vec<Reading> {
        let mut out = Vec::new();
        for kind in [Kind::Mass, Kind::PerKey, Kind::Max] {
            let temps = if kind == Kind::Max { 1 } else { TEMPS.len() };
            for temp in 0..temps {
                for layers in 0..LAYER_SETS.len() {
                    for agg in 0..AGGS.len() {
                        for z in [false, true] {
                            out.push(Reading {
                                kind,
                                temp,
                                layers,
                                agg,
                                z,
                            });
                        }
                    }
                }
            }
        }
        out
    }

    /// The reading's name, as the report and the CSV show it.
    pub fn name(&self) -> String {
        let kind = match self.kind {
            Kind::Mass => "mass",
            Kind::PerKey => "per-key",
            Kind::Max => "max",
        };
        let temp = if self.kind == Kind::Max {
            String::new()
        } else {
            format!(" x{}", TEMPS[self.temp])
        };
        format!(
            "{kind}{temp} {} {}{}",
            LAYER_SETS[self.layers].0,
            if self.z { "z-" } else { "" },
            AGGS[self.agg].0
        )
    }

    /// Each of `pool`'s files' value under this reading.
    pub fn scores(&self, pool: &[&Attn]) -> Vec<f32> {
        let mut values = token_values(pool, self.kind, self.temp, LAYER_SETS[self.layers].1);
        if self.z {
            standardise_tokens(&mut values);
        }
        values
            .iter()
            .map(|v| aggregate(v, AGGS[self.agg].1))
            .collect()
    }
}

/// The best rank, from 1, of a file `is_answer` names among `scores` — every
/// file scoring strictly higher ranks above it; `None` when no file is one.
pub fn answer_rank(scores: &[f32], is_answer: &[bool]) -> Option<usize> {
    scores
        .iter()
        .zip(is_answer)
        .filter(|(_, &a)| a)
        .map(|(&s, _)| 1 + scores.iter().filter(|&&o| o > s).count())
        .min()
}

/// [`answer_rank`] for phase-lock scores, where 0 is no run at θ: an answer
/// that scores 0 has no rank. Ranked as a score like any other, a question
/// no file locks on ties every file for first, its answer among them — what
/// read as all 16 answers first on 12-02 when 13 had no lock at all.
pub fn lock_rank(scores: &[f32], is_answer: &[bool]) -> Option<usize> {
    let locked: Vec<bool> = scores
        .iter()
        .zip(is_answer)
        .map(|(&s, &a)| a && s > 0.0)
        .collect();
    answer_rank(scores, &locked)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An answer that does not lock has no rank**, though every file ties
    /// it at 0; one that locks ranks as any score does.
    #[test]
    fn an_answer_that_does_not_lock_has_no_rank() {
        assert_eq!(lock_rank(&[0.0, 0.0, 0.0], &[false, true, false]), None);
        assert_eq!(lock_rank(&[0.0, 3.0, 5.0], &[false, true, false]), Some(2));
        assert_eq!(lock_rank(&[2.0, 0.0], &[false, true]), None);
    }

    /// **An answer ranks behind the files that score strictly higher**, the
    /// best of several answers counts, and a pool with none has no rank.
    #[test]
    fn an_answer_ranks_behind_the_files_above_it() {
        let scores = [0.2, 0.9, 0.5, 0.5];
        assert_eq!(answer_rank(&scores, &[false, false, true, false]), Some(2));
        assert_eq!(answer_rank(&scores, &[true, false, false, true]), Some(2));
        assert_eq!(answer_rank(&scores, &[false, true, false, false]), Some(1));
        assert_eq!(answer_rank(&scores, &[false; 4]), None);
    }

    /// **Every kind at every temperature, the hardest key at one**: 2 × 5 +
    /// 1 temperatures × 5 layer sets × 3 aggregates × raw or standardised.
    #[test]
    fn every_reading_is_listed_once() {
        let all = Reading::all();
        assert_eq!(all.len(), (2 * TEMPS.len() + 1) * LAYER_SETS.len() * 3 * 2);
        assert_eq!(all[0].name(), "mass x1 all mean");
        assert_eq!(all[1].name(), "mass x1 all z-mean");
        let max = all.iter().find(|r| r.kind == Kind::Max).unwrap();
        assert_eq!(max.name(), "max all mean");
    }
}
