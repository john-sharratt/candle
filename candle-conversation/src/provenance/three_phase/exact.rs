//! Phase 1's exact matches (`docs/provenance_selection_v2.md` §5.8): the
//! question's tokens found written, in order, in a section's. The lock reads
//! a question by its signatures and finds what is shaped like it; an
//! identifier the question names often fails to lock in the file that defines
//! it, but is written there token for token.
//!
//! A file's exact value is its best section's longest match with the
//! question, each matched question token weighted by its rarity over the pool
//! (`ln(n / (df + 1))`, floored at [`RARITY_FLOOR`]), so a match over a rare
//! identifier outweighs one over common words. Phase 1 ranks its candidates —
//! the lock's best [`EXACT_CANDIDATES`] files and the files of the question's
//! best [`EXACT_SEEDS`] rare matches anywhere in the pool — by the lock and
//! the exact value each standardised over them, the exact value weighted
//! [`EXACT_WEIGHT`] ([`joined_order`]).
//!
//! On the 102 tuning questions the weight of 2 puts an answer file among the
//! best 50 for 82 against the lock's 60, and on the held-out 128 for 100
//! against 69, ranked among each question's candidates.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use super::formulas::best_first;
use super::pool_tokens::PoolTokens;
use crate::provenance::sig_v2::token_match::{longest_match, SeedIndex};

/// The exact value's weight beside the lock, both standardised.
pub const EXACT_WEIGHT: f64 = 2.0;
/// The lock's best files phase 1 ranks again with their exact values.
pub const EXACT_CANDIDATES: usize = 300;
/// Sections a question adds to its candidates by its rare matches.
pub const EXACT_SEEDS: usize = 50;
/// A question token seeds a match when no more than this share of the pool's
/// sections holds it.
pub const EXACT_RARE: f64 = 0.01;
/// The least a matched token weighs: a token in every section still counts.
pub const RARITY_FLOOR: f32 = 0.01;

/// A candidate file and its exact value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FileExact {
    pub file: u32,
    pub value: f32,
}

/// A token's rarity over `n` sections when `df` hold it:
/// `ln(n / (df + 1))`, never below [`RARITY_FLOOR`].
pub fn rarity(df: u32, n: usize) -> f32 {
    (n as f32 / (df as f32 + 1.0)).ln().max(RARITY_FLOOR)
}

/// Each of `tokens`' rarity over `pool`.
pub fn rarities(tokens: &[u32], pool: &PoolTokens) -> Vec<f32> {
    let n = pool.tokens.len();
    tokens.iter().map(|&t| rarity(pool.df(t), n)).collect()
}

/// Each question's best [`EXACT_SEEDS`] sections of `pool` by its rare
/// matches — a match seeded at a token no more than [`EXACT_RARE`] of the
/// sections hold, grown both ways, valued by the rarities it covers — as
/// `(section, value)`, best first, a tie by section.
pub fn seed_sections(pool: &PoolTokens, questions: &[Vec<u32>]) -> Vec<Vec<(usize, f32)>> {
    let rare_at = (pool.tokens.len() as f64 * EXACT_RARE) as u32;
    let index = SeedIndex::new(questions, |t| pool.df(t) <= rare_at);
    let value: Vec<Vec<f32>> = questions.iter().map(|q| rarities(q, pool)).collect();
    let found: Vec<Vec<(usize, f32)>> = pool
        .tokens
        .par_iter()
        .enumerate()
        .map(|(s, t)| {
            index
                .best_matches(t, &value)
                .into_iter()
                .map(|(q, v, _)| (q, s, v))
                .collect::<Vec<_>>()
        })
        .fold(
            || vec![Vec::new(); questions.len()],
            |mut acc: Vec<Vec<(usize, f32)>>, hits| {
                for (q, s, v) in hits {
                    acc[q].push((s, v));
                }
                acc
            },
        )
        .reduce(
            || vec![Vec::new(); questions.len()],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    x.extend(y);
                }
                a
            },
        );
    found
        .into_iter()
        .map(|mut hits| {
            hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            hits.truncate(EXACT_SEEDS);
            hits
        })
        .collect()
}

/// The value of `q`'s longest exact match in `s`: the rarities of the
/// question rows it covers (`rarity[row]`).
pub fn match_value(q: &[u32], rarity: &[f32], s: &[u32]) -> f32 {
    rarity[longest_match(q, s).rows].iter().sum()
}

/// One question's candidates with their exact values, by file: the best
/// [`EXACT_CANDIDATES`] files by `file_locks` and the files of `seeds` (its
/// rare matches' sections). A file's value is its best section's.
/// `file_sections[f]` are file `f`'s pool sections and `section_file[s]`
/// section `s`'s file.
pub fn question_exact(
    q: &[u32],
    pool: &PoolTokens,
    file_locks: &[u32],
    section_file: &[u32],
    file_sections: &[Vec<usize>],
    seeds: &[(usize, f32)],
) -> Vec<FileExact> {
    let rarity = rarities(q, pool);
    let files: BTreeSet<u32> = best_first(file_locks)
        .into_iter()
        .take(EXACT_CANDIDATES)
        .map(|f| f as u32)
        .chain(seeds.iter().map(|&(s, _)| section_file[s]))
        .collect();
    files
        .into_par_iter()
        .map(|file| FileExact {
            file,
            value: file_sections[file as usize]
                .iter()
                .map(|&s| match_value(q, &rarity, &pool.tokens[s]))
                .fold(0.0, f32::max),
        })
        .collect()
}

/// `x` standardised: each less the mean, over the population's standard
/// deviation, never below 1e-12.
fn standardised(x: &[f64]) -> Vec<f64> {
    let n = x.len().max(1) as f64;
    let mean = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n)
        .sqrt()
        .max(1e-12);
    x.iter().map(|v| (v - mean) / sd).collect()
}

/// The candidates of `exact` with their joined scores, best first: the lock
/// (`file_locks`) and the exact value, each standardised over the
/// candidates, the exact value weighted `weight`; a tie by file.
pub fn joined_scores(file_locks: &[u32], exact: &[FileExact], weight: f64) -> Vec<(u32, f64)> {
    let lock: Vec<f64> = exact
        .iter()
        .map(|e| file_locks[e.file as usize] as f64)
        .collect();
    let value: Vec<f64> = exact.iter().map(|e| e.value as f64).collect();
    let (zl, ze) = (standardised(&lock), standardised(&value));
    let joined: BTreeMap<u32, f64> = exact
        .iter()
        .zip(zl.iter().zip(&ze))
        .map(|(e, (l, v))| (e.file, l + weight * v))
        .collect();
    let files: Vec<u32> = joined.keys().copied().collect();
    let scores: Vec<f64> = joined.values().copied().collect();
    best_first(&scores)
        .into_iter()
        .map(|i| (files[i], scores[i]))
        .collect()
}

/// The candidates of `exact`, best first by [`joined_scores`]. At `weight` 0
/// this is the lock's order.
pub fn joined_order(file_locks: &[u32], exact: &[FileExact], weight: f64) -> Vec<u32> {
    joined_scores(file_locks, exact, weight)
        .into_iter()
        .map(|(f, _)| f)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn pool(sections: &[&[u32]]) -> PoolTokens {
        PoolTokens::of(sections.iter().map(|s| Arc::new(s.to_vec())).collect())
    }

    /// **A token's rarity is the log of the pool over its sections**, never
    /// below the floor.
    #[test]
    fn a_tokens_rarity_is_floored() {
        assert_eq!(rarity(0, 100), 100f32.ln());
        assert_eq!(rarity(9, 100), 10f32.ln());
        assert_eq!(rarity(99, 100), RARITY_FLOOR);
    }

    /// **A match is valued by the rarities it covers**: question 1 2 3 4
    /// against a section holding 2 3 covers rows 1 and 2, 2 + 3.
    #[test]
    fn a_match_is_valued_by_its_rarities() {
        assert_eq!(
            match_value(&[1, 2, 3, 4], &[1.0, 2.0, 3.0, 4.0], &[9, 2, 3, 7]),
            5.0
        );
        assert_eq!(match_value(&[1], &[1.0], &[2]), 0.0);
    }

    /// **The candidates are the lock's best and the seeds' files, each valued
    /// by its best section**: four files, all among the lock's best 300, one
    /// section each but file 1 of two. Of the question 7 8 9, file 1's
    /// second section holds 7 8 and its first only 7, so it is valued by
    /// rows 0 and 1; no other file holds a question token.
    #[test]
    fn the_candidates_are_valued_by_their_best_section() {
        let p = pool(&[&[1, 2], &[7, 1], &[7, 8, 3], &[5], &[6]]);
        let section_file = [0, 1, 1, 2, 3];
        let file_sections = vec![vec![0], vec![1, 2], vec![3], vec![4]];
        let r = rarities(&[7, 8, 9], &p);
        let got = question_exact(
            &[7, 8, 9],
            &p,
            &[4, 3, 2, 1],
            &section_file,
            &file_sections,
            &[],
        );
        assert_eq!(
            got,
            vec![
                FileExact {
                    file: 0,
                    value: 0.0
                },
                FileExact {
                    file: 1,
                    value: r[0] + r[1]
                },
                FileExact {
                    file: 2,
                    value: 0.0
                },
                FileExact {
                    file: 3,
                    value: 0.0
                },
            ]
        );
    }

    /// **A rare token seeds a match, a common one does not**: over 200
    /// sections, token 5 is in one and token 6 in all; the question 5 6
    /// seeds only in section 0, which holds 5 6, valued by both rows.
    #[test]
    fn a_rare_token_seeds_a_match() {
        let mut sections: Vec<Vec<u32>> = vec![vec![6]; 200];
        sections[0] = vec![5, 6];
        let p = PoolTokens::of(sections.into_iter().map(Arc::new).collect());
        let seeds = seed_sections(&p, &[vec![5, 6], vec![6]]);
        let r = rarities(&[5, 6], &p);
        assert_eq!(seeds, vec![vec![(0, r[0] + r[1])], vec![]]);
    }

    /// **The joined order**: locks 10, 0, 5 and exact values 0, 9, 0. At
    /// weight 0 it is the lock's order. At weight 2 the locks stand at
    /// ±√1.5 and 0, the values at −1/√2, √2, −1/√2: file 1 scores
    /// −√1.5 + 2√2, file 0 √1.5 − √2, file 2 −√2, so 1, 0, 2.
    #[test]
    fn the_exact_value_reorders_the_lock() {
        let locks = [10, 0, 5];
        let exact: Vec<FileExact> = [0.0, 9.0, 0.0]
            .iter()
            .enumerate()
            .map(|(f, &v)| FileExact {
                file: f as u32,
                value: v,
            })
            .collect();
        assert_eq!(joined_order(&locks, &exact, 0.0), vec![0, 2, 1]);
        assert_eq!(joined_order(&locks, &exact, 2.0), vec![1, 0, 2]);
        assert!(joined_order(&locks, &[], 2.0).is_empty());
        let (r15, r2) = (1.5f64.sqrt(), 2f64.sqrt());
        let got = joined_scores(&locks, &exact, 2.0);
        let want = [(1, -r15 + 2.0 * r2), (0, r15 - r2), (2, -r2)];
        assert_eq!(got.len(), 3);
        for ((f, s), (wf, ws)) in got.iter().zip(want) {
            assert_eq!(*f, wf);
            assert!((s - ws).abs() < 1e-12, "{f}: {s} against {ws}");
        }
    }
}
