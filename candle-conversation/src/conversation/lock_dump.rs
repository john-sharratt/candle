//! A lock-score pass's candidates laid open for offline scoring
//! (`docs/provenance_selection_v2.md` §5.8): for each question, its rows —
//! token, scales, spreads, how common their locks are and how rare their
//! tokens — and the files a new phase-1 formula could rank: the lock's best,
//! the answers, and those holding the question's rarest tokens in order. Each
//! candidate section brings its best runs whole and its longest exact match,
//! so a formula is a computation over these, with no reading of the gallery.
//!
//! The runs are the host reference's ([`reference_locks`]) under the
//! launch's own spreads, the lock kernel's exactly.

use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;

use super::lock_check::reference_locks;
use crate::provenance::gallery_arena::HeldLockTurn;
use crate::provenance::sig_v2::lock_runs::{runs, top_distinct, Run};
use crate::provenance::sig_v2::lock_score::THETA;
use crate::provenance::sig_v2::token_match::{longest_match, ExactMatch, SeedIndex};
use crate::provenance::sig_v2::{ProbeRows, SigParams, SigRecord, SIG_LAYERS};

/// Runs a candidate section brings.
pub const DUMP_RUNS: usize = 3;
/// Sections a question adds by its rare exact matches.
pub const DUMP_EXACT: usize = 50;
/// A token seeds an exact match when no more than this share of the pool's
/// sections holds it.
pub const DUMP_RARE: f64 = 0.01;

/// One question row as the lock read it.
#[derive(Debug, Clone, PartialEq)]
pub struct DumpRow {
    pub token: u32,
    pub text: String,
    /// Its scales, two heads at each signed layer.
    pub scales: [f32; 6],
    /// Its spread at each signed layer over the pool.
    pub sd: [f32; 3],
    /// The sample sections its lock reaches θ in (`sig_v2::lock_weights`).
    pub count: u32,
    /// The pool's sections holding its token.
    pub df: u32,
}

/// One candidate section: its lock, its length, its best runs whole and its
/// longest exact match with the question.
#[derive(Debug, Clone, PartialEq)]
pub struct DumpSection {
    pub score: u32,
    pub tokens: usize,
    pub runs: Vec<Run>,
    pub exact: ExactMatch,
}

/// One candidate file: its lock and rank among the pool's files, whether it
/// answers, the value of its best rare exact match (0 when it holds none),
/// and its sections.
#[derive(Debug, Clone, PartialEq)]
pub struct DumpFile {
    pub path: String,
    pub answer: bool,
    pub score: u32,
    pub rank: usize,
    pub exact_value: f32,
    pub sections: Vec<DumpSection>,
}

/// One question's dump.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LockCandidates {
    pub rows: Vec<DumpRow>,
    pub files: Vec<DumpFile>,
}

/// The pool read for its tokens once: each section's token ids, each token's
/// sections, and each question's best rare exact matches.
pub struct PoolText {
    pub df: HashMap<u32, u32>,
    /// Per question, its best `DUMP_EXACT` sections by rare match: `(section,
    /// value)`, best first.
    pub exact: Vec<Vec<(usize, f32)>>,
}

/// A token's rarity over `n` sections, `ln(n / (df + 1))`.
pub fn rarity(df: u32, n: usize) -> f32 {
    (n as f32 / (df as f32 + 1.0)).ln()
}

/// Read `pool` for its tokens against `questions` (each its rows' tokens).
pub fn pool_text(pool: &[HeldLockTurn], questions: &[Vec<u32>]) -> PoolText {
    let tokens =
        |t: &HeldLockTurn| -> Vec<u32> { t.window.decode().iter().map(SigRecord::token).collect() };
    let df: HashMap<u32, u32> = pool
        .par_iter()
        .map(|t| tokens(t).into_iter().collect::<BTreeSet<u32>>())
        .fold(HashMap::new, |mut m: HashMap<u32, u32>, set| {
            for t in set {
                *m.entry(t).or_default() += 1;
            }
            m
        })
        .reduce(HashMap::new, |mut a, b| {
            for (t, n) in b {
                *a.entry(t).or_default() += n;
            }
            a
        });
    let n = pool.len();
    let rare_at = (n as f64 * DUMP_RARE) as u32;
    let index = SeedIndex::new(questions, |t| df.get(&t).copied().unwrap_or(0) <= rare_at);
    let value: Vec<Vec<f32>> = questions
        .iter()
        .map(|q| {
            q.iter()
                .map(|t| rarity(df.get(t).copied().unwrap_or(0), n))
                .collect()
        })
        .collect();
    let found: Vec<Vec<(usize, f32)>> = pool
        .par_iter()
        .enumerate()
        .map(|(s, t)| {
            index
                .best_matches(&tokens(t), &value)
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
    let exact = found
        .into_iter()
        .map(|mut hits| {
            hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            hits.truncate(DUMP_EXACT);
            hits
        })
        .collect();
    PoolText { df, exact }
}

/// One question as its launch read it: its rows, their tokens and texts, the
/// launch's spreads (`[row × 3 + layer]`) and sample counts for them.
pub struct DumpQuestion<'a> {
    pub rows: &'a [ProbeRows],
    pub tokens: &'a [u32],
    pub texts: Vec<String>,
    pub sd: &'a [f32],
    pub counts: &'a [u32],
}

/// The candidates of one question: the `top` best files by `own` (each pool
/// section's lock, `paths` its file), the `answers`, and the files of
/// `exact` (its best rare matches), each with every section of it.
#[allow(clippy::too_many_arguments)]
pub fn candidates(
    params: &SigParams,
    pool: &[HeldLockTurn],
    paths: &[&str],
    own: &[u32],
    q: &DumpQuestion<'_>,
    answers: &[String],
    exact: &[(usize, f32)],
    df: &HashMap<u32, u32>,
    top: usize,
) -> LockCandidates {
    // Each file's lock, its best section's, and its sections.
    let mut file_score: HashMap<&str, u32> = HashMap::new();
    let mut sections_of: HashMap<&str, Vec<usize>> = HashMap::new();
    for (s, &p) in paths.iter().enumerate() {
        let e = file_score.entry(p).or_default();
        *e = (*e).max(own[s]);
        sections_of.entry(p).or_default().push(s);
    }
    let mut ranked: Vec<(&str, u32)> = file_score.iter().map(|(&p, &s)| (p, s)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    // A file's rank: one more than the files scoring strictly above it.
    let rank_of = |score: u32| ranked.iter().take_while(|(_, s)| *s > score).count() + 1;
    let mut exact_value: HashMap<&str, f32> = HashMap::new();
    for &(s, v) in exact {
        let e = exact_value.entry(paths[s]).or_default();
        *e = e.max(v);
    }
    let mut chosen: BTreeSet<&str> = ranked.iter().take(top).map(|(p, _)| *p).collect();
    chosen.extend(
        answers
            .iter()
            .filter_map(|a| file_score.get_key_value(a.as_str()).map(|(k, _)| *k)),
    );
    chosen.extend(exact_value.keys().copied());

    let files: Vec<DumpFile> = chosen
        .into_par_iter()
        .map(|path| {
            let sections = sections_of[path]
                .iter()
                .map(|&s| {
                    let recs = pool[s].window.decode();
                    let toks: Vec<u32> = recs.iter().map(SigRecord::token).collect();
                    let locks = reference_locks(params, q.rows, &recs, q.sd);
                    DumpSection {
                        score: own[s],
                        tokens: recs.len(),
                        runs: top_distinct(runs(&locks, q.rows.len(), THETA), DUMP_RUNS),
                        exact: longest_match(q.tokens, &toks),
                    }
                })
                .collect();
            let score = file_score[path];
            DumpFile {
                path: path.to_string(),
                answer: answers.iter().any(|a| a == path),
                score,
                rank: rank_of(score),
                exact_value: exact_value.get(path).copied().unwrap_or(0.0),
                sections,
            }
        })
        .collect();

    let rows = (0..q.rows.len())
        .map(|i| {
            let r = &q.rows[i];
            let mut scales = [0f32; 6];
            for l in 0..SIG_LAYERS {
                for (h, &s) in r.scales[l].iter().take(2).enumerate() {
                    scales[l * 2 + h] = s;
                }
            }
            DumpRow {
                token: q.tokens[i],
                text: q.texts[i].clone(),
                scales,
                sd: [
                    q.sd[i * SIG_LAYERS],
                    q.sd[i * SIG_LAYERS + 1],
                    q.sd[i * SIG_LAYERS + 2],
                ],
                count: q.counts[i],
                df: df.get(&q.tokens[i]).copied().unwrap_or(0),
            }
        })
        .collect();
    LockCandidates { rows, files }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A token's rarity is the log of the pool over its sections**, one
    /// added so a token no section holds is finite.
    #[test]
    fn a_tokens_rarity_is_the_log_of_the_pool_over_its_sections() {
        assert_eq!(rarity(0, 100), 100f32.ln());
        assert_eq!(rarity(99, 100), 0.0);
        assert_eq!(rarity(9, 100), 10f32.ln());
    }
}
