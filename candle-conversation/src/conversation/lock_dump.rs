//! A lock-score pass's candidates laid open for offline scoring
//! (`docs/provenance_selection_v2.md` §5.8): for each question, its rows —
//! token, scales, spreads, how common their locks are and how rare their
//! tokens — and the files a new phase-1 formula could rank: the lock's best,
//! the answers, and those holding the question's rarest tokens in order. Each
//! candidate section brings its best runs whole and its longest exact match,
//! so a formula is a computation over these, with no reading of the gallery.
//!
//! The runs are the host reference's ([`reference_locks`]) under the
//! launch's own spreads, the lock kernel's exactly: over each section's tokens
//! the lock's keep kept, a run's tokens counted among them. A section's exact
//! match reads every token, as phase 1's exact matches do.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use rayon::prelude::*;

use super::lock_check::{kept_records, reference_locks};
use crate::provenance::gallery_arena::{HeldLockTurn, KeepMask};
use crate::provenance::sig_v2::lock_runs::{runs, top_distinct, Run};
use crate::provenance::sig_v2::lock_score::THETA;
use crate::provenance::sig_v2::token_match::{longest_match, ExactMatch};
use crate::provenance::sig_v2::{ProbeRows, SigParams, SigRecord, SIG_LAYERS};
use crate::provenance::three_phase::exact::seed_sections;
use crate::provenance::three_phase::pool_tokens::pool_tokens;

/// Runs a candidate section brings.
pub const DUMP_RUNS: usize = 3;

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

/// The pool read for its tokens once: each token's sections, and each
/// question's best rare exact matches.
pub struct PoolText {
    pub df: HashMap<u32, u32>,
    /// Per question, its best sections by rare match: `(section, value)`,
    /// best first (`three_phase::exact::seed_sections`).
    pub exact: Vec<Vec<(usize, f32)>>,
}

/// Read `pool` for its tokens against `questions` (each its rows' tokens), as
/// phase 1's exact matches read it.
pub fn pool_text(pool: &[HeldLockTurn], questions: &[Vec<u32>]) -> PoolText {
    let tokens = pool_tokens(pool);
    PoolText {
        exact: seed_sections(&tokens, questions),
        df: tokens.df.clone(),
    }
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
/// section's lock, `paths` its file, `kept` the tokens the launch read of
/// it), the `answers`, and the files of `exact` (its best rare matches), each
/// with every section of it.
#[allow(clippy::too_many_arguments)]
pub fn candidates(
    params: &SigParams,
    pool: &[HeldLockTurn],
    kept: &[Arc<KeepMask>],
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
                    let read = kept_records(&recs, &kept[s]);
                    let locks = reference_locks(params, q.rows, &read, q.sd);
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
