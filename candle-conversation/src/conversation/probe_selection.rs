//! The selection probe (`docs/provenance_selection_v2.md` §9.10): typed
//! questions run through the three phases on the real path, answered with what
//! production places and with every phase's raw data.
//!
//! Each question is captured as [`ProbeCtx::probe_q`] captures it — its
//! signatures, raw Q and raw K. The pool is every file section with a signature
//! window, those of files no deeper than the option's limit:
//! 1. **Phase 1**, the lock kernel over the resident pool: every section's
//!    lock for every question; each question's best files
//!    (`three_phase::formulas::SHORTLIST`).
//! 2. **Phase 2**, the reverse passes over the sections of every shortlisted
//!    file, a group of questions' keys (int8 rows from their captured K)
//!    against every section the group reads in one scan: each section's
//!    summary over each of its readers' keys. A group is as many questions as
//!    keep the scan's accumulators within [`REVERSE_WIDTH`].
//! 3. **Phase 3**, on the card, over the same sections (§9.11): each
//!    section's L43 K pages — the host's copy (`three_phase::kstrip_cache`),
//!    or its stored keys read off the log's owner
//!    ([`Conversation::read_stored_chunks`]) and quantized to Q2_K — written
//!    beside its signatures where the card holds none, and every (question,
//!    section) pair of the group attended in one launch.
//!
//! What production places is then computed from that data
//! ([`crate::provenance::three_phase::place`]), and the data is the
//! [`Dump`] an offline evaluation reads. Persists nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use super::lock_ranking::{kb_depth, kb_file_path};
use super::probe_calibrations::fold_calibrations;
use super::*;
use crate::persistence::streams::StreamDecl;
use crate::provenance::gallery_arena::{
    ForwardScan, HeldLockTurn, ReverseScan, LOCK_LAUNCH_ROWS, LOCK_QUESTION_ROWS,
};
use crate::provenance::sig_v2::{active_params, live_rows, stored_probe, SigParams, SIG_LAYERS};
use crate::provenance::three_phase::attn::TEMPS;
use crate::provenance::three_phase::card::pair_attn;
use crate::provenance::three_phase::dials::Dials;
use crate::provenance::three_phase::dump::{Dump, PoolSection, QuestionDump, SectionAttn};
use crate::provenance::three_phase::formulas::FORWARD_LAYERS;
use crate::provenance::three_phase::forward::{chunks_per_layer, layer_chunks, layer_queries};
use crate::provenance::three_phase::kstrip::{kstrip_from_records, K_DIM};
use crate::provenance::three_phase::kstrip_cache::kstrips;
use crate::provenance::three_phase::place::{place, shortlist, Placement};
use crate::provenance::three_phase::reverse::ReverseShape;
use crate::provenance::ProbeBand;

/// One question, and the files that answer it, as the knowledge base names
/// them (`candle/docs/a.md`).
#[derive(Debug, Clone)]
pub struct SelectionQuestion {
    pub id: String,
    pub text: String,
    pub answers: Vec<String>,
}

/// How a selection probe runs.
#[derive(Debug, Clone)]
pub struct SelectionOptions {
    /// Tokens of the answer decoded after each captured question.
    pub decode: usize,
    /// Pool only the files no deeper than this below their repository.
    pub max_depth: Option<usize>,
    /// The settings placement is computed under; its shortlist is also how
    /// many files' sections phases 2 and 3 read, so an offline reading of the
    /// dump can take any shortlist up to it.
    pub dials: Dials,
    /// Phase 1's run threshold, in levels (`sig_v2::lock_score::THETA` in
    /// production).
    pub theta: i32,
    /// The calibration questions phase 1 locks beside each section's content
    /// (`docs/calibration_ranking.md` §5): none when absent, as production
    /// runs; every one at 0; a ranked section's best `k` at `k`, an unranked
    /// section's every one. A section's lock is then the best of its
    /// content's and its kept questions'.
    pub questions_per_section: Option<usize>,
}

/// What each step cost, in milliseconds, and how much it read.
#[derive(Debug, Clone, Default)]
pub struct SelectionTimings {
    pub capture_ms: f64,
    pub pool_ms: f64,
    pub lock_ms: f64,
    pub reverse_ms: f64,
    pub forward_ms: f64,
    /// Of phase 3: its K pages found or built on the host, and the card's
    /// launch, its K pages written included.
    pub forward_keys_ms: f64,
    pub forward_card_ms: f64,
    /// Sections whose K pages phase 3 built on the host, and whose it wrote to
    /// the card.
    pub strips_built: usize,
    pub k_written: usize,
    /// Sections phases 2 and 3 read: every section of every shortlisted file.
    pub sections: usize,
    pub tokens: usize,
    /// Calibration questions phase 1 locked beside the content.
    pub calibrations: usize,
    /// The gallery's resident bytes after phase 1.
    pub gallery_bytes: u64,
}

/// A selection probe's answer: the data, what production placed for each
/// question, and the cost.
#[derive(Debug, Clone)]
pub struct SelectionReport {
    pub dump: Dump,
    pub placements: Vec<Placement>,
    pub timings: SelectionTimings,
}

/// One captured question: its lock rows, its queries at the signed layers
/// (`[head][query][dim]`), its keys as int8 rows, and its tokens.
struct Captured {
    rows: Vec<ProbeRows>,
    queries: Vec<Vec<f32>>,
    keys: Vec<ProbeRows>,
    n: usize,
}

/// Token `t`'s K at the signed layers as the reverse passes read a key.
fn key_rows(band: &ProbeBand, params: &SigParams, t: usize) -> ProbeRows {
    let w = band.width();
    let span = band.n_kv_head * band.head_dim;
    let at = |l: usize| {
        let c = params.capture[l] as usize * span;
        &band.values[t * w + c..t * w + c + span]
    };
    live_rows(params, [at(0), at(1), at(2)])
}

/// The questions of `rows` (one count a question) cut into launches of at most
/// `limit` rows, in order.
fn launches(rows: &[usize], limit: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < rows.len() {
        let mut end = at;
        let mut sum = 0usize;
        while end < rows.len() && sum + rows[end] <= limit {
            sum += rows[end];
            end += 1;
        }
        out.push(at..end.max(at + 1));
        at = end.max(at + 1);
    }
    out
}

/// Elements each of a reverse launch's two accumulators holds at most: its
/// questions' keys × the signed layers × the sections they read × the heads.
/// A launch scores every key of its questions against every section any of
/// them reads, so the width grows with the square of the questions; 16 M is
/// 64 MB a buffer, about 16 battery questions, where all 128 at once wanted
/// 1.7 GB a buffer.
const REVERSE_WIDTH: usize = 1 << 24;

/// The questions cut into groups, in order, whose reverse launch holds at most
/// `limit` elements: `keys[q]` is question `q`'s keys, `read_by[q]` the
/// sections it reads, `per` the elements one key costs a section. A question
/// past the limit alone is its own group.
fn groups(read_by: &[Vec<usize>], keys: &[usize], per: usize, limit: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < read_by.len() {
        let mut union: BTreeSet<usize> = BTreeSet::new();
        let mut n_keys = 0usize;
        let mut end = at;
        while end < read_by.len() {
            let mut grown = union.clone();
            grown.extend(read_by[end].iter().copied());
            if end > at && (n_keys + keys[end]) * grown.len() * per > limit {
                break;
            }
            union = grown;
            n_keys += keys[end];
            end += 1;
        }
        out.push(at..end);
        at = end;
    }
    out
}

impl ProbeCtx {
    /// Run `questions` through the three phases against every file section
    /// of the knowledge base — those of files no deeper than
    /// `opts.max_depth` — and answer with the data and production's
    /// placement. A question longer than [`LOCK_QUESTION_ROWS`] tokens is
    /// refused before anything is scored.
    pub fn selection_probe(
        &self,
        questions: &[SelectionQuestion],
        opts: SelectionOptions,
    ) -> crate::Result<SelectionReport> {
        let fail = |m: String| ConversationError::Model(candle::Error::Msg(m));
        let params = active_params()
            .ok_or_else(|| fail("selection probe: no signature parameters published".into()))?;
        let mut timings = SelectionTimings::default();

        // The questions, captured.
        let t = Instant::now();
        let mut caps: Vec<Captured> = Vec::with_capacity(questions.len());
        for q in questions {
            let (capture, n) = self.probe_q(&q.text, opts.decode)?;
            if n == 0 || n > LOCK_QUESTION_ROWS || capture.sigs.len() < n {
                return Err(fail(format!(
                    "selection probe: {} is {n} tokens with {} signatures, not 1 to {} tokens",
                    q.id,
                    capture.sigs.len(),
                    LOCK_QUESTION_ROWS
                )));
            }
            let (qb, kb) = capture
                .qk
                .ok_or_else(|| fail(format!("selection probe: {} captured no Q or K", q.id)))?;
            let queries = layer_queries(&qb, params, 0..n).map_err(ConversationError::Model)?;
            if kb.tokens() < n {
                return Err(fail(format!(
                    "selection probe: {} has {} K tokens for its {n}",
                    q.id,
                    kb.tokens()
                )));
            }
            caps.push(Captured {
                rows: stored_probe(&capture.sigs[..n]),
                queries,
                keys: (0..n).map(|t| key_rows(&kb, params, t)).collect(),
                n,
            });
        }
        timings.capture_ms = t.elapsed().as_secs_f64() * 1e3;

        // The pool: every file section with a window, and its file.
        let t = Instant::now();
        let (pool, paths): (Vec<HeldLockTurn>, Vec<String>) = {
            let view = self.substrate.read();
            view.all_streams()
                .filter_map(|(sid, e)| {
                    let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
                        return None;
                    };
                    let path = kb_file_path(&d.debug_name)?.to_string();
                    if opts.max_depth.is_some_and(|m| kb_depth(&path) > m) {
                        return None;
                    }
                    let window = view.wide_sig_window(sid)?;
                    Some((HeldLockTurn { sid, window }, path))
                })
                .unzip()
        };
        // Phase 1's calibration entries: each kept question of each section,
        // and the pool section it is.
        let (cal_pool, cal_owner) = match opts.questions_per_section {
            None => (Vec::new(), Vec::new()),
            Some(k) => self.calibration_entries(&pool, k),
        };
        timings.calibrations = cal_pool.len();
        let files: Vec<String> = paths
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let file_of: BTreeMap<&str, u32> = files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_str(), i as u32))
            .collect();
        let sections: Vec<PoolSection> = pool
            .iter()
            .zip(&paths)
            .map(|(t, p)| PoolSection {
                file: file_of[p.as_str()],
                tokens: t.window.len() as u32,
            })
            .collect();
        timings.pool_ms = t.elapsed().as_secs_f64() * 1e3;

        // Phase 1: every section's lock — the best of its content's and its
        // kept questions' — launches of as many questions as fit.
        let t = Instant::now();
        let mut locks: Vec<Vec<u32>> = Vec::with_capacity(caps.len());
        let counts: Vec<usize> = caps.iter().map(|c| c.n).collect();
        let lock_pool: Vec<HeldLockTurn> = pool.iter().chain(&cal_pool).cloned().collect();
        let n_lock = lock_pool.len();
        for batch in launches(&counts, LOCK_LAUNCH_ROWS) {
            let rows: Vec<ProbeRows> = caps[batch.clone()]
                .iter()
                .flat_map(|c| c.rows.iter().cloned())
                .collect();
            let (tx, rx) = flume::bounded(1);
            self.scheduler_tx
                .send(SchedulerRequest::ArenaLockScore {
                    pool: lock_pool.clone(),
                    rows,
                    q_rows: counts[batch.clone()].to_vec(),
                    theta: opts.theta,
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            let scores = replied(&rx)
                .map_err(|_| ConversationError::SchedulerGone)?
                .map_err(fail)?;
            timings.gallery_bytes = scores.gallery_bytes;
            for k in 0..batch.len() {
                let row = &scores.scores[k * n_lock..(k + 1) * n_lock];
                locks.push(fold_calibrations(row, pool.len(), &cal_owner));
            }
        }
        timings.lock_ms = t.elapsed().as_secs_f64() * 1e3;

        let mut dump = Dump {
            n_kv_head: params.n_kv_head as u32,
            head_dim: params.head_dim as u32,
            files,
            sections,
            questions: Vec::with_capacity(caps.len()),
        };
        // Each question's sections: every section of its shortlisted files.
        let mut by_file: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (s, sec) in dump.sections.iter().enumerate() {
            by_file.entry(sec.file).or_default().push(s);
        }
        let read_by: Vec<Vec<usize>> = locks
            .iter()
            .map(|l| {
                shortlist(&dump, l, opts.dials.shortlist)
                    .iter()
                    .flat_map(|f| by_file[f].iter().copied())
                    .collect()
            })
            .collect();
        let union: BTreeSet<usize> = read_by.iter().flatten().copied().collect();
        timings.sections = union.len();
        timings.tokens = union
            .iter()
            .map(|&s| dump.sections[s].tokens as usize)
            .sum();

        let layer = FORWARD_LAYERS[0];
        let kv_layer = params.capture[layer] as usize;
        let nh = params.n_kv_head;
        if params.head_dim != K_DIM {
            return Err(fail(format!(
                "selection probe: phase 3's K pages hold heads of {K_DIM} dims, not {}",
                params.head_dim
            )));
        }
        let all_temps: Vec<usize> = (0..TEMPS.len()).collect();
        let built = AtomicUsize::new(0);
        let mut reverse: Vec<Vec<SectionAttn>> = Vec::with_capacity(caps.len());
        let mut forward: Vec<Vec<SectionAttn>> = Vec::with_capacity(caps.len());
        // Phases 2 and 3 a group of questions at a time, each group's reverse
        // accumulators within `REVERSE_WIDTH`.
        for group in groups(&read_by, &counts, SIG_LAYERS * nh, REVERSE_WIDTH) {
            let read = &read_by[group.clone()];
            let group_caps = &caps[group.clone()];
            let union: Vec<usize> = read
                .iter()
                .flatten()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let turn_of: BTreeMap<usize, usize> =
                union.iter().enumerate().map(|(i, &s)| (s, i)).collect();
            let group_pool: Vec<HeldLockTurn> = union.iter().map(|&s| pool[s].clone()).collect();

            // Phase 2: the group's keys against every section it reads, one scan.
            let t = Instant::now();
            let mut key_at = Vec::with_capacity(group_caps.len());
            let mut keys: Vec<ProbeRows> = Vec::new();
            for c in group_caps {
                key_at.push(keys.len()..keys.len() + c.n);
                keys.extend(c.keys.iter().cloned());
            }
            let (tx, rx) = flume::bounded(1);
            self.scheduler_tx
                .send(SchedulerRequest::ArenaReverse {
                    pool: group_pool.clone(),
                    keys,
                    temps: TEMPS.to_vec(),
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            let scan: ReverseScan = replied(&rx)
                .map_err(|_| ConversationError::SchedulerGone)?
                .map_err(fail)?;
            let shape = ReverseShape {
                max: &scan.max,
                sums: &scan.sums,
                temps: &all_temps,
                keys: key_at.last().map_or(0, |r| r.end),
                turns: union.len(),
                heads: nh,
            };
            reverse.extend(read.iter().zip(&key_at).map(|(sections, keys)| {
                sections
                    .iter()
                    .map(|&s| SectionAttn {
                        section: s as u32,
                        attn: shape.summary(
                            keys.clone(),
                            turn_of[&s],
                            dump.sections[s].tokens as usize,
                        ),
                    })
                    .collect::<Vec<_>>()
            }));
            timings.reverse_ms += t.elapsed().as_secs_f64() * 1e3;

            // Phase 3 on the card: every section's L43 K pages — the host's
            // copy, or read off the log and quantized — then every (question,
            // section) pair of the group in one launch.
            let t = Instant::now();
            let strips: Vec<Arc<Vec<u8>>> = union
                .par_iter()
                .map(|&s| -> crate::Result<Arc<Vec<u8>>> {
                    let turn = &pool[s];
                    let fingerprint = turn.window.fingerprint();
                    if let Some(strip) = kstrips().get(turn.sid, fingerprint) {
                        return Ok(strip);
                    }
                    let tokens = dump.sections[s].tokens as usize;
                    if tokens == 0 {
                        return Ok(Arc::new(Vec::new()));
                    }
                    let counts: Vec<u64> = self
                        .substrate
                        .read()
                        .stream_of(turn.sid)
                        .map(|e| e.chunks.values().map(|c| c.token_count).collect())
                        .unwrap_or_default();
                    let cpl = chunks_per_layer(&counts, tokens).ok_or_else(|| {
                        fail(format!(
                            "selection probe: stream {}'s chunks never cover its {tokens} tokens",
                            turn.sid.0
                        ))
                    })?;
                    let records = self
                        .substrate
                        .read_stored_chunks(turn.sid, layer_chunks(kv_layer, cpl))?;
                    let strip = kstrip_from_records(&records, nh, tokens)
                        .map_err(ConversationError::Model)?;
                    built.fetch_add(1, Ordering::Relaxed);
                    Ok(kstrips().put(turn.sid, fingerprint, strip))
                })
                .collect::<crate::Result<_>>()?;
            timings.forward_keys_ms += t.elapsed().as_secs_f64() * 1e3;
            // The group's queries at the layer, `[row][head][dim]`.
            let rows: usize = group_caps.iter().map(|c| c.n).sum();
            let mut queries: Vec<f32> = Vec::with_capacity(rows * nh * K_DIM);
            for c in group_caps {
                let at_layer = &c.queries[layer];
                for i in 0..c.n {
                    for h in 0..nh {
                        queries.extend_from_slice(&at_layer[(h * c.n + i) * K_DIM..][..K_DIM]);
                    }
                }
            }
            let pairs: Vec<(usize, usize)> = read
                .iter()
                .enumerate()
                .flat_map(|(qi, sections)| {
                    let turn_of = &turn_of;
                    sections.iter().map(move |&s| (qi, turn_of[&s]))
                })
                .collect();
            let t_card = Instant::now();
            let (tx, rx) = flume::bounded(1);
            self.scheduler_tx
                .send(SchedulerRequest::ArenaForward {
                    pool: group_pool,
                    strips,
                    queries,
                    q_rows: counts[group.clone()].to_vec(),
                    pairs,
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            let scan: ForwardScan = replied(&rx)
                .map_err(|_| ConversationError::SchedulerGone)?
                .map_err(fail)?;
            timings.forward_card_ms += t_card.elapsed().as_secs_f64() * 1e3;
            timings.k_written += scan.k_written;
            let mut answers = scan.pairs.iter();
            forward.extend(read.iter().zip(group_caps).map(|(sections, c)| {
                sections
                    .iter()
                    .zip(answers.by_ref())
                    .map(|(&s, pair)| SectionAttn {
                        section: s as u32,
                        attn: pair_attn(
                            pair,
                            c.n,
                            nh,
                            dump.sections[s].tokens as usize,
                            layer,
                            SIG_LAYERS,
                        ),
                    })
                    .collect::<Vec<_>>()
            }));
            timings.forward_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        timings.strips_built = built.into_inner();

        for (((q, c), l), (rev, fwd)) in questions
            .iter()
            .zip(&caps)
            .zip(locks)
            .zip(reverse.into_iter().zip(forward))
        {
            dump.questions.push(QuestionDump {
                id: q.id.clone(),
                answers: q.answers.clone(),
                tokens: c.n as u32,
                locks: l,
                reverse: rev,
                forward: fwd,
                placed: Vec::new(),
            });
        }
        let placements: Vec<Placement> = dump
            .questions
            .iter()
            .map(|q| place(&dump, q, &opts.dials))
            .collect();
        for (q, p) in dump.questions.iter_mut().zip(&placements) {
            q.placed = p.placed.clone();
        }
        Ok(SelectionReport {
            dump,
            placements,
            timings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Questions go in launches of as many as fit**: rows 40, 50, 30 and
    /// 70 under a limit of 100 are [0, 1], [2, 3]; one alone past the limit
    /// is its own launch.
    #[test]
    fn questions_go_in_launches_of_as_many_as_fit() {
        assert_eq!(launches(&[40, 50, 30, 70], 100), vec![0..2, 2..4]);
        assert_eq!(launches(&[120, 10], 100), vec![0..1, 1..2]);
        assert!(launches(&[], 100).is_empty());
    }

    /// **A group's width is its keys × the union of its sections**: questions
    /// of 2 keys reading {0,1}, {1,2} and {3} under 12 are [0, 1] (4 keys × 3
    /// sections) and [2]; a question alone past the limit is its own group.
    #[test]
    fn a_groups_width_is_its_keys_times_its_sections() {
        let read_by = vec![vec![0, 1], vec![1, 2], vec![3]];
        assert_eq!(groups(&read_by, &[2, 2, 2], 1, 12), vec![0..2, 2..3]);
        assert_eq!(groups(&read_by, &[2, 2, 2], 1, 1), vec![0..1, 1..2, 2..3]);
        assert_eq!(groups(&read_by, &[2, 2, 2], 2, 12), vec![0..1, 1..2, 2..3]);
        assert!(groups(&[], &[], 1, 12).is_empty());
    }
}
