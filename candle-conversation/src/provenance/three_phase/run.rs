//! The three phases run over captured questions against the knowledge base
//! (`docs/provenance_selection_v2.md` §9.10): what the live first reading
//! selects by and what the selection probe answers with are one computation.
//!
//! 1. **Phase 1**, the lock kernel over the pool, each section read as the
//!    tokens [`LOCK_KEEP`] keeps: every section's lock for every question;
//!    then on the host each question's candidates valued by its tokens found
//!    written in them ([`super::exact`]), and its best files by both
//!    ([`Dials::shortlist`]).
//! 2. **Phase 2**, the reverse passes over the sections of every shortlisted
//!    file, a group of questions' keys against every section the group reads
//!    in one scan, the sections staged whole for it. A group is as many
//!    questions as keep the scan's accumulators within [`REVERSE_WIDTH`].
//! 3. **Phase 3**, on the card (§9.11), over the sections of each question's
//!    files the cut keeps ([`phase3_files`]): each section's index page, held or
//!    read off the log ([`Conversation::read_index_page`]), its keys staged for
//!    the launch, and the blocks each question's own index queries choose of its
//!    candidates counted, a launch a layer.
//!
//! What production places is then computed from that data ([`place`]).
//! The launches go through [`PhaseLaunches`]: on the scheduler thread the
//! arena runs them in place, and a caller off it sends each one there.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::time::Instant;

use candle_transformers::models::hit_layers::KeptQueries;
use rayon::prelude::*;

use super::attn::TEMPS;
use super::dials::Dials;
use super::dump::{Dump, PoolSection, QuestionDump, SectionAttn, SectionRead, UNTYPED};
use super::exact::{question_exact, seed_sections, FileExact};
use super::formulas::{file_locks, LOCK_KEEP};
use super::index_reading::{layer_keys, IndexReading};
use super::place::{phase3_files, place_from, Placement, Pool};
use super::pool_tokens::pool_tokens;
use super::reverse::ReverseShape;
use crate::conversation::lock_ranking::{kb_depth, kb_file_path};
use crate::error::ConversationError;
use crate::files::member_name;
use crate::persistence::streams::{StreamDecl, StreamId};
use crate::projection::Conversation;
use crate::provenance::gallery_arena::{
    GalleryArena, HeldLockTurn, IndexScan, IndexStage, Keep, LayerQueries, LockScores, LockTurn,
    ReverseScan, ReverseStage, SectionIndex, INDEX_ROW, LOCK_LAUNCH_ROWS, LOCK_QUESTION_ROWS,
};
use crate::provenance::probe_q::ProbeBand;
use crate::provenance::sig_v2::{live_rows, SigParams, SIG_LAYERS};
use crate::provenance::ProbeRows;
use crate::working_set::TypeShares;

/// The launches the three phases make on the gallery, each error as its text.
pub trait PhaseLaunches {
    /// [`GalleryArena::lock_scores`] over `pool`, each turn read as the
    /// tokens `keep` keeps.
    fn lock(
        &self,
        pool: Vec<HeldLockTurn>,
        rows: Vec<ProbeRows>,
        q_rows: Vec<usize>,
        theta: i32,
        beta: f64,
        keep: Keep,
    ) -> Result<LockScores, String>;

    /// [`GalleryArena::reverse_scan`] over `pool`.
    fn reverse(
        &self,
        pool: Vec<HeldLockTurn>,
        keys: Vec<ProbeRows>,
        temps: Vec<f32>,
    ) -> Result<ReverseScan, String>;

    /// [`GalleryArena::index_scan`] over the sections `stage` was laid for.
    fn index(
        &self,
        stage: IndexStage,
        queries: Vec<Vec<LayerQueries>>,
        reads: Vec<Vec<usize>>,
    ) -> Result<IndexScan, String>;
}

impl PhaseLaunches for GalleryArena {
    fn lock(
        &self,
        pool: Vec<HeldLockTurn>,
        rows: Vec<ProbeRows>,
        q_rows: Vec<usize>,
        theta: i32,
        beta: f64,
        keep: Keep,
    ) -> Result<LockScores, String> {
        let turns: Vec<LockTurn<'_>> = pool.iter().map(HeldLockTurn::view).collect();
        self.lock_scores(&turns, &rows, &q_rows, theta, beta, keep)
            .map_err(|e| format!("{e:#}"))
    }

    fn reverse(
        &self,
        pool: Vec<HeldLockTurn>,
        keys: Vec<ProbeRows>,
        temps: Vec<f32>,
    ) -> Result<ReverseScan, String> {
        let turns: Vec<LockTurn<'_>> = pool.iter().map(HeldLockTurn::view).collect();
        let stage = ReverseStage::lay(&turns);
        self.reverse_scan(&turns, &keys, &temps, &stage)
            .map_err(|e| format!("{e:#}"))
    }

    fn index(
        &self,
        stage: IndexStage,
        queries: Vec<Vec<LayerQueries>>,
        reads: Vec<Vec<usize>>,
    ) -> Result<IndexScan, String> {
        self.index_scan(&stage, &queries, &reads)
            .map_err(|e| format!("{e:#}"))
    }
}

/// What each step cost, in milliseconds, and how much it read.
#[derive(Debug, Clone, Default)]
pub struct SelectionTimings {
    pub capture_ms: f64,
    pub pool_ms: f64,
    pub lock_ms: f64,
    /// Of phase 1, as its launches report them: the turns locked (the pool's
    /// and the calibrations'), those made resident for it and their bytes,
    /// and the time making them resident, building its tables and in its
    /// kernels. What `lock_ms` holds beyond these three is waiting for the
    /// thread the launches run on.
    pub lock_turns: usize,
    pub lock_uploaded_turns: usize,
    pub lock_uploaded_bytes: u64,
    pub lock_ensure_ms: f64,
    pub lock_tables_ms: f64,
    pub lock_kernel_ms: f64,
    /// Phase 1's exact matches: the pool's tokens, read or held, and every
    /// question's candidates valued.
    pub exact_ms: f64,
    pub reverse_ms: f64,
    pub index_ms: f64,
    /// Of phase 3: its sections' index pages found or read, their keys laid,
    /// and the card's launches with their upload. What `index_ms` holds beyond
    /// these is waiting for the thread the launches run on.
    pub index_read_ms: f64,
    pub index_lay_ms: f64,
    pub index_card_ms: f64,
    /// Sections phase 2 read: every section of every shortlisted file.
    pub sections: usize,
    pub tokens: usize,
    /// Sections phase 3 read: those of the files each question's cut keeps.
    pub index_sections: usize,
    /// Calibration questions phase 1 locked beside the content.
    pub calibrations: usize,
    /// The gallery's resident bytes after phase 1.
    pub gallery_bytes: u64,
}

/// One captured question: its lock rows, its index queries at the layers the
/// model kept them of, its keys as int8 rows, its token ids, and how many
/// tokens it is.
///
/// Phase 1 reads `rows` and `tokens`, phase 2 `keys`, `n` of them, and phase 3
/// `queries`: at most a row a token, in token order, and no layer at all for a
/// question the model kept none of. A question's own window fills all four. A
/// reasoning window ([`Self::reasoning`]) brings its own `rows` and `tokens`
/// to phase 1 and keeps the question's keys and queries, since phase 2 reads
/// the question window only (`docs/provenance_selection_v2.md` §3.1).
#[derive(Clone)]
pub struct Captured {
    pub rows: Vec<ProbeRows>,
    pub queries: Vec<LayerQueries>,
    pub keys: Vec<ProbeRows>,
    pub tokens: Vec<u32>,
    pub n: usize,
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

/// The queries `kept` holds of a question of `n` tokens that `after` tokens
/// follow in what its slot has read: the kept rows run to the newest of those.
pub fn question_queries(kept: &[KeptQueries], n: usize, after: usize) -> Vec<LayerQueries> {
    kept.iter()
        .filter(|k| k.width == INDEX_ROW)
        .filter_map(|k| {
            let end = (k.positions.last()? + 1).checked_sub(after)?;
            let start = end.saturating_sub(n);
            let values: Vec<f32> = k
                .positions
                .iter()
                .zip(k.values.chunks_exact(k.width))
                .filter(|(p, _)| (start..end).contains(p))
                .flat_map(|(_, row)| row.iter().copied())
                .collect();
            (!values.is_empty()).then_some(LayerQueries {
                layer: k.layer as u32,
                values,
            })
        })
        .collect()
}

impl Captured {
    /// The question at `tokens` of a capture: its lock `rows` and its raw `k`
    /// band, one entry a token of the capture, each reaching past
    /// `tokens.end`, its index `queries` ([`question_queries`]), and `ids`, its
    /// token ids, one a token of the question.
    pub fn of(
        rows: &[ProbeRows],
        k: &ProbeBand,
        queries: Vec<LayerQueries>,
        params: &SigParams,
        tokens: Range<usize>,
        ids: &[u32],
    ) -> candle::Result<Self> {
        let end = tokens.end;
        if tokens.is_empty() || rows.len() < end || k.tokens() < end {
            candle::bail!(
                "a question at tokens {tokens:?} holds {} lock rows and {} K tokens",
                rows.len(),
                k.tokens()
            );
        }
        if ids.len() != tokens.len() {
            candle::bail!(
                "a question at tokens {tokens:?} has {} token ids",
                ids.len()
            );
        }
        Ok(Captured {
            queries,
            keys: tokens.clone().map(|t| key_rows(k, params, t)).collect(),
            rows: rows[tokens.clone()].to_vec(),
            tokens: ids.to_vec(),
            n: tokens.len(),
        })
    }

    /// This question read behind the last `take` tokens of the one `earlier`
    /// read before it: what a short question is ranked by
    /// (`question_window::borrowed`). Tokens keep the order they were asked in.
    /// Its index queries are joined at the layers both hold; a question that
    /// holds none reads by the earlier one's.
    pub fn behind(self, earlier: &Captured, take: usize) -> candle::Result<Self> {
        if take == 0 {
            return Ok(self);
        }
        if take > earlier.n || take > earlier.keys.len() {
            candle::bail!(
                "a question borrows {take} tokens of an earlier one of {}",
                earlier.n
            );
        }
        let from = earlier.n - take;
        let queries = earlier
            .queries
            .iter()
            .filter_map(|e| {
                let own = self.queries.iter().find(|q| q.layer == e.layer);
                if own.is_none() && !self.queries.is_empty() {
                    return None;
                }
                let mut values = e.values[e.rows().saturating_sub(take) * INDEX_ROW..].to_vec();
                values.extend(own.into_iter().flat_map(|q| &q.values));
                Some(LayerQueries {
                    layer: e.layer,
                    values,
                })
            })
            .collect::<Vec<_>>();
        let queries = match queries.is_empty() {
            true => self.queries,
            false => queries,
        };
        let joined = |e: &[ProbeRows], own: Vec<ProbeRows>| {
            let mut out = e[from..].to_vec();
            out.extend(own);
            out
        };
        let mut tokens = earlier.tokens[from..].to_vec();
        tokens.extend(self.tokens);
        Ok(Captured {
            rows: joined(&earlier.rows, self.rows),
            keys: joined(&earlier.keys, self.keys),
            queries,
            tokens,
            n: take + self.n,
        })
    }

    /// `question` read by a window of its reasoning: phase 1 locks and
    /// matches the window's `rows` and token `ids`, and phases 2 and 3 attend
    /// with the question's keys and queries. The rows and ids are one each a
    /// token of the window, at most [`LOCK_QUESTION_ROWS`] of them.
    pub fn reasoning(
        question: &Captured,
        rows: Vec<ProbeRows>,
        ids: Vec<u32>,
    ) -> candle::Result<Self> {
        if rows.is_empty() || rows.len() > LOCK_QUESTION_ROWS || rows.len() != ids.len() {
            candle::bail!(
                "a reasoning window of {} rows and {} token ids: one each a token, 1 to {LOCK_QUESTION_ROWS}",
                rows.len(),
                ids.len()
            );
        }
        Ok(Captured {
            rows,
            tokens: ids,
            ..question.clone()
        })
    }
}

/// The questions of `rows` (one count a question) cut into launches of at most
/// `limit` rows, in order.
pub(crate) fn launches(rows: &[usize], limit: usize) -> Vec<Range<usize>> {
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
pub(crate) fn groups(
    read_by: &[Vec<usize>],
    keys: &[usize],
    per: usize,
    limit: usize,
) -> Vec<Range<usize>> {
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

/// The knowledge base as phase 1 reads it: every file section with a
/// signature window, each one's file, and each one's member name
/// (`files::names::chunk_name`), by which the files set names its sections;
/// with the working set's declared types (`working_set::TypeShares`), each
/// one's most of the budget as `max_share × 1000`, and each
/// section's file's type, an index into them or [`UNTYPED`].
pub struct KbPool {
    pub turns: Vec<HeldLockTurn>,
    pub paths: Vec<String>,
    pub names: Vec<String>,
    pub types: Vec<u32>,
    pub section_types: Vec<u32>,
}

impl KbPool {
    /// Which sections are of files `reads` takes, by their path.
    pub fn read_by(&self, reads: impl Fn(&str) -> bool + Sync) -> Vec<bool> {
        self.paths.par_iter().map(|p| reads(p)).collect()
    }

    /// The pool of the sections `kept` marks alone.
    pub fn of(&self, kept: &[bool]) -> KbPool {
        fn only<T: Clone>(all: &[T], kept: &[bool]) -> Vec<T> {
            let marked = all.iter().zip(kept).filter(|(_, &k)| k);
            marked.map(|(t, _)| t.clone()).collect()
        }
        KbPool {
            turns: only(&self.turns, kept),
            paths: only(&self.paths, kept),
            names: only(&self.names, kept),
            types: self.types.clone(),
            section_types: only(&self.section_types, kept),
        }
    }
}

/// Each of `paths`' type under `declared`, an index into its types, or
/// [`UNTYPED`] — every path when none are declared.
pub fn path_types(paths: &[String], declared: Option<&TypeShares>) -> Vec<u32> {
    paths
        .par_iter()
        .map(|p| {
            declared
                .and_then(|t| t.classify(p))
                .map_or(UNTYPED, |c| u32::from(c.id))
        })
        .collect()
}

/// Phase 1.5: what stored conversations make of phase 1's pool
/// (`docs/conversation_experience.md` §8).
pub trait Reshape: Sync {
    /// The pool phases 2 and 3 read for `question` in place of `pool`, whose files
    /// are indices into `files`.
    fn reshape(&self, question: &Captured, pool: &Pool, files: &[String]) -> Pool;
}

/// One question as the phases are asked it: its id and the files that
/// answer it, both carried into the dump.
#[derive(Debug, Clone, Default)]
pub struct Asked {
    pub id: String,
    pub answers: Vec<String>,
    /// Files phases 2 and 3 read for it whatever phase 1 thinks of them, so a
    /// dump holds what a candidate found another way would have scored
    /// (`docs/conversation_experience.md` §8.5). They are in no shortlist and
    /// change nothing production places.
    pub also: Vec<String>,
}

/// Phase 1's calibration entries: each kept question of each section, and the
/// pool section it is; none locks the content alone.
#[derive(Default)]
pub struct CalibrationEntries {
    pub turns: Vec<HeldLockTurn>,
    pub owner: Vec<usize>,
}

/// A question's locks over the content pool: the first `n_content` of `row`
/// are the content sections', each one after them a calibration question's,
/// `owner[j]` the content section question `j` is; each section keeps the
/// best of its own and its questions'.
pub fn fold_calibrations(row: &[u32], n_content: usize, owner: &[usize]) -> Vec<u32> {
    let mut out = row[..n_content].to_vec();
    for (j, &s) in owner.iter().enumerate() {
        out[s] = out[s].max(row[n_content + j]);
    }
    out
}

impl Conversation {
    /// Every section of the knowledge base a live file record names
    /// (`Substrate::recorded_section_streams`) with a signature window over
    /// K/V that reads whole (`Substrate::readable_sig_window`), of files no
    /// deeper than `max_depth` below their repository. A version the ingest
    /// replaced keeps its streams but not its record, so it never competes
    /// with — or is placed beside — the version that replaced it; nor does a
    /// file's earlier seal at addresses its record no longer names. A
    /// section's type is its file's, by its path (`<repo>/<path>`, the
    /// subject a type's patterns match), under the types the engine installed
    /// (`Substrate::working_set_type_shares`); none are declared before then.
    pub fn kb_pool(&self, max_depth: Option<usize>) -> KbPool {
        let view = self.read();
        // The sections as the records name them, in an order of their own: a
        // question waits for this before its first word, and the store holds
        // many streams of conversations beside each section.
        let mut recorded: Vec<StreamId> = view.recorded_section_streams().into_iter().collect();
        recorded.sort_unstable_by_key(|sid| sid.0);
        let declared = view.working_set_type_shares();
        let types: Vec<u32> = declared
            .map(|t| t.per_mille().into_iter().map(u32::from).collect())
            .unwrap_or_default();
        // A section's window is read by walking its chunks: each on a thread
        // of the pool.
        let held: Vec<(HeldLockTurn, (String, String))> = recorded
            .par_iter()
            .filter_map(|&sid| {
                let Some(StreamDecl::PromptSection(d)) = view.stream_of(sid)?.decl.as_ref() else {
                    return None;
                };
                let path = kb_file_path(&d.debug_name)?.to_string();
                let name = member_name(&d.debug_name)?.to_string();
                if max_depth.is_some_and(|m| kb_depth(&path) > m) {
                    return None;
                }
                let window = view.readable_sig_window(sid)?;
                Some((HeldLockTurn { sid, window }, (path, name)))
            })
            .collect();
        let (turns, (paths, names)): (Vec<HeldLockTurn>, (Vec<String>, Vec<String>)) =
            held.into_iter().unzip();
        let section_types = path_types(&paths, declared);
        KbPool {
            turns,
            paths,
            names,
            types,
            section_types,
        }
    }

    /// Run `caps` — asked as `asked` — through the three phases against
    /// `pool`, phase 1 locking `cal`'s questions beside the content at run
    /// threshold `theta`, each row weighted by how common it is at `beta`,
    /// and answer with the data and what `dials` place for each question.
    /// `experience[q]` is what question `q` draws on, none past its end. What
    /// a question is answered does not depend on the others run with it: its
    /// rows are weighted among themselves, and the pool is the same.
    /// `timings` gathers the cost.
    #[allow(clippy::too_many_arguments)]
    pub fn three_phases(
        &self,
        caps: &[Captured],
        asked: &[Asked],
        pool: &KbPool,
        cal: &CalibrationEntries,
        dials: &Dials,
        theta: i32,
        beta: f64,
        params: &SigParams,
        launches_to: &dyn PhaseLaunches,
        experience: &[Option<&dyn Reshape>],
        timings: &mut SelectionTimings,
    ) -> crate::Result<(Dump, Vec<Placement>)> {
        let fail = |m: String| ConversationError::Model(candle::Error::Msg(m));
        let t = Instant::now();
        timings.calibrations = cal.turns.len();
        let files: Vec<String> = pool
            .paths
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
        // The files each question is asked to read besides its shortlist's.
        let also: Vec<BTreeSet<u32>> = asked
            .iter()
            .map(|a| {
                a.also
                    .iter()
                    .filter_map(|p| file_of.get(p.as_str()).copied())
                    .collect()
            })
            .collect();
        let sections: Vec<PoolSection> = pool
            .turns
            .iter()
            .zip(&pool.paths)
            .map(|(t, p)| PoolSection {
                file: file_of[p.as_str()],
                tokens: t.window.len() as u32,
            })
            .collect();
        let mut file_types = vec![UNTYPED; files.len()];
        for (s, &t) in sections.iter().zip(&pool.section_types) {
            file_types[s.file as usize] = t;
        }
        timings.pool_ms += t.elapsed().as_secs_f64() * 1e3;

        // Phase 1: every section's lock — the best of its content's and its
        // kept questions' — launches of as many questions as fit.
        let t = Instant::now();
        let mut locks: Vec<Vec<u32>> = Vec::with_capacity(caps.len());
        // Phase 1 reads each question's rows, phases 2 and 3 its keys.
        let lock_counts: Vec<usize> = caps.iter().map(|c| c.rows.len()).collect();
        let counts: Vec<usize> = caps.iter().map(|c| c.n).collect();
        let lock_pool: Vec<HeldLockTurn> = pool.turns.iter().chain(&cal.turns).cloned().collect();
        let n_lock = lock_pool.len();
        timings.lock_turns = n_lock;
        for batch in launches(&lock_counts, LOCK_LAUNCH_ROWS) {
            let rows: Vec<ProbeRows> = caps[batch.clone()]
                .iter()
                .flat_map(|c| c.rows.iter().cloned())
                .collect();
            let scores = launches_to
                .lock(
                    lock_pool.clone(),
                    rows,
                    lock_counts[batch.clone()].to_vec(),
                    theta,
                    beta,
                    LOCK_KEEP,
                )
                .map_err(fail)?;
            timings.gallery_bytes = scores.gallery_bytes;
            timings.lock_uploaded_turns += scores.uploaded_turns;
            timings.lock_uploaded_bytes += scores.uploaded_bytes;
            timings.lock_ensure_ms += scores.ensure_ms;
            timings.lock_tables_ms += scores.tables_ms;
            timings.lock_kernel_ms += scores.kernel_ms;
            for k in 0..batch.len() {
                let row = &scores.scores[k * n_lock..(k + 1) * n_lock];
                locks.push(fold_calibrations(row, pool.turns.len(), &cal.owner));
            }
        }
        timings.lock_ms += t.elapsed().as_secs_f64() * 1e3;

        let mut dump = Dump {
            n_kv_head: params.n_kv_head as u32,
            head_dim: params.head_dim as u32,
            files,
            sections,
            types: pool.types.clone(),
            file_types,
            questions: Vec::with_capacity(caps.len()),
        };
        let section_file: Vec<u32> = dump.sections.iter().map(|s| s.file).collect();
        let mut file_sections: Vec<Vec<usize>> = vec![Vec::new(); dump.files.len()];
        for (s, &f) in section_file.iter().enumerate() {
            file_sections[f as usize].push(s);
        }

        // Phase 1's exact matches: each question's candidates — the lock's
        // best files and its rare matches' — valued by its tokens found
        // written in them.
        let t = Instant::now();
        let pool_tokens = pool_tokens(&pool.turns);
        let questions: Vec<Vec<u32>> = caps.iter().map(|c| c.tokens.clone()).collect();
        let seeds = seed_sections(&pool_tokens, &questions);
        let exact: Vec<Vec<FileExact>> = locks
            .par_iter()
            .zip(&questions)
            .zip(&seeds)
            .map(|((l, q), seeds)| {
                question_exact(
                    q,
                    &pool_tokens,
                    &file_locks(l, &section_file, dump.files.len()),
                    &section_file,
                    &file_sections,
                    seeds,
                )
            })
            .collect();
        timings.exact_ms += t.elapsed().as_secs_f64() * 1e3;

        // Each question's sections: every section of its shortlisted files, and
        // of those it is asked to read as well.
        let sections_of = |mut files: Vec<u32>, also: &BTreeSet<u32>| -> Vec<usize> {
            files.extend(
                also.iter()
                    .filter(|f| !files.contains(f))
                    .copied()
                    .collect::<Vec<_>>(),
            );
            files
                .iter()
                .flat_map(|&f| file_sections[f as usize].iter().copied())
                .collect()
        };
        let pools: Vec<Pool> = locks
            .iter()
            .zip(&exact)
            .zip(caps)
            .enumerate()
            .map(|(q, ((l, e), cap))| {
                let pool = Pool::phase1(&dump, l, e, dials);
                match experience.get(q).copied().flatten() {
                    Some(widen) => widen.reshape(cap, &pool, &dump.files),
                    None => pool,
                }
            })
            .collect();
        let read_by: Vec<Vec<usize>> = pools
            .iter()
            .zip(&also)
            .map(|(pool, also)| sections_of(pool.files.iter().map(|&(f, _)| f).collect(), also))
            .collect();
        let union: BTreeSet<usize> = read_by.iter().flatten().copied().collect();
        timings.sections += union.len();
        timings.tokens += union
            .iter()
            .map(|&s| dump.sections[s].tokens as usize)
            .sum::<usize>();

        let nh = params.n_kv_head;
        let all_temps: Vec<usize> = (0..TEMPS.len()).collect();
        // The layers phase 3 reads: those any question holds queries of.
        let layers: Vec<u32> = caps
            .iter()
            .flat_map(|c| c.queries.iter().map(|q| q.layer))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut reverse: Vec<Vec<SectionAttn>> = Vec::with_capacity(caps.len());
        let mut index: Vec<Vec<SectionRead>> = Vec::with_capacity(caps.len());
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
            // A group that reads nothing — a shortlist of none, phase 1 alone
            // — has no section for phases 2 and 3 to read.
            if union.is_empty() {
                reverse.extend(read.iter().map(|_| Vec::new()));
                index.extend(read.iter().map(|_| Vec::new()));
                continue;
            }
            let turn_of: BTreeMap<usize, usize> =
                union.iter().enumerate().map(|(i, &s)| (s, i)).collect();
            let group_pool: Vec<HeldLockTurn> =
                union.iter().map(|&s| pool.turns[s].clone()).collect();

            // Phase 2: the group's keys against every section it reads, one scan.
            let t = Instant::now();
            let mut key_at = Vec::with_capacity(group_caps.len());
            let mut keys: Vec<ProbeRows> = Vec::new();
            for c in group_caps {
                key_at.push(keys.len()..keys.len() + c.n);
                keys.extend(c.keys.iter().cloned());
            }
            let scan: ReverseScan = launches_to
                .reverse(group_pool, keys, TEMPS.to_vec())
                .map_err(fail)?;
            let shape = ReverseShape {
                max: &scan.max,
                sums: &scan.sums,
                temps: &all_temps,
                keys: key_at.last().map_or(0, |r| r.end),
                turns: union.len(),
                heads: nh,
            };
            let group_reverse: Vec<Vec<SectionAttn>> = read
                .iter()
                .zip(&key_at)
                .map(|(sections, keys)| {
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
                        .collect()
                })
                .collect();
            timings.reverse_ms += t.elapsed().as_secs_f64() * 1e3;

            // Each question's phase-3 sections: those of the files its cut
            // keeps, the only files placement reads an index score of.
            let index_read: Vec<Vec<usize>> = group
                .clone()
                .zip(&group_reverse)
                .map(|(qi, rev)| {
                    sections_of(phase3_files(&dump, &pools[qi], rev, dials), &also[qi])
                })
                .collect();
            reverse.extend(group_reverse);
            let union: Vec<usize> = index_read
                .iter()
                .flatten()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            // No section to read, or nothing to read them by.
            if union.is_empty() || layers.is_empty() {
                index.extend(index_read.iter().map(|_| Vec::new()));
                continue;
            }
            timings.index_sections += union.len();
            let place_of: BTreeMap<usize, usize> =
                union.iter().enumerate().map(|(i, &s)| (s, i)).collect();

            // Phase 3: each of those sections' index pages, through the page
            // cache the placed ones are then injected from, and what each
            // question's queries choose of its own sections' blocks.
            let t = Instant::now();
            let sections: Vec<SectionIndex> = union
                .par_iter()
                .map(|&s| -> crate::Result<SectionIndex> {
                    let sid = pool.turns[s].sid;
                    let page = self.read_index_page(sid)?.ok_or_else(|| {
                        fail(format!("three phases: section {} has no index page", sid.0))
                    })?;
                    let layers = layer_keys(&page, &layers).map_err(ConversationError::Model)?;
                    Ok(SectionIndex { page, layers })
                })
                .collect::<crate::Result<_>>()?;
            timings.index_read_ms += t.elapsed().as_secs_f64() * 1e3;
            let stage = IndexStage::lay(&sections, &layers);
            timings.index_lay_ms += stage.lay_ms;
            let queries: Vec<Vec<LayerQueries>> =
                group_caps.iter().map(|c| c.queries.clone()).collect();
            let reads: Vec<Vec<usize>> = index_read
                .iter()
                .map(|sections| sections.iter().map(|s| place_of[s]).collect())
                .collect();
            let scan = launches_to.index(stage, queries, reads).map_err(fail)?;
            timings.index_card_ms += scan.upload_ms + scan.kernel_ms;
            index.extend(
                index_read
                    .iter()
                    .zip(scan.hits.iter().zip(&scan.offered))
                    .map(|(sections, (hits, offered))| {
                        sections
                            .iter()
                            .zip(hits.iter().zip(offered))
                            .map(|(&s, (&hits, &offered))| SectionRead {
                                section: s as u32,
                                reading: IndexReading { hits, offered },
                            })
                            .collect::<Vec<_>>()
                    }),
            );
            timings.index_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        for ((((q, c), l), e), (rev, read)) in asked
            .iter()
            .zip(caps)
            .zip(locks)
            .zip(exact)
            .zip(reverse.into_iter().zip(index))
        {
            dump.questions.push(QuestionDump {
                id: q.id.clone(),
                answers: q.answers.clone(),
                tokens: c.n as u32,
                locks: l,
                exact: e,
                reverse: rev,
                index: read,
                placed: Vec::new(),
            });
        }
        let placements: Vec<Placement> = dump
            .questions
            .iter()
            .zip(&pools)
            .map(|(q, pool)| place_from(&dump, q, pool, dials))
            .collect();
        for (q, p) in dump.questions.iter_mut().zip(&placements) {
            q.placed = p.placed.clone();
        }
        Ok((dump, placements))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::sig_v2::fixtures::{probe, record, window};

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

    /// **A pool keeps only the files its reader takes**, every one of a
    /// file's sections with its name and type, in pool order.
    #[test]
    fn a_pool_keeps_only_the_files_its_reader_takes() {
        let turn = |sid: u64| HeldLockTurn {
            sid: StreamId(sid),
            window: window(&[record(sid as u8)]),
        };
        let pool = KbPool {
            turns: vec![turn(1), turn(2), turn(3), turn(4)],
            paths: [
                "candle/a.rs",
                "journals/groups/zen/n.yaml",
                "candle/a.rs",
                "journals/imports/claude-ai/c.md",
            ]
            .map(String::from)
            .to_vec(),
            names: ["a1", "n1", "a2", "c1"].map(String::from).to_vec(),
            types: vec![150],
            section_types: vec![UNTYPED, 0, UNTYPED, 0],
        };
        let pool = pool.of(&pool.read_by(|p| !p.starts_with("journals/")));
        assert_eq!(
            pool.turns.iter().map(|t| t.sid.0).collect::<Vec<_>>(),
            vec![1, 3]
        );
        assert_eq!(pool.paths, vec!["candle/a.rs", "candle/a.rs"]);
        assert_eq!(pool.names, vec!["a1", "a2"]);
        assert_eq!(pool.section_types, vec![UNTYPED, UNTYPED]);
        assert_eq!(pool.types, vec![150]);
    }

    /// **A path's type is the first declared type it matches**: a journal
    /// note as journals though docs would match it, a document as docs, code
    /// untyped; with none declared, every path is untyped.
    #[test]
    fn a_paths_type_is_the_first_declared_it_matches() {
        let declared = TypeShares::new(&[
            ("journals".into(), vec!["^journals/".into()], 0.15),
            ("docs".into(), vec![r"\.md$".into()], 0.35),
        ])
        .unwrap();
        let paths: Vec<String> = [
            "journals/groups/zen/topics/a.md",
            "candle/docs/a.md",
            "candle/zend/src/a.rs",
        ]
        .map(String::from)
        .to_vec();
        assert_eq!(path_types(&paths, Some(&declared)), vec![0, 1, UNTYPED]);
        assert_eq!(path_types(&paths, None), vec![UNTYPED; 3]);
    }

    /// **A section keeps the best of its content's and its questions'
    /// locks**: content 5, 2, 9 with questions of 7 and 1 on section 0 and 4
    /// on section 1 read 7, 4, 9.
    #[test]
    fn a_section_keeps_the_best_of_its_content_and_questions() {
        assert_eq!(
            fold_calibrations(&[5, 2, 9, 7, 1, 4], 3, &[0, 0, 1]),
            vec![7, 4, 9]
        );
        assert_eq!(fold_calibrations(&[5, 2], 2, &[]), vec![5, 2]);
    }

    /// **A short question is read behind the tail of the one before it**: one
    /// token behind the last two of three keeps its index queries and tokens in
    /// the order they were asked; with none of its own it reads by the earlier
    /// one's, and behind one that has none by its own; borrowing none leaves it
    /// as it was, and more than there is is refused.
    #[test]
    fn a_short_question_is_read_behind_the_one_before() {
        let earlier = Captured {
            rows: vec![probe(1), probe(2), probe(3)],
            queries: vec![index_rows(6, &[1.0, 2.0, 3.0])],
            keys: vec![probe(4), probe(5), probe(6)],
            tokens: vec![11, 12, 13],
            n: 3,
        };
        let short = Captured {
            rows: vec![probe(7)],
            queries: vec![index_rows(6, &[9.0])],
            keys: vec![probe(8)],
            tokens: vec![14],
            n: 1,
        };
        let read = short.clone().behind(&earlier, 2).unwrap();
        assert_eq!(read.rows, vec![probe(2), probe(3), probe(7)]);
        assert_eq!(read.keys, vec![probe(5), probe(6), probe(8)]);
        assert_eq!(read.tokens, vec![12, 13, 14]);
        assert_eq!(read.queries, vec![index_rows(6, &[2.0, 3.0, 9.0])]);
        assert_eq!(read.n, 3);
        let bare = |c: &Captured| Captured {
            queries: Vec::new(),
            ..c.clone()
        };
        let read = bare(&short).behind(&earlier, 2).unwrap();
        assert_eq!(read.queries, vec![index_rows(6, &[2.0, 3.0])]);
        let read = short.clone().behind(&bare(&earlier), 2).unwrap();
        assert_eq!(read.queries, short.queries);
        let alone = short.clone().behind(&earlier, 0).unwrap();
        assert_eq!((alone.tokens, alone.n), (vec![14], 1));
        assert!(short.behind(&earlier, 4).is_err());
    }

    /// Index queries at `layer`, a row a value of `rows`.
    fn index_rows(layer: u32, rows: &[f32]) -> LayerQueries {
        LayerQueries {
            layer,
            values: rows.iter().flat_map(|&v| vec![v; INDEX_ROW]).collect(),
        }
    }

    /// **A question's queries are the kept rows at its own positions**: rows
    /// kept at 100 to 105, the question three tokens with two after it, takes
    /// 101 to 103; one longer than was kept takes what there is; a layer that
    /// kept none of it, or holds rows of another width, gives nothing.
    #[test]
    fn a_questions_queries_are_its_own_positions() {
        let kept = |layer: usize, positions: Range<usize>, width: usize| KeptQueries {
            layer,
            width,
            values: positions
                .clone()
                .flat_map(|p| vec![p as f32; width])
                .collect(),
            positions: positions.collect(),
        };
        let all = [
            kept(4, 100..106, INDEX_ROW),
            kept(6, 100..106, 8),
            kept(9, 104..106, INDEX_ROW),
        ];
        assert_eq!(
            question_queries(&all, 3, 2),
            vec![index_rows(4, &[101.0, 102.0, 103.0])]
        );
        assert_eq!(
            question_queries(&all[..1], 9, 4),
            vec![index_rows(4, &[100.0, 101.0])]
        );
        assert!(question_queries(&[], 3, 0).is_empty());
    }

    /// **A reasoning window brings phase 1 its own rows and tokens, and
    /// attends with the question's keys and queries**: a question of two
    /// tokens read by a window of three keeps its two keys, its queries and
    /// its `n`; a window of no rows, of more than a question may bring, or
    /// whose rows and ids disagree is refused.
    #[test]
    fn a_reasoning_window_locks_its_own_rows_and_attends_with_the_question() {
        let question = Captured {
            rows: vec![probe(1), probe(2)],
            queries: vec![index_rows(2, &[0.5, 0.25])],
            keys: vec![probe(3), probe(4)],
            tokens: vec![10, 11],
            n: 2,
        };
        let w = Captured::reasoning(
            &question,
            vec![probe(7), probe(8), probe(9)],
            vec![20, 21, 22],
        )
        .unwrap();
        assert_eq!(w.rows, vec![probe(7), probe(8), probe(9)]);
        assert_eq!(w.tokens, vec![20, 21, 22]);
        assert_eq!(
            (w.keys, w.queries, w.n),
            (question.keys.clone(), question.queries.clone(), 2)
        );
        assert!(Captured::reasoning(&question, Vec::new(), Vec::new()).is_err());
        assert!(Captured::reasoning(&question, vec![probe(7)], vec![20, 21]).is_err());
        let long = LOCK_QUESTION_ROWS + 1;
        assert!(Captured::reasoning(&question, vec![probe(7); long], vec![20; long]).is_err());
    }
}
