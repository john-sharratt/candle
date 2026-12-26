//! What stored conversations did, as selection walks it
//! (`docs/conversation_experience.md` §8): every recorded window of every
//! conversation that teaches, as a step — where the reasoning stood, what it went
//! on to use, and the mean of the signature rows it is found by.
//!
//! Learned a turn at a time from what the turn persisted, each turn once, and
//! published whole: a selection reads the steps standing when it began. A
//! selection draws only on the conversations its reader may
//! ([`FilesReader::draws_on`](crate::files::FilesReader::draws_on)), and those it
//! may not are in no count of it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, PoisonError};

use super::super::SectionKey;
use crate::persistence::content_hash::turn_stream_id;
use crate::projection::{
    decode_events, Conversation, ExperienceRecord, SpanPart, TimelineId, TurnIndex,
};
use crate::provenance::sig_v2::stored_probe;
use crate::provenance::three_phase::likeness::{mean_row, Windows};
use crate::provenance::three_phase::place::Pool;
use crate::provenance::three_phase::recurse::{Found, Step, Steps, Walk};
use crate::provenance::three_phase::run::{Captured, Reshape};
use crate::substrate::pcoll::PSet;
use crate::substrate::Substrate;

/// The files a walk adds to a pool.
pub const FOUND: usize = 10;

/// Phase 1's strongest files a walk starts from.
const STRONG: usize = 10;

/// How the walk goes in production: what the calibration set's own conversations
/// chose (`docs/conversation_experience.md` §8.6).
pub const WALK: Walk = Walk {
    hops: 3,
    decay: 0.5,
    floor: 0.1,
    matches: 8,
    by_words: true,
    by_files: true,
    rematch: true,
    damp: 0.5,
};

/// Every step learned.
#[derive(Debug, Clone, Default)]
pub struct StoredSteps {
    /// The files steps name, by index.
    paths: Vec<Arc<str>>,
    at: HashMap<Arc<str>, u32>,
    steps: Vec<Step>,
    means: Vec<Arc<[f32]>>,
    /// How many steps each conversation has.
    places: BTreeMap<u64, u32>,
    /// The turns learned from, by their stream.
    learned: PSet<u64>,
}

/// What a lesson added.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Learned {
    /// Turns read for the first time.
    pub turns: usize,
    /// Steps held now.
    pub steps: usize,
}

impl StoredSteps {
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    fn file(&mut self, path: &Arc<str>) -> u32 {
        if let Some(&i) = self.at.get(path) {
            return i;
        }
        let i = self.paths.len() as u32;
        self.paths.push(Arc::clone(path));
        self.at.insert(Arc::clone(path), i);
        i
    }

    /// Add `record` of conversation `source`, its next step, found by `mean`.
    /// `path_of` names the file a section is of; one the knowledge base no longer
    /// holds is left out.
    pub fn add(
        &mut self,
        source: TimelineId,
        record: &ExperienceRecord,
        mean: Vec<f32>,
        path_of: impl Fn(SectionKey) -> Option<Arc<str>>,
    ) {
        let mut files = |keys: &mut dyn Iterator<Item = SectionKey>| {
            let mut out: Vec<u32> = Vec::new();
            for path in keys.filter_map(&path_of) {
                let f = self.file(&path);
                if !out.contains(&f) {
                    out.push(f);
                }
            }
            out
        };
        let stood = files(&mut record.reading.iter().map(|&k| SectionKey(k)));
        let used = files(&mut record.used());
        let place = self.places.entry(source.raw()).or_default();
        self.steps.push(Step {
            conversation: source.raw(),
            place: *place,
            stood,
            used,
        });
        *place += 1;
        self.means.push(mean.into());
    }

    /// The steps `draws_on` admits, ready to be walked for one selection; `None`
    /// when it admits none.
    pub fn drawn(&self, draws_on: impl Fn(TimelineId) -> bool) -> Option<Drawn<'_>> {
        let mut asked: HashMap<u64, bool> = HashMap::new();
        let mut admits = |raw: u64| {
            *asked
                .entry(raw)
                .or_insert_with(|| TimelineId::from_raw(raw).is_some_and(&draws_on))
        };
        let kept: Vec<usize> = (0..self.steps.len())
            .filter(|&i| admits(self.steps[i].conversation))
            .collect();
        if kept.is_empty() {
            return None;
        }
        let means: Vec<&[f32]> = kept.iter().map(|&i| &*self.means[i]).collect();
        Some(Drawn {
            of: self,
            steps: kept.iter().map(|&i| self.steps[i].clone()).collect(),
            windows: Windows::new(&means),
            standing: HashSet::new(),
        })
    }
}

/// The steps one selection draws on.
pub struct Drawn<'a> {
    of: &'a StoredSteps,
    steps: Vec<Step>,
    windows: Windows,
    /// Files standing in the range already: found again, they take no place.
    standing: HashSet<String>,
}

impl Drawn<'_> {
    /// Without the files at `standing`.
    pub fn beside(mut self, standing: HashSet<String>) -> Self {
        self.standing = standing;
        self
    }

    pub fn steps(&self) -> usize {
        self.steps.len()
    }

    /// What the walk from `question` finds beside `pool`, as indices into `files`,
    /// ascending paths, best first, at most [`FOUND`].
    fn find(&self, question: &Captured, pool: &Pool, files: &[String]) -> Vec<(u32, Found)> {
        let strong: Vec<(u32, f32)> = pool
            .files
            .iter()
            .take(STRONG)
            .enumerate()
            .filter_map(|(rank, &(f, _))| {
                let own = self.of.at.get(files[f as usize].as_str())?;
                Some((*own, 1.0 / (rank + 1) as f32))
            })
            .collect();
        let alike = self.windows.to(&mean_row(&question.rows));
        let held: HashSet<u32> = pool.files.iter().map(|&(f, _)| f).collect();
        Steps::new(&self.steps)
            .walk(&alike, &strong, |i| self.windows.between(i), &WALK)
            .into_iter()
            .filter_map(|found| {
                let path: &str = &self.of.paths[found.file as usize];
                let at = files.binary_search_by(|f| f.as_str().cmp(path)).ok()? as u32;
                let new = !held.contains(&at) && !self.standing.contains(path);
                new.then_some((at, found))
            })
            .take(FOUND)
            .collect()
    }
}

impl Drawn<'_> {
    /// The conversations `found` came from, each once, ascending: what a holdout's
    /// selection is held to its set by (`docs/conversation_experience.md` §3.2).
    fn contributors(&self, found: &[(u32, Found)]) -> Vec<u64> {
        let from: BTreeSet<u64> = found
            .iter()
            .map(|(_, f)| self.steps[f.by].conversation)
            .collect();
        from.into_iter().collect()
    }
}

impl Reshape for Drawn<'_> {
    /// `pool`, and after it what the walk finds, spared the cut.
    fn reshape(&self, question: &Captured, pool: &Pool, files: &[String]) -> Pool {
        let found = self.find(question, pool, files);
        if found.is_empty() {
            return pool.clone();
        }
        let hops: Vec<usize> = found.iter().map(|(_, f)| f.hop).collect();
        let from = self.contributors(&found);
        let named: Vec<&str> = found
            .iter()
            .map(|&(f, _)| files[f as usize].as_str())
            .collect();
        tracing::info!(
            target: "candle_conversation::provenance",
            steps = self.steps.len(),
            found = found.len(),
            ?hops,
            ?from,
            files = %named.join(" "),
            "stored conversations found candidates"
        );
        let all: Vec<u32> = pool
            .files
            .iter()
            .map(|&(f, _)| f)
            .chain(found.iter().map(|&(f, _)| f))
            .collect();
        pool.reshaped(&all, true)
    }
}

/// The mean of the signature rows `record`'s window of turn `index` is found by;
/// `None` for a turn with no signature or layout here.
fn window_mean(
    sub: &Substrate,
    timeline: TimelineId,
    index: TurnIndex,
    record: &ExperienceRecord,
) -> Option<Vec<f32>> {
    let window = sub.wide_sig_window(turn_stream_id(timeline.raw(), index.0))?;
    let base = match record.window.part {
        SpanPart::User => 0,
        SpanPart::Decoded => sub.turn_layout(timeline, index)?.assistant_content_start(),
    };
    let (start, end) = window_in_turn(base, record.window.start, record.window.end, window.len())?;
    let signed = window.decode();
    Some(mean_row(&stored_probe(signed.get(start..end)?)))
}

/// `[base + start, base + end)` cut to the `len` tokens signed: `base` the turn
/// position the window's part starts at. `None` for a window outside the
/// signature.
fn window_in_turn(base: u32, start: u32, end: u32, len: usize) -> Option<(usize, usize)> {
    let s = ((base + start) as usize).min(len);
    let e = ((base + end) as usize).min(len);
    (e > s).then_some((s, e))
}

impl Conversation {
    /// The steps as last learned.
    pub fn stored_steps(&self) -> Arc<StoredSteps> {
        self.experience.load_full()
    }

    /// Learn from every turn of `timelines` not learned from yet, and publish the
    /// steps. A turn whose events are not persisted is read again next time. One
    /// at a time.
    pub fn learn_steps(&self, timelines: &[TimelineId]) -> Learned {
        let _one = self
            .experience_fold
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut steps = StoredSteps::clone(&self.experience.load());
        let mut paths: HashMap<SectionKey, Arc<str>> = HashMap::new();
        for record in self.files_records() {
            let path: Arc<str> = Arc::from(record.path.as_str());
            for i in 0..record.chunks.len() {
                paths.insert(record.section_key(i), Arc::clone(&path));
            }
        }
        let mut turns = 0;
        let read = self.read();
        for &timeline in timelines {
            let indices: Vec<_> = read.turn_indices(timeline).collect();
            for index in indices {
                let stream = turn_stream_id(timeline.raw(), index.0).0;
                if steps.learned.contains(&stream) {
                    continue;
                }
                let Ok(Some(blob)) = read.projection_events_blob(timeline, index) else {
                    continue;
                };
                for record in decode_events(&blob).iter().flat_map(|e| &e.experience) {
                    if let Some(mean) = window_mean(&read, timeline, index, record) {
                        steps.add(timeline, record, mean, |k| paths.get(&k).cloned());
                    }
                }
                steps.learned.insert(stream);
                turns += 1;
            }
        }
        drop(read);
        let learned = Learned {
            turns,
            steps: steps.len(),
        };
        if turns > 0 {
            self.experience.store(Arc::new(steps));
        }
        learned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::WindowSpan;
    use crate::provenance::ProbeRows;

    fn conv(raw: u64) -> TimelineId {
        TimelineId::from_raw(raw).unwrap()
    }

    fn record(reading: &[u64], used: &[u64]) -> ExperienceRecord {
        let hits: Vec<(SectionKey, f32)> = used.iter().map(|&k| (SectionKey(k), 0.5)).collect();
        let stood: Vec<SectionKey> = reading.iter().map(|&k| SectionKey(k)).collect();
        let window = WindowSpan {
            part: SpanPart::Decoded,
            start: 0,
            end: 64,
        };
        let mut r = ExperienceRecord::pending(window, &hits, &stood);
        for &k in used {
            r.mark_used(SectionKey(k));
        }
        r
    }

    /// Section `k` is of file `f<k>`; none above 90 is held.
    fn path(k: SectionKey) -> Option<Arc<str>> {
        (k.0 <= 90).then(|| Arc::from(format!("f{:02}", k.0)))
    }

    fn question(row: [i8; 3]) -> Captured {
        Captured {
            rows: vec![ProbeRows {
                values: [row.to_vec(), vec![], vec![]],
                scales: [vec![1.0], vec![], vec![]],
            }],
            queries: Vec::new(),
            keys: Vec::new(),
            tokens: Vec::new(),
            n: 1,
        }
    }

    /// Two conversations: 1 looked one way, used 10 then 11; 2 another, used 20.
    fn learned() -> StoredSteps {
        let mut s = StoredSteps::default();
        s.add(conv(1), &record(&[1], &[10, 95]), vec![9.0, 0.0, 5.0], path);
        s.add(conv(1), &record(&[10], &[11]), vec![0.0, 0.0, 5.0], path);
        s.add(conv(2), &record(&[2], &[20]), vec![0.0, 9.0, 5.0], path);
        s.add(conv(2), &record(&[], &[]), vec![-9.0, -9.0, 5.0], path);
        s
    }

    fn files() -> Vec<String> {
        (0..30).map(|k| format!("f{k:02}")).collect()
    }

    fn pool() -> Pool {
        Pool {
            files: vec![(5, 1.0), (6, -1.0)],
            ..Pool::default()
        }
    }

    /// **A question like one conversation's is given what that one went on to
    /// use**, its next step's among it, after the pool and spared the cut; a
    /// section the knowledge base no longer holds is not.
    #[test]
    fn a_question_is_given_what_one_like_it_used() {
        let s = learned();
        let drawn = s.drawn(|_| true).unwrap();
        let out = drawn.reshape(&question([9, 0, 5]), &pool(), &files());
        let got: Vec<u32> = out.files.iter().map(|&(f, _)| f).collect();
        assert_eq!(got, [5, 6, 10, 11]);
        assert_eq!(out.files[2].1, -1.0);
        assert_eq!(out.spared.iter().copied().collect::<Vec<_>>(), [10, 11]);
        let found = drawn.find(&question([9, 0, 5]), &pool(), &files());
        assert_eq!(drawn.contributors(&found), [1]);
    }

    /// **What stands or is pooled already takes no place.**
    #[test]
    fn what_stands_already_takes_no_place() {
        let s = learned();
        let drawn = s
            .drawn(|_| true)
            .unwrap()
            .beside(HashSet::from(["f10".to_string()]));
        let out = drawn.reshape(&question([9, 0, 5]), &pool(), &files());
        assert_eq!(out.spared.iter().copied().collect::<Vec<_>>(), [11]);
    }

    /// **A reader draws only on the conversations it may**, and on none walks
    /// nothing.
    #[test]
    fn a_reader_draws_only_on_the_conversations_it_may() {
        let s = learned();
        assert_eq!(
            (s.len(), s.drawn(|t| t == conv(2)).unwrap().steps()),
            (4, 2)
        );
        assert!(s.drawn(|_| false).is_none());
        assert!(StoredSteps::default().drawn(|_| true).is_none());
        let theirs = s.drawn(|t| t == conv(2)).unwrap();
        let out = theirs.reshape(&question([9, 0, 5]), &pool(), &files());
        assert!(!out.spared.contains(&10) && !out.spared.contains(&11));
    }

    /// **A record's window sits at its part's start in the turn**, cut to what is
    /// signed; one past the signature is none.
    #[test]
    fn a_window_sits_at_its_parts_start() {
        assert_eq!(window_in_turn(100, 0, 64, 500), Some((100, 164)));
        assert_eq!(window_in_turn(100, 300, 364, 420), Some((400, 420)));
        assert_eq!(window_in_turn(100, 400, 464, 420), None);
    }
}
