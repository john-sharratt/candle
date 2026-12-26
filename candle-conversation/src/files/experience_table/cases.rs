//! Experience by signature (`docs/calibration_experience.md` §4): each stored
//! reasoning window a case of the production scan — its turn's own signature,
//! cut to the record's span, listed in the scan's descriptor table — so a live
//! reasoning window finds the stored reasoning it resembles, and each record it
//! matches votes for the hits that reasoning used.
//!
//! Built at each fold beside the table and read as part of its snapshot. Only
//! reasoning is matched with reasoning: a record of the question's own window
//! (`SpanPart::User`) has no live window to resemble on the widen thread, and
//! reaches the table through the run's lead instead.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::super::SectionKey;
use crate::persistence::content_hash::turn_stream_id;
use crate::projection::belief_files::FileScan;
use crate::projection::belief_members::member_gallery;
use crate::projection::scan_plans::ScanPlans;
use crate::projection::{ExperienceRecord, SpanPart, TimelineId, TurnIndex};
use crate::substrate::Substrate;

/// The most matched records a window's vote is taken from.
pub const MATCHES: usize = 32;

/// The stored reasoning windows a live window is scanned against, and what
/// each one's reasoning used.
#[derive(Default)]
pub struct RecordCases {
    pub(crate) scans: Vec<FileScan>,
    /// Per case, the sections its reasoning used.
    pub(crate) used: Vec<Vec<SectionKey>>,
    /// Per case, the conversation it is of.
    pub(crate) source: Vec<TimelineId>,
    /// The scan's plans for these cases, kept so every window after the
    /// first reaches the arena's index by its key.
    pub(crate) plans: ScanPlans,
}

impl fmt::Debug for RecordCases {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecordCases")
            .field("cases", &self.scans.len())
            .finish()
    }
}

impl RecordCases {
    /// Cases held.
    pub fn len(&self) -> usize {
        self.scans.len()
    }

    /// Whether none is held.
    pub fn is_empty(&self) -> bool {
        self.scans.is_empty()
    }

    /// These cases and `more`, as a new set: the next fold's snapshot.
    pub(crate) fn extended(&self, more: Vec<(FileScan, Vec<SectionKey>, TimelineId)>) -> Self {
        let mut scans = self.scans.clone();
        let mut used = self.used.clone();
        let mut source = self.source.clone();
        for (scan, u, from) in more {
            scans.push(scan);
            used.push(u);
            source.push(from);
        }
        Self {
            scans,
            used,
            source,
            plans: ScanPlans::default(),
        }
    }

    /// The cases of the conversations `draws_on` admits, as a set of their own:
    /// one left out is never scanned. `None` when that is every one of them.
    pub(crate) fn drawn(&self, draws_on: &dyn Fn(TimelineId) -> bool) -> Option<Self> {
        let kept: Vec<usize> = (0..self.scans.len())
            .filter(|&i| draws_on(self.source[i]))
            .collect();
        (kept.len() < self.scans.len()).then(|| Self {
            scans: kept.iter().map(|&i| self.scans[i].clone()).collect(),
            used: kept.iter().map(|&i| self.used[i].clone()).collect(),
            source: kept.iter().map(|&i| self.source[i]).collect(),
            plans: ScanPlans::default(),
        })
    }
}

/// `record`'s window over its turn's signature, `[base + start, base + end)`
/// cut to the `len` tokens signed: `base` the turn position its part starts
/// at. `None` for a window outside the signature.
pub(crate) fn window_in_turn(
    base: u32,
    start: u32,
    end: u32,
    len: usize,
) -> Option<(usize, usize)> {
    let s = ((base + start) as usize).min(len);
    let e = ((base + end) as usize).min(len);
    (e > s).then_some((s, e))
}

/// The case `record` of turn `index` of `timeline` is, named `id`: its
/// reasoning window over the turn's stored signature, with the hits its
/// reasoning used. `None` for a question's window, a record that used
/// nothing, or a turn with no signature or layout here.
pub(crate) fn record_case(
    sub: &Substrate,
    timeline: TimelineId,
    index: TurnIndex,
    record: &ExperienceRecord,
    id: TimelineId,
) -> Option<(FileScan, Vec<SectionKey>)> {
    if record.window.part != SpanPart::Decoded {
        return None;
    }
    let used: Vec<SectionKey> = record.used().collect();
    if used.is_empty() {
        return None;
    }
    let stream = turn_stream_id(timeline.raw(), index.0);
    let mut gallery = member_gallery(sub, &[stream]);
    let &(arc, _, len, slot) = gallery.windows.first()?;
    let base = sub.turn_layout(timeline, index)?.assistant_content_start();
    let (s, e) = window_in_turn(base, record.window.start, record.window.end, len)?;
    gallery.windows = vec![(arc, s, e, slot)];
    Some((
        FileScan {
            timeline: id,
            windows: gallery.windows.clone(),
            gallery: Arc::new(gallery),
            cal_windows: Vec::new(),
            cal: None,
        },
        used,
    ))
}

/// The vote of a window's matches: the `MATCHES` best-scoring cases, each
/// giving its score, split evenly over the hits its reasoning used, every
/// section's sum damped by the square root of `pointers` — how many records
/// point to it. Best first.
pub fn vote(
    scores: &[f32],
    used: &[Vec<SectionKey>],
    pointers: impl Fn(SectionKey) -> u32,
) -> Vec<(SectionKey, f32)> {
    let mut best: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s > 0.0)
        .collect();
    best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out: HashMap<SectionKey, f32> = HashMap::new();
    for (case, score) in best.into_iter().take(MATCHES) {
        let hits = &used[case];
        let share = score / hits.len() as f32;
        for &s in hits {
            *out.entry(s).or_insert(0.0) += share;
        }
    }
    let mut ranked: Vec<(SectionKey, f32)> = out
        .into_iter()
        .map(|(s, v)| (s, v / (pointers(s).max(1) as f32).sqrt()))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A record's window sits at its part's start in the turn**, cut to
    /// what is signed; a window past the signature is none.
    #[test]
    fn a_window_sits_at_its_parts_start() {
        assert_eq!(window_in_turn(100, 0, 64, 500), Some((100, 164)));
        assert_eq!(window_in_turn(100, 300, 364, 420), Some((400, 420)));
        assert_eq!(window_in_turn(100, 400, 464, 420), None);
    }

    /// **Matched records vote for what their reasoning used**: each score
    /// split over its used hits, unmatched cases silent, a section many
    /// records point to damped.
    #[test]
    fn matched_records_vote_for_what_they_used() {
        let used = vec![
            vec![SectionKey(1), SectionKey(2)],
            vec![SectionKey(2)],
            vec![SectionKey(3)],
        ];
        let v = vote(&[0.8, 0.4, 0.0], &used, |_| 1);
        assert_eq!(v, vec![(SectionKey(2), 0.8), (SectionKey(1), 0.4)]);
        let damped = vote(&[0.8, 0.4, 0.0], &used, |s| {
            if s == SectionKey(2) {
                16
            } else {
                1
            }
        });
        assert_eq!(damped, vec![(SectionKey(1), 0.4), (SectionKey(2), 0.2)]);
        assert!(vote(&[0.0, 0.0, 0.0], &used, |_| 1).is_empty());
    }
}
