//! Merging held scans that differ only in their probes into one launch.
//!
//! Scans running side by side on other threads each send the arena their own
//! launches ([`HeldScan`]). Two that score the same segments under the same
//! weights — the same collection's gallery, the same group's files, read for
//! two turns — are one launch with both turns' probes: the kernel answers one
//! row per probe, so the merged answer is cut back into each sender's rows in
//! order. Votes and statistics launches answer per segment, not per probe, and
//! are not merged.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use super::held_scan::{HeldScan, Launch};

impl HeldScan {
    /// The key this launch merges under: two held scans with the same key run
    /// the same launch over the same segments and differ only in their probes.
    /// `None` for a launch that answers per segment rather than per probe.
    ///
    /// A window is named by its stream and the fingerprint of the signatures
    /// it reads, so two scans that built the same gallery from the same turns
    /// agree, and a turn rewritten since does not.
    pub fn merge_key(&self) -> Option<u64> {
        let mut h = DefaultHasher::new();
        match &self.launch {
            Launch::Weighted(w) => {
                0u8.hash(&mut h);
                w.iter().for_each(|x| x.to_bits().hash(&mut h));
            }
            Launch::SegmentWeighted(w) => {
                1u8.hash(&mut h);
                for seg in w {
                    seg.len().hash(&mut h);
                    seg.iter().for_each(|x| x.to_bits().hash(&mut h));
                }
            }
            // The plan names the index the launch runs on, segments held or
            // not: launches under one plan and weights are one launch.
            Launch::Keyed { plan, weights } => {
                2u8.hash(&mut h);
                plan.key.hash(&mut h);
                plan.weighed.hash(&mut h);
                for seg in weights {
                    seg.len().hash(&mut h);
                    seg.iter().for_each(|x| x.to_bits().hash(&mut h));
                }
                return Some(h.finish());
            }
            Launch::Votes | Launch::Stats => return None,
        }
        self.segments.len().hash(&mut h);
        for s in &self.segments {
            s.n_cases.hash(&mut h);
            s.holder.hash(&mut h);
            s.groups.hash(&mut h);
            s.keep.hash(&mut h);
            s.law.top_k.hash(&mut h);
            s.law.power.to_bits().hash(&mut h);
            s.windows.len().hash(&mut h);
            for w in &s.windows {
                (w.sid.0, w.fingerprint, w.start, w.end, w.case).hash(&mut h);
            }
        }
        Some(h.finish())
    }

    /// The probes this launch carries — the rows its answer holds.
    pub fn probe_count(&self) -> usize {
        self.probes.len()
    }

    /// `scans` — sharing one [`Self::merge_key`] — as one launch: the first's
    /// weights, the segments of the first that holds any (a keyed launch may
    /// be sent without them), every scan's probes in order. Held as long as
    /// the earliest of them and at what holding them all cost.
    pub fn merged(scans: &[&HeldScan]) -> HeldScan {
        let first = scans[0];
        let segments = scans
            .iter()
            .find(|s| !s.segments.is_empty())
            .map_or_else(Vec::new, |s| s.segments.clone());
        HeldScan {
            segments,
            probes: scans
                .iter()
                .flat_map(|s| s.probes.iter().cloned())
                .collect(),
            launch: first.launch.clone(),
            sent: scans.iter().map(|s| s.sent).min().unwrap_or(first.sent),
            hold_us: scans.iter().map(|s| s.hold_us).sum(),
        }
    }
}

/// A merged launch's rows handed back to the scans that sent it, `counts[i]`
/// rows to the `i`-th, in order. `None` when the answer holds another number
/// of rows than the scans sent probes.
pub fn split_rows(rows: Vec<Vec<f32>>, counts: &[usize]) -> Option<Vec<Vec<Vec<f32>>>> {
    if rows.len() != counts.iter().sum::<usize>() {
        return None;
    }
    let mut rows = rows.into_iter();
    Some(
        counts
            .iter()
            .map(|&n| rows.by_ref().take(n).collect())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::streams::StreamId;
    use crate::projection::TimelineId;
    use crate::provenance::gallery_arena::{
        GroupSet, Holder, Keep, PagedSegment, PagedWindow, ScanPlan, TurnSigs,
    };
    use crate::provenance::sig_v2::fixtures::{probe, record};
    use crate::provenance::{ProbeRows, SigRecord, VoteLaw};

    fn sig(fill: u8) -> SigRecord {
        record(fill)
    }

    fn rows(fill: i8) -> ProbeRows {
        probe(fill)
    }

    fn segment<'a>(sigs: &'a [SigRecord], sid: u64, holder: Holder) -> PagedSegment<'a> {
        PagedSegment {
            windows: vec![PagedWindow {
                sid: StreamId(sid),
                fingerprint: 0xBEEF,
                turn: TurnSigs::from(sigs),
                start: 0,
                end: sigs.len(),
                case: 0,
            }],
            n_cases: 1,
            holder,
            groups: GroupSet::all(3),
            keep: Keep::All,
            law: VoteLaw::SINGLE,
        }
    }

    /// **Two scans of the same segments under the same weights merge**, with
    /// other probes; another segment, another holder, other weights or a
    /// votes launch do not.
    #[test]
    fn scans_of_the_same_segments_and_weights_share_a_key() {
        let gallery = vec![sig(1), sig(2)];
        let (a, b) = (vec![rows(5)], vec![rows(6), rows(7)]);
        let seg = segment(&gallery, 9, Holder::Shared);
        let key = |s: &PagedSegment, p: &[ProbeRows], w: f32| {
            HeldScan::weighted(std::slice::from_ref(s), &[p], &[w]).merge_key()
        };
        assert!(key(&seg, &a, 1.0).is_some());
        assert_eq!(key(&seg, &a, 1.0), key(&seg, &b, 1.0), "probes differ only");
        assert_ne!(key(&seg, &a, 1.0), key(&seg, &a, 0.5), "weights differ");
        let other = segment(&gallery, 10, Holder::Shared);
        assert_ne!(key(&seg, &a, 1.0), key(&other, &a, 1.0), "another stream");
        let masked = segment(
            &gallery,
            9,
            Holder::Conversation(TimelineId::from_raw(4).unwrap()),
        );
        assert_ne!(key(&seg, &a, 1.0), key(&masked, &a, 1.0), "another holder");
        assert_eq!(HeldScan::votes(&[seg], &[&a]).merge_key(), None);
    }

    /// **A merged launch carries every scan's probes in order**, the first's
    /// segments, and the hold of them all.
    #[test]
    fn a_merged_launch_carries_every_probe_in_order() {
        let gallery = vec![sig(1)];
        let seg = segment(&gallery, 9, Holder::Shared);
        let (a, b, c) = (vec![rows(5)], vec![rows(6)], vec![rows(7)]);
        let mut first = HeldScan::weighted(std::slice::from_ref(&seg), &[&a, &b], &[1.0]);
        let mut second = HeldScan::weighted(std::slice::from_ref(&seg), &[&c], &[1.0]);
        first.hold_us = 10;
        second.hold_us = 5;
        let merged = HeldScan::merged(&[&first, &second]);
        assert_eq!(
            merged.probes(),
            vec![a.as_slice(), b.as_slice(), c.as_slice()]
        );
        assert_eq!(merged.probe_count(), 3);
        assert_eq!(merged.segments().len(), 1);
        assert_eq!(merged.hold_us, 15);
        assert_eq!(merged.merge_key(), first.merge_key());
    }

    /// **Keyed launches under one plan merge, segments held or not**, and the
    /// merge carries the segments of the one that holds them; another plan or
    /// other weights do not merge.
    #[test]
    fn keyed_launches_under_one_plan_merge() {
        let gallery = vec![sig(1), sig(2)];
        let seg = segment(&gallery, 9, Holder::Shared);
        let plan = ScanPlan::of(std::slice::from_ref(&seg));
        let (a, b) = (vec![rows(5)], vec![rows(6)]);
        let bare = HeldScan::keyed(&plan, &[], &[&a], &[&[1.0]]);
        let held = HeldScan::keyed(&plan, std::slice::from_ref(&seg), &[&b], &[&[1.0]]);
        assert!(bare.merge_key().is_some());
        assert_eq!(bare.merge_key(), held.merge_key());
        let reweighed = HeldScan::keyed(&plan, &[], &[&a], &[&[0.5]]);
        assert_ne!(bare.merge_key(), reweighed.merge_key());
        let other = segment(&gallery, 10, Holder::Shared);
        let other_plan = ScanPlan::of(std::slice::from_ref(&other));
        assert_ne!(
            bare.merge_key(),
            HeldScan::keyed(&other_plan, &[], &[&a], &[&[1.0]]).merge_key()
        );
        let merged = HeldScan::merged(&[&bare, &held]);
        assert_eq!(merged.segments().len(), 1, "the held segments ride along");
        assert_eq!(merged.probes(), vec![a.as_slice(), b.as_slice()]);
    }

    /// **The answer's rows go back to their senders, in order**, and an answer
    /// that does not hold one row a probe is refused.
    #[test]
    fn rows_go_back_to_their_senders() {
        let rows = vec![vec![1.0], vec![2.0], vec![3.0]];
        assert_eq!(
            split_rows(rows.clone(), &[2, 1]),
            Some(vec![vec![vec![1.0], vec![2.0]], vec![vec![3.0]]])
        );
        assert_eq!(split_rows(rows, &[2, 2]), None);
    }
}
