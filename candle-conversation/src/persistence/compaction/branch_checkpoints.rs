//! Caps how many prompt branch checkpoints a rewrite of the log carries.
//!
//! A checkpoint is a cache: it is a pure function of a prompt that is still on
//! disk, so dropping one costs a single prefill on next use. Each is large, and
//! nothing else reclaims them, because they are keyed by content and a prompt
//! edit orphans the old one.
//!
//! **One rule for every rewrite.** [`partition_branch_checkpoints`] says which
//! are kept, and a full compaction, a segment's liveness and a maintenance op's
//! worklist all read it. Applied by the compaction alone, the cap bound nothing
//! on a store that is only ever maintained a segment at a time: maintenance
//! counted every checkpoint live and carried it forward, and a trial that sealed
//! sections behind prefixes of their own left ~470 GB of them (BlackWorld,
//! 2026-12-25).

use super::*;

/// How many prompt branch checkpoints a rewrite carries.
///
/// A bound rather than a policy: they are a cache, they are ~63 MiB each, and
/// nothing else reclaims them. A read does not refresh one, so the cap must hold
/// every prompt in use and not only the latest computed: a day of conversations
/// computed none, each reading one stored days before (BlackWorld, 2026-12-29).
/// Past the cap a prompt in use comes back as a prefill and a write of its state.
/// A store computed about one a day beside its trials, so sixty-four, ~4 GiB, is
/// weeks of prompts, and a schema edited many times still cannot grow the log
/// without limit.
pub(in super::super) const MAX_BRANCH_CHECKPOINTS: usize = 64;

/// A checkpoint by its branch's stream, and where its record is.
pub(in super::super) type BranchCheckpointLoc = (StreamId, RecordLoc);

/// The prompt branch checkpoints a rewrite carries — the newest
/// [`MAX_BRANCH_CHECKPOINTS`] — and the ones it sheds, each oldest first.
///
/// "Newest" is by the record's version stamp, when the state was computed, and
/// by place in the log among records written before stamps. Not by place alone:
/// maintenance moves a record to the end of the log, so the last one moved would
/// read as the newest. It is the closest thing to recently-used the index
/// records. A checkpoint that is read but not rewritten does not refresh, so one
/// in use can age out: it costs one prefill, and is written back the newest.
pub(in super::super) fn partition_branch_checkpoints(
    substrate: &Substrate,
) -> (Vec<BranchCheckpointLoc>, Vec<BranchCheckpointLoc>) {
    let mut shed: Vec<BranchCheckpointLoc> = substrate.branch_checkpoint_entries().collect();
    shed.sort_by_key(|(sid, loc)| {
        let written = substrate.branch_checkpoint_id(*sid).stamp();
        (written, loc.segment, loc.offset)
    });
    let kept = shed.split_off(shed.len().saturating_sub(MAX_BRANCH_CHECKPOINTS));
    (kept, shed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::identity::RecordIdentity;
    use crate::persistence::segment::SegmentId;

    fn at(segment: u64, offset: u64) -> RecordLoc {
        RecordLoc {
            segment: SegmentId(segment),
            offset,
            payload_len: 8,
            record_size: 4096,
        }
    }

    fn written(hlc: u64) -> RecordIdentity {
        RecordIdentity {
            origin: 7,
            oseq: hlc,
            gen: 1,
            epoch: 0,
            hlc,
        }
    }

    fn streams(of: &[BranchCheckpointLoc]) -> Vec<u64> {
        of.iter().map(|(sid, _)| sid.0).collect()
    }

    /// **The newest are kept by when they were computed, wherever the log holds
    /// them.** Streams 1.. are computed in order and laid in the log in the
    /// opposite one, as a run of relocations leaves them.
    #[test]
    fn the_newest_by_stamp_are_kept_wherever_they_lie() {
        let n = MAX_BRANCH_CHECKPOINTS as u64 + 3;
        let mut s = Substrate::new();
        for i in 1..=n {
            s.apply_branch_checkpoint_loc(StreamId(i), at(100 - i, 4096), written(i));
        }
        let (kept, shed) = partition_branch_checkpoints(&s);
        assert_eq!(streams(&shed), vec![1, 2, 3]);
        assert_eq!(streams(&kept), (4..=n).collect::<Vec<u64>>());
        assert_eq!(shed[0].1, at(99, 4096));
    }

    /// Records written before stamps are older than any stamped one, and among
    /// themselves the later in the log is the newer.
    #[test]
    fn unstamped_checkpoints_go_first_in_log_order() {
        let mut s = Substrate::new();
        s.apply_branch_checkpoint_loc(StreamId(900), at(1, 4096), RecordIdentity::NONE);
        s.apply_branch_checkpoint_loc(StreamId(901), at(1, 0), RecordIdentity::NONE);
        for i in 1..=MAX_BRANCH_CHECKPOINTS as u64 {
            s.apply_branch_checkpoint_loc(StreamId(i), at(0, i * 4096), written(i));
        }
        let (kept, shed) = partition_branch_checkpoints(&s);
        assert_eq!(streams(&shed), vec![901, 900]);
        assert_eq!(kept.len(), MAX_BRANCH_CHECKPOINTS);
    }

    /// A store at the cap or under it sheds none.
    #[test]
    fn a_store_within_the_cap_sheds_none() {
        let mut s = Substrate::new();
        assert_eq!(partition_branch_checkpoints(&s), (vec![], vec![]));
        for i in 1..=MAX_BRANCH_CHECKPOINTS as u64 {
            s.apply_branch_checkpoint_loc(StreamId(i), at(1, i * 4096), written(i));
        }
        let (kept, shed) = partition_branch_checkpoints(&s);
        assert_eq!((kept.len(), shed.len()), (MAX_BRANCH_CHECKPOINTS, 0));
    }
}
