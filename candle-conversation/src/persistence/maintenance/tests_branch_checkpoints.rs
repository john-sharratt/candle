//! Tests that maintenance sheds the prompt branch checkpoints past the cap, and
//! nothing else.
//!
//! A checkpoint is the one record maintenance may drop while the index names it:
//! a cache, computed again from the prompt. Each test holds the rest of the
//! store to exactly what it was — the same values, held by the same records, with
//! the same bytes — across the op and across a reopen.

use super::*;

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use crate::persistence::compaction::MAX_BRANCH_CHECKPOINTS;

    use crate::persistence::content_hash::snapshot_stream_id;

    use crate::persistence::identity::Stamped;

    use crate::persistence::record::CustomObjectPayload;

    use crate::persistence::SubstratePersistence;

    use crate::substrate::Substrate;

    use std::path::Path;

    use super::super::tests_support::tests::{
        chunk_payload, identities_on_disk, sealed_log, snapshot_payload, tmp_dir, turn_decl,
    };

    const CAP: u64 = MAX_BRANCH_CHECKPOINTS as u64;

    /// The stream of the `i`th checkpoint, counted from 1.
    fn branch(i: u64) -> StreamId {
        StreamId(0xB000 + i)
    }

    /// The `i`th checkpoint's bytes: as long as each other, unlike each other.
    fn state(i: u64) -> Vec<u8> {
        vec![i as u8; 9_000]
    }

    fn checkpoint(sp: &mut SubstratePersistence, substrate: &mut Substrate, i: u64) -> RecordLoc {
        let Stamped { value: loc, id } =
            sp.write_branch_checkpoint(branch(i), &[&state(i)]).unwrap();
        substrate.apply_branch_checkpoint_loc(branch(i), loc, id);
        loc
    }

    fn open(dir: &Path) -> (Substrate, SubstratePersistence) {
        let mut substrate = Substrate::new();
        let sp = SubstratePersistence::open_in_with_substrate(dir, &mut substrate).unwrap();
        (substrate, sp)
    }

    /// Everything the substrate holds but its branch checkpoints, each value
    /// with the record behind it.
    fn all_but_checkpoints(substrate: &Substrate) -> String {
        substrate
            .replicated_state()
            .lines()
            .filter(|l| !l.starts_with("branch "))
            .map(|l| format!("{l}\n"))
            .collect()
    }

    /// The streams of the checkpoints `substrate` holds, in order.
    fn held(substrate: &Substrate) -> Vec<u64> {
        let mut out: Vec<u64> = substrate
            .branch_checkpoint_entries()
            .map(|(sid, _)| sid.0)
            .collect();
        out.sort_unstable();
        out
    }

    /// Every record on disk that is neither a checkpoint nor derived, by
    /// identity, with its bytes as they travel.
    fn others_on_disk(dir: &Path) -> BTreeMap<(u64, u64), (RecordType, Vec<u8>)> {
        let records = identities_on_disk(dir);
        let (_, mut sp) = open(dir);
        records
            .into_iter()
            .filter(|(rt, ..)| {
                !matches!(
                    rt,
                    RecordType::BranchCheckpoint | RecordType::HeaderIndex | RecordType::Replica
                )
            })
            .map(|(rt, _, _, id)| {
                let bytes = sp.read_event(id.origin, id.oseq).unwrap().unwrap();
                ((id.origin, id.oseq), (rt, bytes))
            })
            .collect()
    }

    /// A store whose sealed segment 1 holds one of each kind of record a
    /// segment carries, between the checkpoints `1..=n`.
    fn store(tag: &str, n: u64) -> std::path::PathBuf {
        let dir = tmp_dir(tag);
        let (mut substrate, mut sp) = open(&dir);
        let decl = turn_decl(909, 0);
        let sid = decl.stream_id();
        checkpoint(&mut sp, &mut substrate, 1);
        sp.declare_stream(&decl).unwrap();
        sp.write_chunk(sid, 0, 32, 4, None, &chunk_payload(1))
            .unwrap();
        sp.write_chunk(sid, 1, 32, 4, None, &chunk_payload(2))
            .unwrap();
        checkpoint(&mut sp, &mut substrate, 2);
        sp.append_tokens(sid, &[7u8; 256]).unwrap();
        let id = sp.mint();
        sp.append_wide_q_sigs(sid, b"signature", id).unwrap();
        let id = sp.mint();
        sp.append_turn_index_page(sid, b"index-page", id).unwrap();
        let id = sp.mint();
        sp.append_projection_events(sid, b"events", id).unwrap();
        let id = sp.mint();
        sp.append_dedup_codes(sid, b"codes", id).unwrap();
        sp.commit_stream(sid, 1).unwrap();
        sp.write_snapshot(snapshot_stream_id(909), &[&snapshot_payload(909, 0, 0x5A)])
            .unwrap();
        let object = CustomObjectPayload::new("journal/1", serde_json::json!({ "kept": true }));
        let id = sp.mint();
        sp.write_custom_object(&object, id).unwrap();
        sp.write_npc(&crate::persistence::test_npc(7, "Wyneth"))
            .unwrap();
        // With no reason: a marker is written again from RAM, which holds what it
        // ends and not why.
        sp.write_tombstone(404, None).unwrap();
        sp.write_section_tombstone(0x5000, None, None).unwrap();
        for i in 3..=n {
            checkpoint(&mut sp, &mut substrate, i);
        }
        sp.commit().unwrap();
        sp.seal_active().unwrap();
        dir
    }

    /// **An op sheds the oldest checkpoints past the cap and carries every other
    /// record byte for byte**, and a reopen finds the same: the store's other
    /// values, held by the same records, and the newest checkpoints readable.
    #[test]
    fn the_checkpoints_past_the_cap_go_and_every_other_record_stays() {
        let n = CAP + 3;
        let dir = store("brck_shed", n);
        let disk_before = others_on_disk(&dir);
        assert_eq!(disk_before.len(), 14, "one of each record, and two chunks");
        let (mut substrate, mut sp) = open(&dir);
        let state_before = all_but_checkpoints(&substrate);
        assert_eq!(held(&substrate).len() as u64, n);
        let size = substrate
            .branch_checkpoint_loc(branch(1))
            .unwrap()
            .record_size;

        // Counted: the segment's own records less the three shed.
        let live = sp.segment_liveness(&substrate)[&SegmentId(1)];
        let on_disk: u64 = sp.segment_sizes().unwrap().sealed[0].total_bytes;
        let derived = on_disk - live - 3 * size;
        assert!(
            derived < 2 * 4096 + 1,
            "all but the shed and the header index count live, not {derived} short"
        );

        let plan = sp.plan_maintenance(&substrate, true).unwrap().unwrap();
        assert_eq!(plan.op(), MaintenanceOp::Compact(SegmentId(1)));
        let shed: Vec<StreamId> = plan.branch_checkpoints_shed.iter().map(|r| r.0).collect();
        assert_eq!(shed, vec![branch(1), branch(2), branch(3)]);
        assert_eq!(plan.branch_checkpoint_relocs.len() as u64, CAP);
        let result = sp.execute_maintenance(&plan).unwrap();
        let stranded = result.apply_to_substrate(&plan, &mut substrate);
        assert!(stranded.is_empty(), "nothing is named in the dropped file");
        sp.finish_maintenance(&plan, &stranded).unwrap().unlink();
        assert!(!sealed_log(&dir, 1).exists());

        let kept: Vec<u64> = (4..=n).map(|i| branch(i).0).collect();
        for reopened in [false, true] {
            if reopened {
                drop(sp);
                (substrate, sp) = open(&dir);
            }
            assert_eq!(held(&substrate), kept, "reopened: {reopened}");
            assert_eq!(all_but_checkpoints(&substrate), state_before);
            assert_eq!(substrate.branch_checkpoint_loc(branch(1)), None);
            assert!(!sp.snapshot_locs.contains_key(&branch(1).0));
            for i in 4..=n {
                let loc = substrate.branch_checkpoint_loc(branch(i)).unwrap();
                assert_eq!(sp.read_record_payload(&loc).unwrap(), state(i));
            }
        }
        drop(sp);
        let disk_after = others_on_disk(&dir);
        let changed: Vec<(RecordType, String, Option<String>)> = disk_before
            .iter()
            .filter(|&(id, was)| disk_after.get(id) != Some(was))
            .map(|(id, (rt, was))| {
                let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
                (*rt, text(was), disk_after.get(id).map(|(_, b)| text(b)))
            })
            .collect();
        assert_eq!(changed, vec![], "each record as it was, byte for byte");
        assert_eq!(disk_after.len(), disk_before.len(), "and no other");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// **A segment of nothing but stale checkpoints is dropped, and the store
    /// then settles**: no op is left to run, so nothing is carried round and
    /// round.
    #[test]
    fn a_segment_of_stale_checkpoints_is_dropped_and_the_store_settles() {
        let dir = tmp_dir("brck_drop");
        let (mut substrate, mut sp) = open(&dir);
        for i in 1..=5 {
            checkpoint(&mut sp, &mut substrate, i);
        }
        sp.commit().unwrap();
        sp.seal_active().unwrap();
        for i in 6..=5 + CAP {
            checkpoint(&mut sp, &mut substrate, i);
        }
        sp.commit().unwrap();
        assert_eq!(
            sp.run_maintenance(&mut substrate).unwrap(),
            Some(MaintenanceOp::Drop(SegmentId(1)))
        );
        assert!(!sealed_log(&dir, 1).exists());
        let kept: Vec<u64> = (6..=5 + CAP).map(|i| branch(i).0).collect();
        assert_eq!(held(&substrate), kept);
        assert_eq!(sp.run_maintenance(&mut substrate).unwrap(), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// **A checkpoint computed again while the op runs stays**: the record the
    /// op shed is another one, and its prompt's state is read from the new.
    #[test]
    fn a_checkpoint_computed_again_during_the_op_stays() {
        let dir = store("brck_race", CAP + 1);
        let (mut substrate, mut sp) = open(&dir);
        let plan = sp.plan_maintenance(&substrate, true).unwrap().unwrap();
        assert_eq!(plan.branch_checkpoints_shed.len(), 1);
        assert_eq!(plan.branch_checkpoints_shed[0].0, branch(1));
        let again = checkpoint(&mut sp, &mut substrate, 1);
        let result = sp.execute_maintenance(&plan).unwrap();
        let stranded = result.apply_to_substrate(&plan, &mut substrate);
        sp.finish_maintenance(&plan, &stranded).unwrap().unlink();
        assert_eq!(substrate.branch_checkpoint_loc(branch(1)), Some(again));
        assert_eq!(sp.snapshot_locs.get(&branch(1).0), Some(&again));
        assert_eq!(sp.read_record_payload(&again).unwrap(), state(1));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// **An op that never applies leaves the shed checkpoints indexed and
    /// readable**: their file is still there.
    #[test]
    fn an_op_that_never_applies_sheds_nothing() {
        let dir = store("brck_abandoned", CAP + 1);
        let (substrate, mut sp) = open(&dir);
        let plan = sp.plan_maintenance(&substrate, true).unwrap().unwrap();
        assert_eq!(plan.branch_checkpoints_shed.len(), 1);
        let mut run = sp.begin_maintenance(&plan).unwrap();
        while sp.relocate_batch(&plan, &mut run, u64::MAX).unwrap() {}
        sp.unwind_relocation(&plan, &run, &substrate, "test");
        let loc = substrate.branch_checkpoint_loc(branch(1)).unwrap();
        assert_eq!(loc.segment, SegmentId(1));
        assert_eq!(sp.read_record_payload(&loc).unwrap(), state(1));
        std::fs::remove_dir_all(&dir).ok();
    }
}
