//! Forks a conversation at its last sealed turn and merges the fork back by
//! reference (`docs/fork_and_merge.md`).
//!
//! **The fork** continues its trunk from a fork point: a fresh timeline whose
//! lineage names the trunk *and* the trunk's last sealed turn, so its history is
//! the trunk up to that turn — selected as the trunk's own turns are — and its
//! own turns after it. Its recurrent memory is the trunk's sealed snapshot,
//! which is the fork point's by construction (`fork_point_matches`). Nothing of
//! the trunk's running turn reaches it, so the trunk may have a turn in flight.
//!
//! **The merge** places the fork's turns behind the trunk's head, right after
//! the fork point, with the trunk's own turns since then on top (§5.1). A
//! timeline is append-only, so that is a rebase (§11.2): the fork's turns are
//! re-recorded at the trunk's next indices, then the trunk's turns sealed since
//! the fork point after them, and the originals retired. Every re-record points
//! at the same chunks; nothing is recomputed. The memory takes the fork's turns
//! in at the head, over the trunk as it stood (§5.3), and is written as the
//! snapshot of the new head, since the snapshot the trunk sealed last has not
//! taken them in.
//!
//! A merge is one recorded operation ([`MergeRecord`]): written before anything
//! moves, finished from the trunk alone by [`Sequence::finish_pending_merge`]
//! after a restart, cleared once the memory's snapshot is queued.

use std::collections::BTreeMap;
use std::ops::Range;
use std::thread;
use std::time::{Duration, Instant};

use super::merge_record::{MergeRecord, MERGING_KEY};
use super::*;
use crate::substrate::Substrate;

/// How long a fork waits for its base turn's snapshot to be durable.
const SNAPSHOT_WAIT: Duration = Duration::from_secs(5);

/// How often the wait looks.
const SNAPSHOT_POLL: Duration = Duration::from_millis(2);

/// What a merge placed on its trunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Merged {
    /// The fork that was merged, tombstoned now.
    pub fork: TimelineId,
    /// The trunk indices the fork's turns hold, in order.
    pub fork_turns: Range<u32>,
    /// Each trunk turn the merge moved after the fork's turns, as its index
    /// before the merge and its index now.
    pub moved: Vec<(u32, u32)>,
}

/// The turns of `timeline` in `range` that hold content — no gap, nothing
/// tombstoned — in order.
fn live_turns(view: &Substrate, timeline: TimelineId, range: Range<u32>) -> Vec<TurnIndex> {
    range
        .map(TurnIndex)
        .filter(|&idx| view.holds_turn(timeline, idx) && !view.is_turn_tombstoned(timeline, idx.0))
        .collect()
}

/// `timeline`'s newest turn that holds content: the last sealed turn a fork
/// continues from.
fn last_sealed(view: &Substrate, timeline: TimelineId) -> Option<TurnIndex> {
    live_turns(view, timeline, 0..view.turn_count(timeline))
        .last()
        .copied()
}

/// Where the trunk's tail lands: its `k`-th live turn since the fork point
/// goes after the fork's `fork_len` turns.
fn moved_to(record: &MergeRecord, fork_len: u32, k: u32) -> u32 {
    record.start + fork_len + k
}

impl Sequence {
    /// Fork this conversation at its last sealed turn onto a fresh timeline
    /// that continues it (`docs/fork_and_merge.md` §4, §11.1).
    ///
    /// The fork's history is this conversation's turns up to that turn, and its
    /// memory the snapshot this conversation sealed with it. A turn in flight
    /// here is no obstacle: nothing of it is sealed, so nothing of it is the
    /// fork's. The fork is durable — it seals, persists and resumes like any
    /// conversation — and keeps its turns' hot copies until it is merged
    /// ([`Self::merge_fork`]) or tombstoned, so the merge finds them resident.
    ///
    /// A conversation that has sealed nothing has nothing to continue: its fork
    /// starts from the system prompt, as [`Self::fork`]'s does, and merges onto
    /// it the same way.
    pub fn fork_continuing(&self) -> crate::Result<Sequence> {
        let trunk = self.target.timeline;
        let fork_timeline = self
            .substrate
            .mint_timeline(self.target.layer, self.target.group);
        self.substrate.mark_timeline_splice_source(fork_timeline);
        let base = last_sealed(&self.substrate.read(), trunk);
        if let Some(base) = base {
            self.await_snapshot_of(base);
            // Both halves of the lineage in one record: a fork whose parent is
            // known and whose fork point is not would inherit the whole trunk,
            // later turns included.
            let lineage = BTreeMap::from([
                (
                    Substrate::FORKED_FROM_KEY.to_string(),
                    trunk.raw().to_string(),
                ),
                (Substrate::FORKED_AT_KEY.to_string(), base.0.to_string()),
            ]);
            self.substrate
                .set_conversation_metadata_many(fork_timeline, &lineage)
                .map_err(ConversationError::Model)?;
        }
        // The lineage is recorded before the slot is made, so the slot's own
        // creation seeds its memory from the trunk's snapshot through it; only
        // a fork of a trunk with nothing sealed takes the prompt branch.
        self.fork_onto(fork_timeline, base.is_none())
    }

    /// Wait, at most [`SNAPSHOT_WAIT`], for the snapshot this conversation's
    /// turn `base` sealed to be durable — the record a fork's memory is seeded
    /// from.
    ///
    /// A seal enqueues its snapshot and returns, so a fork made right after a
    /// turn seals would read the turn before's and continue from that turn,
    /// one turn short (`fork_point_matches`). The record lands within a group
    /// commit; past the wait the fork goes ahead and continues from whichever
    /// turn's snapshot it finds, its K/V and memory still agreeing.
    fn await_snapshot_of(&self, base: TurnIndex) {
        if !self.model_core.carries_recurrent_state {
            return;
        }
        let trunk = self.target.timeline;
        let until = Instant::now() + SNAPSHOT_WAIT;
        while !self.substrate.snapshot_durable(trunk, base.0) {
            if Instant::now() >= until {
                tracing::warn!(
                    "fork of {trunk}: turn {}'s snapshot was not durable within \
                     {SNAPSHOT_WAIT:?} — the fork continues from the newest turn whose \
                     snapshot is",
                    base.0
                );
                return;
            }
            thread::sleep(SNAPSHOT_POLL);
        }
    }

    /// The merge this conversation recorded and has not finished, if any.
    pub fn pending_merge(&self) -> Option<MergeRecord> {
        let view = self.substrate.read();
        let raw = view
            .custom_of(self.target.timeline)?
            .get(MERGING_KEY)?
            .clone();
        if raw.is_empty() {
            return None;
        }
        match raw.parse() {
            Ok(record) => Some(record),
            Err(e) => {
                tracing::warn!(
                    "conversation {} holds an unreadable merge record ({e}) — it is not \
                     finished, and the fork it names stays unmerged",
                    self.target.timeline
                );
                None
            }
        }
    }

    /// Merge `fork` — a fork of this conversation made by
    /// [`Self::fork_continuing`], its request finished — into this
    /// conversation, behind its head (`docs/fork_and_merge.md` §5).
    ///
    /// Refused with a turn in flight here, since the merge moves this
    /// conversation's tail, and while another merge is unfinished. Any of the
    /// fork's turns, or of the tail it moves, that holds no resident copy is
    /// lifted first; one that cannot be lifted fails the merge with the record
    /// standing, so [`Self::finish_pending_merge`] can take it up again.
    pub fn merge_fork(&mut self, fork: TimelineId) -> crate::Result<Merged> {
        if self.turn_in_flight {
            return Err(ConversationError::Channel(
                "merge with a turn in flight: the merge moves the turns sealed since the \
                 fork point, and the running turn would seal over them. Merge once it has \
                 sealed."
                    .into(),
            ));
        }
        if let Some(pending) = self.pending_merge() {
            return Err(ConversationError::Channel(format!(
                "merge of {fork} while the merge of {} is unfinished — finish it first",
                pending.fork
            )));
        }
        let trunk = self.target.timeline;
        let record = {
            let view = self.substrate.read();
            if let Some(parent) = view.parent_timeline(fork) {
                if parent != trunk {
                    return Err(ConversationError::Channel(format!(
                        "merge of {fork} into {trunk}: the fork continues {parent}, not this \
                         conversation"
                    )));
                }
            }
            let start = view.turn_count(trunk);
            let tail_from = view.fork_point(fork).map_or(0, |at| at.0 + 1).min(start);
            let fork_len = live_turns(&view, fork, 0..view.turn_count(fork)).len();
            let tail_len = live_turns(&view, trunk, tail_from..start).len();
            if fork_len == 0 {
                // A fork that sealed nothing — its request failed before its
                // first turn — has nothing to merge, and the trunk keeps its
                // order.
                drop(view);
                self.substrate
                    .tombstone_timeline(fork)
                    .map_err(ConversationError::Model)?;
                return Ok(Merged {
                    fork,
                    fork_turns: start..start,
                    moved: Vec::new(),
                });
            }
            MergeRecord {
                fork,
                start,
                tail_from,
                placements: (fork_len + tail_len) as u32,
            }
        };
        self.substrate
            .set_conversation_metadata(trunk, MERGING_KEY, &record.to_string())
            .map_err(ConversationError::Model)?;
        self.run_merge(record, false)
    }

    /// Finish the merge this conversation recorded and did not finish — after
    /// a restart, or a merge that failed part way. `Ok(None)` when there is
    /// none.
    ///
    /// Picks up where the trunk's turn count says it got to. The memory's
    /// catch-up is run again unless the trunk's snapshot already stands at the
    /// merge's head, which is the snapshot the merge writes once the memory has
    /// taken the fork in. A catch-up run again after the tail's originals were
    /// retired replays the fork's turns over the trunk without that tail.
    pub fn finish_pending_merge(&mut self) -> crate::Result<Option<Merged>> {
        let Some(record) = self.pending_merge() else {
            return Ok(None);
        };
        if self.turn_in_flight {
            return Err(ConversationError::Channel(
                "finishing a merge with a turn in flight".into(),
            ));
        }
        let caught_up = match record.head() {
            Some(head) => self
                .substrate
                .read_recurrent_snapshot(self.target.timeline)?
                .is_some_and(|snapshot| snapshot.turn_index == head),
            None => true,
        };
        self.run_merge(record, caught_up).map(Some)
    }

    /// Carry out `record` from wherever the trunk's turn count says it got to.
    fn run_merge(&mut self, record: MergeRecord, caught_up: bool) -> crate::Result<Merged> {
        let trunk = self.target.timeline;
        let fork = record.fork;
        let (fork_turns, tail) = {
            let view = self.substrate.read();
            (
                live_turns(&view, fork, 0..view.turn_count(fork)),
                live_turns(&view, trunk, record.tail_from..record.start),
            )
        };
        let fork_len = fork_turns.len() as u32;
        let sources: Vec<(TimelineId, TurnIndex)> = fork_turns
            .iter()
            .map(|&idx| (fork, idx))
            .chain(tail.iter().map(|&idx| (trunk, idx)))
            .collect();
        let placed = record.placed(self.substrate.read().turn_count(trunk));
        if placed < record.placements && sources.len() as u32 != record.placements {
            return Err(ConversationError::Channel(format!(
                "merge of {fork} into {trunk}: the record places {} turns and {} are there to \
                 place — the fork or the trunk's tail changed under it",
                record.placements,
                sources.len()
            )));
        }

        let remaining = &sources[(placed as usize).min(sources.len())..];
        self.lift_for_merge(remaining)?;
        let couplings = {
            let view = self.substrate.read();
            (view.couplings_of(fork), view.couplings_of(trunk))
        };
        let mut caught_up = caught_up;
        for (k, &(timeline, idx)) in sources.iter().enumerate().skip(placed as usize) {
            // The memory takes the fork in once its turns are all down, over
            // the trunk as it stood: before the tail is placed after them.
            if k as u32 == fork_len && !caught_up {
                self.catch_memory_up_to(
                    &(record.start..record.start + fork_len).collect::<Vec<_>>(),
                )?;
                caught_up = true;
            }
            let (role, tags) = (
                self.substrate
                    .turn_role(timeline, idx)
                    .unwrap_or(Role::Assistant),
                self.substrate.read().turn_tags(timeline, idx),
            );
            let at = self
                .substrate
                .adopt_own_turn(timeline, idx, trunk, role, tags)
                .map_err(ConversationError::Model)?;
            if at.0 != record.start + k as u32 {
                return Err(ConversationError::Channel(format!(
                    "merge of {fork} into {trunk}: placement {k} landed at turn {} — something \
                     else wrote to the trunk during the merge",
                    at.0
                )));
            }
            // A call and the response after it stay one exchange — when the
            // response is the very next turn placed.
            let coupled = if timeline == fork {
                &couplings.0
            } else {
                &couplings.1
            };
            let next_is_its_response =
                sources.get(k + 1) == Some(&(timeline, TurnIndex(idx.0 + 1)));
            if coupled.contains(&idx.0) && next_is_its_response {
                self.substrate
                    .couple_turn(trunk, at.0)
                    .map_err(ConversationError::Model)?;
            }
        }
        if !caught_up && fork_len > 0 {
            self.catch_memory_up_to(&(record.start..record.start + fork_len).collect::<Vec<_>>())?;
        }

        // The tail is whole until its first original is retired, and every fork
        // is re-pointed before that; a merge taken up again after it has
        // nothing left to re-point.
        let moved: Vec<(u32, u32)> = if fork_len + tail.len() as u32 == record.placements {
            tail.iter()
                .enumerate()
                .map(|(k, idx)| (idx.0, moved_to(&record, fork_len, k as u32)))
                .collect()
        } else {
            Vec::new()
        };
        self.repoint_forks_of_moved_tail(&record, &moved);
        // The originals go once every fork based on one points at its copy.
        let originals = live_turns(
            &self.substrate.read(),
            trunk,
            record.tail_from..record.start,
        );
        for idx in originals {
            self.substrate
                .tombstone_turn(trunk, idx.0)
                .map_err(ConversationError::Model)?;
        }
        if let Some(head) = record.head() {
            self.snapshot_memory_at(head)?;
        }
        self.substrate
            .set_conversation_metadata(trunk, MERGING_KEY, "")
            .map_err(ConversationError::Model)?;
        self.substrate
            .tombstone_timeline(fork)
            .map_err(ConversationError::Model)?;
        Ok(Merged {
            fork,
            fork_turns: record.start..record.start + fork_len,
            moved,
        })
    }

    /// Move the fork point of every other fork of this conversation based on a
    /// turn the merge moved to that turn's new index, so its history keeps its
    /// base. Its base now comes after the merged fork's turns, which is where
    /// the merge put them.
    fn repoint_forks_of_moved_tail(&self, record: &MergeRecord, moved: &[(u32, u32)]) {
        if moved.is_empty() {
            return;
        }
        let trunk = self.target.timeline;
        let forks = self
            .substrate
            .find_timelines_by_metadata(Substrate::FORKED_FROM_KEY, &trunk.raw().to_string());
        for other in forks.into_iter().filter(|&tl| tl != record.fork) {
            self.substrate.update_conversation_metadata(
                other,
                Substrate::FORKED_AT_KEY,
                |_, at| {
                    let at: u32 = at?.parse().ok()?;
                    moved
                        .iter()
                        .find(|&&(old, _)| old == at)
                        .map(|&(_, new)| new.to_string())
                },
            );
        }
    }

    /// Lift every turn of `turns` that holds no resident copy, so the merge can
    /// take it by reference; refused when one cannot be lifted.
    fn lift_for_merge(&self, turns: &[(TimelineId, TurnIndex)]) -> crate::Result<()> {
        let missing: Vec<TurnKey> = turns
            .iter()
            .filter(|&&(timeline, idx)| !self.substrate.holds_resident_kv(timeline, idx))
            .map(|&(timeline, idx)| TurnKey::new(timeline, idx))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let (tx, rx) = flume::bounded(1);
        self.scheduler_tx
            .send(SchedulerRequest::ElevateTurns {
                conversation: self.substrate.clone(),
                turns: missing.clone(),
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone)?;
        let resident = replied(&rx).map_err(|_| ConversationError::SchedulerGone)?;
        if resident < missing.len() {
            return Err(ConversationError::Channel(format!(
                "merge: {} of {} turns to place could not be lifted from cold — the merge \
                 stands recorded and is finished once they can",
                missing.len() - resident,
                missing.len()
            )));
        }
        Ok(())
    }

    /// Write this conversation's live recurrent memory as the snapshot of its
    /// turn `turn_index`.
    fn snapshot_memory_at(&self, turn_index: u32) -> crate::Result<bool> {
        if !self.model_core.carries_recurrent_state {
            return Ok(false);
        }
        let (tx, rx) = flume::bounded(1);
        self.scheduler_tx
            .send(SchedulerRequest::SnapshotRecurrent {
                sequence_id: self.id,
                turn_index,
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone)?;
        replied(&rx).map_err(|_| ConversationError::SchedulerGone)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{GroupId, LayerId};
    use crate::substrate::RestoredTurn;

    fn turn(tokens: &[u32]) -> RestoredTurn {
        RestoredTurn {
            layout: TurnLayout::new(Vec::new()),
            token_ids: TokenBuffer::from(tokens.to_vec()),
            token_count: tokens.len(),
            cold: None,
            block_start: 0,
            block_end: 0,
        }
    }

    /// **A merge places what holds content**: a gap — a turn still arriving —
    /// and a turn already retired are skipped, the rest kept in order, and the
    /// newest of them is the last sealed turn a fork continues from.
    #[test]
    fn a_merge_places_the_turns_that_hold_content() {
        let mut sub = Substrate::new();
        let tl = TimelineId::for_test(7);
        sub.register_timeline(tl, LayerId::for_test(1), GroupId::for_test(1));
        sub.place_turn(tl, TurnIndex(0), turn(&[1]));
        sub.place_turn(tl, TurnIndex(2), turn(&[3]));
        sub.place_turn(tl, TurnIndex(3), turn(&[4]));
        sub.place_turn(tl, TurnIndex(4), turn(&[5]));
        sub.tombstone_turn(tl, 3);

        assert_eq!(
            live_turns(&sub, tl, 0..5),
            vec![TurnIndex(0), TurnIndex(2), TurnIndex(4)]
        );
        assert_eq!(live_turns(&sub, tl, 1..4), vec![TurnIndex(2)]);
        assert_eq!(last_sealed(&sub, tl), Some(TurnIndex(4)));
        sub.tombstone_turn(tl, 4);
        assert_eq!(last_sealed(&sub, tl), Some(TurnIndex(2)));
    }

    /// The tail lands after the fork's turns, in its own order.
    #[test]
    fn the_tail_lands_after_the_forks_turns() {
        let record = MergeRecord {
            fork: TimelineId::for_test(20),
            start: 6,
            tail_from: 4,
            placements: 5,
        };
        assert_eq!(moved_to(&record, 3, 0), 9);
        assert_eq!(moved_to(&record, 3, 1), 10);
        assert_eq!(record.head(), Some(10));
    }
}
