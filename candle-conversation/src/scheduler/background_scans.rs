//! Background launches on the scheduler's gallery arena, one per loop pass.
//!
//! A raw group scan ([`Conversation::scan_group_votes`]) — an offline caller
//! scoring its own probes against the resident gallery — waits here, and so do
//! the chunk-exclusion learner's launches, held and sent from its own thread
//! (`docs/incremental_chunk_exclusion.md` §4.6). Served with the requests the
//! moment they arrived, a learner's run of launches went back to back between
//! two waves: 19 questions entering the sample held decode at ~60 t/s for ~10 s
//! on BlackWorld (2026-11-17).
//!
//! The work is background, so it is paced by the loop rather than by the
//! decode step: one launch per loop iteration, which a decode quantum bounds to
//! one per `wave_slice`. A live turn waits on at most one launch a quantum
//! while the queue drains, and the queue drains whatever else is running. Raw
//! scans are served before held launches.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::time::Duration;

use flume::Sender;

use super::warm_split::WarmKind;
use super::Scheduler;
use crate::persistence::streams::StreamId;
use crate::projection::{Conversation, GroupId, GroupVotes};
use crate::provenance::gallery_arena::{GroupSet, HeldScan, Keep, ScanReply};
use crate::provenance::ProbeRows;

/// A batch of probes scored raw against a belief group's files — the
/// [`super::SchedulerRequest::ScanGroupVotes`] it arrived as.
pub(super) struct ScanVotesJob {
    pub(super) conversation: Conversation,
    pub(super) group: GroupId,
    pub(super) calibrations: bool,
    pub(super) masked: HashSet<StreamId>,
    pub(super) excluded: HashMap<StreamId, Vec<Range<usize>>>,
    pub(super) probes: Vec<Vec<ProbeRows>>,
    /// The signed layers to scan; `None` for every layer.
    pub(super) groups: Option<GroupSet>,
    /// Which of the turns' tokens the card holds for the scan.
    pub(super) keep: Keep,
    /// The votes, or `None` when this scheduler has no arena.
    pub(super) response_tx: Sender<Option<candle::Result<GroupVotes>>>,
}

/// One background launch sent from another thread — a chunk-exclusion
/// learner's job (`docs/incremental_chunk_exclusion.md` §4.6) — and where its
/// answer goes.
pub(super) struct HeldJob {
    pub(super) scan: HeldScan,
    pub(super) response_tx: Sender<ScanReply>,
}

/// The queued background launches.
#[derive(Default)]
pub(super) struct BackgroundScans {
    /// Raw group scans, served before held launches.
    scans: VecDeque<ScanVotesJob>,
    /// Held launches.
    held: VecDeque<HeldJob>,
}

impl Scheduler {
    /// How long an otherwise idle loop may wait for a request before it owes
    /// the background queue its next launch: `None` with nothing queued (block
    /// as usual), zero while anything is.
    pub(super) fn background_wait(&self) -> Option<Duration> {
        let queued = &self.background;
        if queued.scans.is_empty() && queued.held.is_empty() {
            return None;
        }
        Some(Duration::ZERO)
    }

    /// Queue one raw group scan; [`Self::step_background`] runs it on a later
    /// loop iteration.
    pub(super) fn queue_group_scan(&mut self, job: ScanVotesJob) {
        self.background.scans.push_back(job);
    }

    /// Queue one background launch; [`Self::step_background`] runs it on a
    /// later loop iteration, so a run of them never stands between two waves.
    pub(super) fn queue_held_scan(&mut self, job: HeldJob) {
        self.background.held.push_back(job);
    }

    /// Drop every queued raw scan for `conversation`'s substrate — it has
    /// detached, and nothing on this thread may refer to it afterwards. A
    /// dropped scan's reply channel closes, which its caller reads as the
    /// engine having gone.
    pub(super) fn forget_background(&mut self, conversation: &Conversation) {
        self.background
            .scans
            .retain(|scan| !scan.conversation.same_substrate(conversation));
    }

    /// Run one queued raw group scan, or with none queued one held launch.
    /// Returns the kind it ran, `None` with nothing queued.
    pub(super) fn step_background(&mut self) -> Option<WarmKind> {
        if let Some(scan) = self.background.scans.pop_front() {
            let votes = self.gallery_arena.as_deref().map(|arena| {
                scan.conversation.scan_group_votes(
                    scan.group,
                    scan.calibrations,
                    &scan.masked,
                    &scan.excluded,
                    &scan.probes,
                    scan.groups,
                    scan.keep,
                    arena,
                )
            });
            // A caller that has gone away has nothing left to wait for.
            let _ = scan.response_tx.send(votes);
            return Some(WarmKind::Scan);
        }
        let held = self.background.held.pop_front()?;
        let reply = match self.gallery_arena.as_deref() {
            Some(arena) => held.scan.run(arena),
            None => held.scan.no_arena(),
        };
        // A caller that has gone away has nothing left to wait for.
        let _ = held.response_tx.send(reply);
        Some(WarmKind::Held)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_substrate::open;
    use super::super::tests::make_test_scheduler;
    use super::{ScanVotesJob, WarmKind};
    use crate::projection::GroupId;
    use crate::provenance::gallery_arena::Keep;
    use std::collections::{HashMap, HashSet};
    use std::time::Duration;

    /// **A raw group scan is answered on a later step, not when it arrives** —
    /// here `None`, a scheduler with no arena — and the drained queue stops
    /// shortening the idle wait.
    #[test]
    fn a_group_scan_is_answered_on_the_next_step() {
        let dir = tempfile::tempdir().unwrap();
        let conv = open(dir.path());
        let (mut sched, _tx) = make_test_scheduler();
        assert_eq!(sched.background_wait(), None, "nothing queued blocks");
        let (reply_tx, reply_rx) = flume::bounded(1);
        sched.queue_group_scan(ScanVotesJob {
            conversation: conv,
            group: GroupId::from_raw(1).unwrap(),
            calibrations: true,
            masked: HashSet::new(),
            excluded: HashMap::new(),
            probes: Vec::new(),
            groups: None,
            keep: Keep::All,
            response_tx: reply_tx,
        });
        assert_eq!(sched.background_wait(), Some(Duration::ZERO));
        assert!(reply_rx.try_recv().is_err(), "the caller is still waiting");

        assert_eq!(sched.step_background(), Some(WarmKind::Scan));
        assert!(
            reply_rx.try_recv().unwrap().is_none(),
            "no arena on this scheduler"
        );
        assert!(
            sched.step_background().is_none(),
            "the scan was the whole queue"
        );
        assert_eq!(sched.background_wait(), None);
    }

    /// **A detached substrate's queued scans are dropped**, and their callers
    /// hear the channel close.
    #[test]
    fn forgetting_a_substrate_drops_its_scans() {
        let dir = tempfile::tempdir().unwrap();
        let conv = open(dir.path());
        let (mut sched, _tx) = make_test_scheduler();
        let (reply_tx, reply_rx) = flume::bounded(1);
        sched.queue_group_scan(ScanVotesJob {
            conversation: conv.clone(),
            group: GroupId::from_raw(1).unwrap(),
            calibrations: false,
            masked: HashSet::new(),
            excluded: HashMap::new(),
            probes: Vec::new(),
            groups: None,
            keep: Keep::All,
            response_tx: reply_tx,
        });
        sched.forget_background(&conv);
        assert_eq!(sched.background_wait(), None);
        assert!(reply_rx.recv().is_err(), "the reply channel closed");
    }

    /// **A background launch is queued, not run, as it arrives, and answered
    /// one a step.** Two arrive by request; neither is answered until a step
    /// runs, and each step answers one — here that the scheduler has no arena.
    #[test]
    fn background_launches_are_answered_one_a_step() {
        use super::super::SchedulerRequest;
        use crate::provenance::gallery_arena::{HeldScan, ScanAnswer};

        let (mut sched, _tx) = make_test_scheduler();
        let mut replies = Vec::new();
        for _ in 0..2 {
            let (response_tx, response_rx) = flume::bounded(1);
            assert!(sched.handle_request(SchedulerRequest::ArenaScan {
                scan: HeldScan::stats(&[], &[]),
                response_tx,
                background: true,
            }));
            replies.push(response_rx);
        }
        assert!(replies.iter().all(|r| r.try_recv().is_err()), "both wait");
        assert_eq!(sched.background_wait(), Some(Duration::ZERO));

        assert_eq!(
            sched.step_background(),
            Some(WarmKind::Held),
            "a step names the kind it ran"
        );
        assert!(matches!(
            replies[0].try_recv().unwrap().answer,
            ScanAnswer::Stats(Err(_))
        ));
        assert!(replies[1].try_recv().is_err(), "the second waits a step");
        assert!(sched.step_background().is_some());
        assert!(replies[1].try_recv().is_ok());
        assert!(sched.step_background().is_none());
        assert_eq!(sched.background_wait(), None);
    }
}
