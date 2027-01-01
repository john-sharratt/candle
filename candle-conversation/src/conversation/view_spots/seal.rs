//! The prefill of one view spot, and what its holders wait on.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use flume::Sender;

use super::{HeldSpot, SpotSpec};
use crate::conversation::prefix_state::{chain_of, state_after};
use crate::conversation::sequence_sections::alloc_scratch_slot_on;
use crate::error::ConversationError;
use crate::persistence::content_hash::section_stream_id;
use crate::persistence::streams::ContentAddress;
use crate::projection::Conversation;
use crate::scheduler::exported_state::SharedState;
use crate::scheduler::section_heads::{HeadRead, HeadRoot};
use crate::scheduler::{RestoreItem, SchedulerRequest};
use crate::SectionSeal;

/// A spot's seal: `None` while it is being prefilled, then how it ended.
pub(super) struct SpotSeal {
    outcome: Mutex<Option<Result<(), String>>>,
    settled: Condvar,
}

impl SpotSeal {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(None),
            settled: Condvar::new(),
        })
    }

    pub(super) fn settle(&self, outcome: Result<(), String>) {
        *self.outcome.lock().unwrap() = Some(outcome);
        self.settled.notify_all();
    }

    /// How it ended, `None` while it runs.
    pub(super) fn outcome(&self) -> Option<Result<(), String>> {
        self.outcome.lock().unwrap().clone()
    }

    pub(super) fn wait(&self) -> Result<(), String> {
        let mut outcome = self.outcome.lock().unwrap();
        loop {
            match outcome.as_ref() {
                Some(settled) => return settled.clone(),
                None => outcome = self.settled.wait(outcome).unwrap(),
            }
        }
    }
}

/// Everything the thread sealing one spot needs, with a hold of its own on it.
pub(super) struct SealJob {
    pub scheduler_tx: Sender<SchedulerRequest>,
    pub substrate: Conversation,
    pub spot: Arc<HeldSpot>,
    pub debug_name: String,
    pub address: ContentAddress,
    pub spec: SpotSpec,
    /// Whether it is in the log under `address` already, and is read from there.
    pub restore: bool,
}

/// **A job that goes without having settled its spot has failed it**: one whose
/// thread panicked or never started. Who waits for the spot holds its
/// conversation while it does.
impl Drop for SealJob {
    fn drop(&mut self) {
        if self.spot.seal.outcome().is_none() {
            let stopped = "its prefill stopped before it was sealed";
            tracing::warn!(spot = %self.debug_name, "view spot failed to seal: {stopped}");
            self.spot.seal.settle(Err(stopped.to_string()));
        }
    }
}

impl SealJob {
    pub(super) fn run(self) {
        let started = Instant::now();
        let sealed = self.seal();
        match &sealed {
            Ok(()) => tracing::debug!(
                spot = %self.debug_name,
                tokens = self.spec.tokens.len(),
                total_ms = started.elapsed().as_millis() as u64,
                "view spot sealed"
            ),
            Err(e) => tracing::warn!(spot = %self.debug_name, "view spot failed to seal: {e}"),
        }
        self.spot.seal.settle(sealed.map_err(|e| e.to_string()));
    }

    fn seal(&self) -> crate::Result<()> {
        let state = state_after(&self.scheduler_tx, &self.substrate, &self.spec.recurrence)?;
        if self.restore {
            self.read_back()?;
        } else {
            self.prefill(state.clone())?;
        }
        // Before its readers hear of it: their turns find the knot there.
        if let Some(tokens) = self.spec.knot {
            self.scheduler_tx
                .send(SchedulerRequest::SetViewKnot {
                    conversation: self.substrate.clone(),
                    section: self.spot.section(),
                    root: Arc::new(self.knot_root(state)),
                    tokens,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
        }
        Ok(())
    }

    /// Have the spot back from the log.
    fn read_back(&self) -> crate::Result<()> {
        let (tx, rx) = flume::bounded(1);
        self.scheduler_tx
            .send(SchedulerRequest::RestoreSection {
                conversation: self.substrate.clone(),
                item: RestoreItem::read(
                    &self.substrate,
                    self.spot.section(),
                    section_stream_id(self.address),
                    self.spec.tokens.clone(),
                ),
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone)?;
        rx.recv().map_err(|_| ConversationError::SchedulerGone)??;
        self.substrate.record_section_loads(1, 0);
        Ok(())
    }

    fn prefill(&self, start: Option<SharedState>) -> crate::Result<()> {
        let slot = alloc_scratch_slot_on(&self.scheduler_tx, &self.substrate)?;
        let (tx, rx) = flume::bounded(1);
        let sent = self
            .scheduler_tx
            .send(SchedulerRequest::IngestSection {
                sequence_id: slot,
                section_id: self.spot.section(),
                prefix: self.spec.behind.clone(),
                tokens: self.spec.tokens.clone(),
                address: self.address,
                debug_name: self.debug_name.clone(),
                seal: SectionSeal::Member {
                    level: self.spec.level,
                },
                start,
                // The state each spot starts from is computed for it
                // (`state_after`), never taken from another's end.
                continued: false,
                band: self.spec.band,
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone);
        let sealed = sent.and_then(|()| rx.recv().map_err(|_| ConversationError::SchedulerGone)?);
        let _ = self
            .scheduler_tx
            .send(SchedulerRequest::FreeSequence { sequence_id: slot });
        sealed.map(|_| ())
    }

    /// What the knots of the spot's slot are read behind: what each spot is sealed
    /// behind, in the recurrent `state` each starts from.
    fn knot_root(&self, state: Option<SharedState>) -> HeadRoot {
        let read = HeadRead::Header;
        let (behind, _) = chain_of(&self.substrate, &self.spec.behind);
        HeadRoot {
            prefix: self.spec.behind.clone(),
            state,
            read,
            key: behind.lo.wrapping_add(read.key()),
        }
    }
}
