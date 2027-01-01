//! The prefill of one view spot, and what its holders wait on.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use flume::Sender;

use super::{HeldSpot, SpotSpec};
use crate::conversation::prefix_state::{chain_of, state_after};
use crate::conversation::sequence_sections::alloc_scratch_slot_on;
use crate::error::ConversationError;
use crate::persistence::streams::ContentAddress;
use crate::projection::Conversation;
use crate::scheduler::exported_state::SharedState;
use crate::scheduler::section_heads::{HeadRead, HeadRoot};
use crate::scheduler::SchedulerRequest;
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
    pub spot: HeldSpot,
    pub debug_name: String,
    pub address: ContentAddress,
    pub spec: SpotSpec,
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
        let start = state_after(&self.scheduler_tx, &self.substrate, &self.spec.recurrence)?;
        let knot_state = start.clone();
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
                band: self.spec.band,
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone);
        let sealed = sent.and_then(|()| rx.recv().map_err(|_| ConversationError::SchedulerGone)?);
        let _ = self
            .scheduler_tx
            .send(SchedulerRequest::FreeSequence { sequence_id: slot });
        sealed?;
        // Before its readers hear of it: their turns find the knot there.
        if let Some(tokens) = self.spec.knot {
            self.scheduler_tx
                .send(SchedulerRequest::SetViewKnot {
                    conversation: self.substrate.clone(),
                    section: self.spot.section(),
                    root: Arc::new(self.knot_root(knot_state)),
                    tokens,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
        }
        Ok(())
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
