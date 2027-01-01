//! The spots a world fills, each sealed once and held while someone reads it
//! (`docs/perception_view.md` §7).
//!
//! A spot is a transient section: claimed by what it is sealed behind and its
//! tokens ([`PlainPromptFrames::acquire_at`]), never written to the log, never in
//! the provenance gallery, in VRAM from its seal until its last holder lets it
//! go. Several characters that want one spot at once wait for one prefill: the
//! first hold starts it, and the rest wait on the same [`SpotSeal`].
//!
//! A **kept** spot ([`ViewSpots::keep`]) is a section of the log like any other of
//! the prompt's, read back from it after a restart. It stays until it is
//! [superseded](HeldSpot::supersede) and nobody reads it any more.
//!
//! - `seal`: the prefill of one spot, and what its holders wait on;
//! - `standing`: what stands in the slots that are kept, and what comes after it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use flume::Sender;

use super::prefix_state::chain_of;
use crate::error::ConversationError;
use crate::persistence::content_hash::{hash_tokens, kept_spot_prefix, view_spot_prefix};
use crate::persistence::streams::ContentAddress;
use crate::projection::{Conversation, DecodePriority, PlainPromptFrames, PrefixItem, SectionId};
use crate::scheduler::SchedulerRequest;
use crate::token_buffer::TokenBuffer;

mod seal;
mod standing;
#[cfg(test)]
mod tests;

use seal::{SealJob, SpotSeal};
pub(crate) use standing::Seals;
use standing::Standings;

/// What a view spot's stream is named under.
const VIEW_SPOT_NAME_PREFIX: &str = "view/";

/// Whether a section sealing under `debug_name` is a view spot.
pub(crate) fn is_view_spot_name(debug_name: &str) -> bool {
    debug_name.starts_with(VIEW_SPOT_NAME_PREFIX)
}

/// One spot as it is to be read.
pub(crate) struct SpotSpec {
    /// Its slot and its place there, for the log: `ground/0`.
    pub name: String,
    pub tokens: TokenBuffer,
    /// What it attends as it is sealed, the prompt before its slot, which also
    /// addresses it.
    pub behind: Vec<PrefixItem>,
    /// What its recurrence runs through: the prompt, its ranges as holes.
    pub recurrence: Vec<PrefixItem>,
    /// Its slot's compression level.
    pub level: u8,
    /// The band the turn waiting for it decodes at.
    pub band: DecodePriority,
    /// The tokens of the line it opens with, when it has one: its knot, which is read
    /// live with those of its slot's other spots (`docs/perception_view.md` §3).
    pub knot: Option<usize>,
}

/// Every view spot held on one substrate. Cheap to clone.
#[derive(Clone)]
pub struct ViewSpots {
    store: Arc<Store>,
    /// What stands in the kept slots. Beside the store, which every spot holds: in it,
    /// the spots that stand would hold themselves.
    standing: Arc<Standings>,
}

struct Store {
    scheduler_tx: Sender<SchedulerRequest>,
    substrate: Conversation,
    /// The transient partition, shared with the engine's throwaway frames.
    frames: Arc<Mutex<PlainPromptFrames>>,
    /// The seal of every held spot. Locked before `frames`, and across every
    /// take and release, so a spot is never claimed without a seal to wait on
    /// and a retirement is queued before its id can be claimed again.
    seals: Mutex<HashMap<SectionId, Arc<SpotSeal>>>,
}

impl ViewSpots {
    pub(crate) fn new(
        scheduler_tx: Sender<SchedulerRequest>,
        substrate: Conversation,
        frames: Arc<Mutex<PlainPromptFrames>>,
    ) -> Self {
        Self {
            store: Arc::new(Store {
                scheduler_tx,
                substrate,
                frames,
                seals: Mutex::new(HashMap::new()),
            }),
            standing: Arc::default(),
        }
    }

    /// Hold the spot `spec` describes, starting its prefill when nobody holds
    /// it. Returns at once; [`HeldSpot::wait`] waits for the seal.
    pub(crate) fn hold(&self, spec: SpotSpec) -> crate::Result<HeldSpot> {
        if spec.tokens.is_empty() {
            return Err(ConversationError::Other(format!(
                "view spot {:?} has no tokens",
                spec.name
            )));
        }
        let address = ContentAddress {
            prefix_hash: view_spot_prefix(chain_of(&self.store.substrate, &spec.behind).0),
            section_hash: hash_tokens(&spec.tokens),
        };
        let mut seals = self.store.seals.lock().unwrap();
        let taken = {
            let mut frames = self.store.frames.lock().unwrap();
            let view = self.store.substrate.read();
            frames.acquire_at(address, |id| view.transient_slot_tokens(id))
        };
        let (section, first) = taken.ok_or_else(|| {
            ConversationError::Other(format!(
                "no transient section is free for view spot {:?} within {} probes of its slot",
                spec.name,
                PlainPromptFrames::MAX_PROBES
            ))
        })?;
        if !first {
            let seal = seals
                .get(&section)
                .map(Arc::clone)
                .expect("a held spot has a seal");
            return Ok(self.held(section, seal));
        }
        // Before its seal is asked for: the seal reads the mark to keep the
        // section off the disk and out of the gallery.
        self.store.substrate.mark_section_transient(section);
        let seal = SpotSeal::new();
        seals.insert(section, Arc::clone(&seal));
        // A hold of the prefill's own, so the spot is never retired under it
        // however soon its reader goes.
        self.store.frames.lock().unwrap().hold_again(section);
        drop(seals);
        let mine = self.held(section, Arc::clone(&seal));
        let prefills = Arc::new(self.held(section, seal));
        self.start(prefills, spec, address, false)
            .inspect_err(|e| mine.seal.settle(Err(e.to_string())))?;
        Ok(mine)
    }

    /// Keep the spot `spec` describes: prefilled and written to the log, or with
    /// `sealed`, the address it was written there under, read back from it. Returns at
    /// once, with the address. It is shared by sharing the [`Arc`].
    pub(crate) fn keep(
        &self,
        spec: SpotSpec,
        sealed: Option<ContentAddress>,
    ) -> crate::Result<(Arc<HeldSpot>, ContentAddress)> {
        let substrate = &self.store.substrate;
        let address = sealed.unwrap_or_else(|| {
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            ContentAddress {
                prefix_hash: kept_spot_prefix(
                    chain_of(substrate, &spec.behind).0,
                    now.map_or(0, |t| t.as_nanos() as u64),
                ),
                section_hash: hash_tokens(&spec.tokens),
            }
        });
        let section = substrate
            .allocate_owned_section()
            .ok_or_else(|| ConversationError::Other("owned section ids are exhausted".into()))?;
        let mut spot = self.held(section, SpotSeal::new());
        spot.kept = true;
        let spot = Arc::new(spot);
        self.start(Arc::clone(&spot), spec, address, sealed.is_some())?;
        Ok((spot, address))
    }

    /// Seal `spot` on a thread of its own, which holds it until it is sealed.
    fn start(
        &self,
        spot: Arc<HeldSpot>,
        spec: SpotSpec,
        address: ContentAddress,
        restore: bool,
    ) -> crate::Result<()> {
        let job = SealJob {
            scheduler_tx: self.store.scheduler_tx.clone(),
            substrate: self.store.substrate.clone(),
            spot,
            debug_name: format!("{VIEW_SPOT_NAME_PREFIX}{}", spec.name),
            address,
            spec,
            restore,
        };
        thread::Builder::new()
            .name("view-spot-seal".into())
            .spawn(move || job.run())
            .map(|_| ())
            .map_err(|e| {
                ConversationError::Other(format!("could not start a view spot's prefill: {e}"))
            })
    }

    /// How many spots are held.
    pub fn held_count(&self) -> usize {
        self.store.seals.lock().unwrap().len()
    }

    fn held(&self, section: SectionId, seal: Arc<SpotSeal>) -> HeldSpot {
        HeldSpot {
            store: Arc::clone(&self.store),
            section,
            seal,
            kept: false,
            superseded: AtomicBool::new(false),
        }
    }
}

/// One hold on a view spot, let go when dropped. The last one retires the
/// section, on the wave thread between waves, after anything its reader sent
/// before letting go.
///
/// A kept spot has this one hold, which its readers share. It leaves the log with it
/// when it is superseded; otherwise the process is ending, and it stands.
pub(crate) struct HeldSpot {
    store: Arc<Store>,
    section: SectionId,
    seal: Arc<SpotSeal>,
    kept: bool,
    superseded: AtomicBool,
}

impl HeldSpot {
    pub(crate) fn section(&self) -> SectionId {
        self.section
    }

    /// Wait for the spot to be sealed.
    pub(crate) fn wait(&self) -> crate::Result<()> {
        self.seal.wait().map_err(ConversationError::Other)
    }

    /// Whether its seal has failed.
    fn has_failed(&self) -> bool {
        matches!(self.seal.outcome(), Some(Err(_)))
    }

    /// Whether its seal still runs.
    fn is_sealing(&self) -> bool {
        self.seal.outcome().is_none()
    }

    /// It stands no longer, and goes with the last who reads it.
    fn supersede(&self) {
        self.superseded.store(true, Ordering::Release);
    }

    /// Let go of a kept spot that stands no longer.
    fn release_kept(&self) {
        if !self.superseded.load(Ordering::Acquire) {
            return;
        }
        if let Err(e) = self.store.substrate.release_kept_spot(self.section) {
            tracing::warn!(section = ?self.section, "a replaced view spot is still in the log: {e}");
        }
        let _ = self
            .store
            .scheduler_tx
            .send(SchedulerRequest::RetireSections {
                conversation: self.store.substrate.clone(),
                sections: vec![self.section],
            });
    }
}

impl Drop for HeldSpot {
    fn drop(&mut self) {
        if self.kept {
            return self.release_kept();
        }
        let mut seals = self.store.seals.lock().unwrap();
        if self.store.frames.lock().unwrap().release(self.section) {
            seals.remove(&self.section);
            let _ = self
                .store
                .scheduler_tx
                .send(SchedulerRequest::RetireSections {
                    conversation: self.store.substrate.clone(),
                    sections: vec![self.section],
                });
        }
    }
}
