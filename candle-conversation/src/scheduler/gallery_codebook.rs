//! The gallery's dedup codebook kept in step with the substrates'
//! (`docs/gallery_dedup.md` §1.1): an arena holding none installs the one a
//! substrate holds, and one the arena trained because none was held is written
//! to every substrate that holds none.
//!
//! It looks as each substrate is reconstructed from its log, before anything
//! reads it — so a restarted member names by the codebook it named by before —
//! and then between forwards, beside the gallery sweep, at most every
//! [`SYNC_EVERY`].

use std::time::{Duration, Instant};

use super::Scheduler;
use crate::provenance::stored_codebook::{codebook_object, codebook_of, holds_codebook};

/// The least time between two looks: a look reads one keyed object of each
/// substrate, and a codebook is written once in a substrate's life.
pub const SYNC_EVERY: Duration = Duration::from_secs(10);

impl Scheduler {
    /// Install the substrate's codebook into an arena holding none, or give
    /// the arena's to a substrate holding none, if [`SYNC_EVERY`] has passed.
    pub(super) fn sync_gallery_codebook(&mut self) {
        let (Some(arena), Some(params)) = (self.gallery_arena.clone(), self.sig_params.as_ref())
        else {
            return;
        };
        if self
            .codebook_synced
            .is_some_and(|at| at.elapsed() < SYNC_EVERY)
        {
            return;
        }
        self.codebook_synced = Some(Instant::now());
        let stamp = params.stamp();
        let substrates = self.distinct_substrates();
        let Some(book) = arena.codebook() else {
            if let Some(book) = substrates
                .iter()
                .find_map(|conv| codebook_of(&conv.shared(), stamp))
            {
                arena.install_codebook(book);
            }
            return;
        };
        for conv in substrates
            .iter()
            .filter(|conv| !conv.is_read_only_substrate())
        {
            let shared = conv.shared();
            if holds_codebook(&shared, stamp) {
                continue;
            }
            match shared.put_custom_object(codebook_object(stamp, &book)) {
                Ok(()) => tracing::info!(
                    target: "candle_conversation::provenance::gallery_arena",
                    book = format!("{:016x}", book.id()),
                    "gave the substrate the gallery dedup codebook this member trained"
                ),
                Err(e) => tracing::warn!(
                    target: "candle_conversation::provenance::gallery_arena",
                    "the gallery dedup codebook was not written ({e}); the next look tries again"
                ),
            }
        }
    }
}
