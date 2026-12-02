//! Prepares ingested content for retrieval: append-only layers and preloading
//! the galleries.
//!
//! Ingest layers are marked append-only, so their projections read their own
//! scope rather than material from other files. The summariser these calls once
//! drove is disconnected, so `pending_summary_len` is always zero and
//! `trigger_summariser` does nothing. The preload and the raw group scans run on
//! the scheduler thread, which owns the GPU gallery arena.

use super::*;

impl ConversationEngine {
    /// Backpressure metric — turns awaiting summariser absorption for
    /// `timeline`. **Always zero**: the summariser is disconnected, so nothing
    /// enqueues (see [`Self::new`]). It was zero in steady state before, too, so
    /// this reads the same either way.
    pub fn pending_summary_len(&self, timeline: TimelineId) -> usize {
        self.conversation.pending_summary_len(timeline)
    }

    /// Wake the summariser thread now instead of waiting for its next tick.
    ///
    /// **A no-op while the summariser is disconnected** — the disabled handle has
    /// no receiver, so the send fails silently. Callers (the ingest pipeline
    /// kicks it after a scope lands) need no knowledge of that.
    pub fn trigger_summariser(&self) {
        self.core.summariser_thread.trigger();
    }

    /// Enable or disable AVL summarisation for `timeline`.
    ///
    /// **Every timeline now defaults to `false`** — the summariser is
    /// disconnected (see [`Self::new`]), so setting `true` here would queue turns
    /// onto `pending_summary_queue` that nothing drains. Nothing in the engine or
    /// `zend` calls it with `true`; the remaining production callers pass `false`
    /// on ingest timelines, which is redundant against the default but states the
    /// intent at the site.
    ///
    /// It exists as the single re-enabling point: deciding *which* timelines opt
    /// in is this call plus spawning the thread in [`Self::new`]. See
    /// [`crate::summary_tree`].
    pub fn set_timeline_summarize(&self, timeline: TimelineId, summarize: bool) {
        self.conversation
            .set_timeline_summarize(timeline, summarize);
    }

    /// Mark `layer` as an append-only ingest layer (code_reading/repo_map): a
    /// projection targeting it is scored/selected self-local (belief groups masked
    /// to the target timeline), so an ingest scope-summary is grounded in its own
    /// scope rather than cross-file retrieval. Called once per ingest layer at
    /// setup. See [`crate::substrate::Substrate::mark_layer_append_only`].
    pub fn mark_layer_append_only(&self, layer: LayerId) {
        self.conversation.mark_layer_append_only(layer);
    }

    /// Let an append-only `layer`'s projections draw `groups` — groups of the
    /// layers it compounds on — across conversations, its own layer staying
    /// self-local. See [`crate::substrate::Substrate::set_ingest_sees`].
    pub fn set_ingest_sees(&self, layer: LayerId, groups: std::collections::HashSet<GroupId>) {
        self.conversation.set_ingest_sees(layer, groups);
    }

    /// A handle that scores probes raw against a belief group on the
    /// scheduler's GPU gallery arena without holding the engine — see
    /// [`GroupScanner::scan`].
    pub fn group_scanner(&self) -> GroupScanner {
        GroupScanner {
            conversation: self.conversation.clone(),
            scheduler_tx: self.core.scheduler_tx.clone(),
        }
    }

    /// Preload what a projection's belief scan reads — every scanned group's
    /// signatures and every collection's gallery, decoded and resident on the
    /// GPU gallery arena — so the first projection after a start does none of
    /// it. Runs on the scheduler thread, which owns the arena, and blocks until
    /// it is done. See [`Conversation::preload_galleries`].
    pub fn preload_galleries(&self, schema: &Schema) -> GalleryPreload {
        let (tx, rx) = flume::bounded(1);
        if self
            .core
            .scheduler_tx
            .send(SchedulerRequest::PreloadGalleries {
                conversation: self.conversation.clone(),
                schema: Box::new(schema.clone()),
                response_tx: tx,
            })
            .is_err()
        {
            return GalleryPreload::default();
        }
        rx.recv().unwrap_or_default()
    }
}
