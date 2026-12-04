//! The ranking phase (`docs/calibration_ranking.md` §3): every calibrated
//! section of the knowledge base whose questions hold no standing order is
//! ranked, kind by kind, in batches between which a shutdown stops it.
//!
//! **On a thread of its own, started on both sides of each pass's
//! calibration** — before, so every section already calibrated is ranked
//! without waiting for the sections still owed their calibration; after, so
//! what that calibration sealed is ranked too — and never twice at once: a
//! start while it runs is left to the running one, which keeps ranking until
//! nothing is owed. Calibration does not wait on it, and a section not yet
//! ranked is scanned whole, so the phase being behind costs nothing (§2).

use std::sync::atomic::AtomicBool;

use candle_conversation::projection::GroupSchema;

use super::*;

/// Sections ranked a call: each call assembles the kind's scans once, so a
/// batch spreads that over many launches, and a shutdown waits at most one
/// batch.
const RANK_BATCH: usize = 512;

/// Whether the ranking thread is running.
static RANKING: AtomicBool = AtomicBool::new(false);

impl InferenceState {
    /// Rank on a thread of its own ([`Self::rank_calibrations`]), unless one
    /// is ranking already.
    pub(crate) fn rank_calibrations_behind(self: &Arc<Self>) {
        if self.branch_layers.is_empty() || RANKING.swap(true, Ordering::SeqCst) {
            return;
        }
        let state = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("zend-ranking".into())
            .spawn(move || {
                state.rank_calibrations();
                RANKING.store(false, Ordering::SeqCst);
            });
        if let Err(e) = spawned {
            RANKING.store(false, Ordering::SeqCst);
            tracing::warn!(
                target: "zend::calibrate",
                "the calibrations were not ranked (no thread): {e}"
            );
        }
    }

    /// Rank every calibrated, unranked section of every knowledge-base kind,
    /// saying after each batch what it did and what is left.
    pub(super) fn rank_calibrations(&self) {
        let schema = self.refresh_builder.schema();
        let kinds: Vec<&GroupSchema> = schema
            .layers
            .iter()
            .flat_map(|l| l.groups.iter())
            .filter(|g| g.is_working_set())
            .collect();
        let scanner = self.engine.group_scanner();
        let (mut sections, mut questions) = (0usize, 0usize);
        let started = Instant::now();
        for kind in &kinds {
            loop {
                if crate::ingest_cancel::cancelled() {
                    return;
                }
                let batch = Instant::now();
                match scanner.rank_questions(&kinds, kind, RANK_BATCH) {
                    Ok(pass) => {
                        sections += pass.ranked;
                        questions += pass.questions;
                        tracing::info!(
                            target: "zend::calibrate",
                            kind = %kind.name,
                            ranked = pass.ranked,
                            questions = pass.questions,
                            remaining = pass.remaining,
                            launches = pass.launches,
                            assemble_ms = pass.assemble_ms,
                            scan_ms = pass.scan_ms,
                            batch_secs = batch.elapsed().as_secs(),
                            "calibration ranking batch",
                        );
                        if pass.ranked == 0 || pass.remaining == 0 {
                            break;
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            target: "zend::calibrate",
                            kind = %kind.name,
                            "ranking the calibrations stopped: {e:?}"
                        );
                        return;
                    }
                }
            }
        }
        tracing::info!(
            target: "zend::calibrate",
            kinds = kinds.len(),
            sections,
            questions,
            secs = started.elapsed().as_secs(),
            "calibrations ranked",
        );
    }
}
