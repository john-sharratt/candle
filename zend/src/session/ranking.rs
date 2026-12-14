//! The ranking phase (`docs/calibration_ranking.md` §3): every calibrated
//! section of the knowledge base whose questions hold no standing order is
//! ranked, kind by kind.
//!
//! **One thread, woken by what owes a rank** (`calibrate::rank_wake`): a
//! section's calibration sealed, and either end of an ingest pass — so a
//! section is ranked behind its seal, and those calibrated before the ranking
//! existed are ranked by the same path. Its launches run on the scheduler's
//! wave thread at the background pace ([`RankPace::BACKGROUND`]): each fits
//! the launch budget, and the ranking rests between them to keep its share of
//! the wave thread, so live turns keep their forwards. Calibration never waits
//! on it, and a section not yet ranked is scanned whole (§2).

use std::sync::atomic::AtomicBool;

use candle_conversation::projection::{GroupSchema, RankPace};

use super::*;
use crate::calibrate::experience::run_wake;
use crate::calibrate::rank_wake;

/// Sections ranked a call: each call assembles the kind's scans once, so a
/// batch spreads that over many sections.
const RANK_BATCH: usize = 512;

/// How long the thread sleeps with nothing owed before it looks again — a
/// recalibration elsewhere in the cluster owes a rank no seal here announced.
const RECHECK: Duration = Duration::from_secs(600);

/// Whether the ranking's thread has been started.
static STARTED: AtomicBool = AtomicBool::new(false);

impl InferenceState {
    /// A ranking is owed: wake the ranking's thread, starting it the first
    /// time ([`Self::rank_calibrations`]).
    pub(crate) fn rank_calibrations_behind(self: &Arc<Self>) {
        rank_wake::owed();
        if self.branch_layers.is_empty() || STARTED.swap(true, Ordering::SeqCst) {
            return;
        }
        let state = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("zend-ranking".into())
            .spawn(move || loop {
                // A seal while it ranks owes another look: the batch under
                // way chose its sections before that seal landed.
                state.rank_calibrations();
                if crate::ingest_cancel::cancelled() {
                    return;
                }
                rank_wake::wait(RECHECK);
            });
        if let Err(e) = spawned {
            STARTED.store(false, Ordering::SeqCst);
            tracing::warn!(
                target: "zend::calibrate",
                "the calibrations will not be ranked (no thread): {e}"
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
        let stop = crate::ingest_cancel::cancelled;
        for kind in &kinds {
            loop {
                if stop() {
                    return;
                }
                let batch = Instant::now();
                match scanner.rank_questions(&kinds, kind, RANK_BATCH, &RankPace::BACKGROUND, &stop)
                {
                    Ok(pass) => {
                        if pass.ranked > 0 || pass.failed {
                            tracing::info!(
                                target: "zend::calibrate",
                                kind = %kind.name,
                                ranked = pass.ranked,
                                questions = pass.questions,
                                remaining = pass.remaining,
                                field = pass.field,
                                launches = pass.launches,
                                assemble_ms = pass.assemble_ms,
                                wave_ms = pass.wave_ms,
                                kernel_ms = pass.kernel_ms,
                                scan_ms = pass.scan_ms,
                                failed = pass.failed,
                                batch_secs = batch.elapsed().as_secs(),
                                "calibration ranking batch",
                            );
                        }
                        // A ranked section's runs are owed behind its rank
                        // (`docs/calibration_experience.md` §2).
                        if pass.ranked > 0 {
                            run_wake::owed();
                        }
                        if pass.ranked == 0 || pass.remaining == 0 || pass.failed {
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
    }
}
