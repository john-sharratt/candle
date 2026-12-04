//! The ranking phase (`docs/calibration_ranking.md` §3): every calibrated
//! section of the knowledge base whose questions hold no standing order is
//! ranked, kind by kind, in batches between which a shutdown or a newer pass
//! stops it.
//!
//! **Run on both sides of calibration** (`calibrate_layers`): before, so
//! every section already calibrated is ranked without waiting for the
//! sections still owed their calibration; after, so what that calibration just
//! sealed is ranked too. A section not yet ranked is scanned whole, so the
//! phase being behind costs nothing (§2).

use candle_conversation::projection::GroupSchema;

use super::*;

/// Sections ranked a call: each call assembles the kind's scans once, so a
/// batch spreads that over many launches, and a shutdown or a newer pass
/// waits at most one batch.
const RANK_BATCH: usize = 32;

impl InferenceState {
    /// Rank every calibrated, unranked section of every knowledge-base kind;
    /// `when` names the side of calibration it runs on, for the log.
    pub(super) fn rank_calibrations(&self, when: &str) {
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
                if crate::ingest_cancel::cancelled() || crate::ingest_worker::preempted() {
                    return;
                }
                match scanner.rank_questions(&kinds, kind, RANK_BATCH) {
                    Ok(pass) => {
                        sections += pass.ranked;
                        questions += pass.questions;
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
        if sections > 0 {
            tracing::info!(
                target: "zend::calibrate",
                when,
                sections,
                questions,
                secs = started.elapsed().as_secs(),
                "calibrations ranked",
            );
        }
    }
}
