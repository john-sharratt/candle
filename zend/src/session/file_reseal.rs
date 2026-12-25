//! Backs `/v1/substrate/zend/calibrations`, `/v1/substrate/zend/calibrations/retire`
//! and `/v1/substrate/zend/files/reseal`: every calibration read back for
//! review (`calibrate::review`), the sections a review names calibrated again,
//! and the files it names sealed and calibrated again — those alone.
//!
//! A file's members are restored by address, and the address leaves out the
//! lead they were sealed behind (`MembersPrefix::addressed`), so a member
//! sealed behind another lead — or none — is restored as it was for as long as
//! its text stands. Resealing a file ends its members' persisted generations
//! and its record, as the crowded-listing reseal does
//! (`files::crowded_reseal`), so the ingest's next pass prefills it behind its
//! lead as this process holds it now; its calibrations are tombstoned and its
//! failure counts cleared, so that pass calibrates it again from its first
//! try. Every other file and calibration is left as it is.

use std::collections::HashSet;

use serde::Serialize;

use super::*;
use crate::calibrate::failures;
use crate::calibrate::review::{review, Review};
use crate::calibrate::run::MARKER_KEY;
use crate::calibrate::spec::CalibrateSpec;
use crate::files::crowded_reseal::retire_path;
use crate::layers::keys::SUBJECT_KEY;

/// Why a named file's members are retired, as the log records it.
const WHY: &str = "named for a reseal by a calibration review";

/// What resealing one file did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileResealed {
    pub path: String,
    /// Its records retired — one per branch version the knowledge base holds.
    pub records: usize,
    /// Its members' persisted generations ended.
    pub streams: usize,
    /// Its calibrations tombstoned.
    pub calibrations: usize,
    /// Its sections' failure counts cleared.
    pub failures: usize,
}

/// What recalibrating named sections did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Recalibrated {
    /// Calibrations tombstoned.
    pub retired: usize,
    /// Units whose failure counts were cleared.
    pub failures_cleared: usize,
    /// Timelines named that are no calibration here.
    pub not_calibrations: Vec<u64>,
}

/// Of `calibrations` — `(timeline, subject)` — the timelines whose subject is
/// one of `paths`.
pub fn calibrations_of<T: Copy>(calibrations: &[(T, String)], paths: &HashSet<&str>) -> Vec<T> {
    calibrations
        .iter()
        .filter(|(_, subject)| paths.contains(subject.as_str()))
        .map(|(t, _)| *t)
        .collect()
}

impl ZendSession {
    /// Every calibration and recorded failure in the substrate. `None` while
    /// the model is not loaded.
    pub fn calibration_review(&self) -> Option<Review> {
        let state = self.inference.load_full()?;
        Some(review(&state.engine))
    }

    /// Calibrate again the sections `timelines` calibrate and the units
    /// `units` name, and no others: each named calibration tombstoned and its
    /// unit's failure count cleared, each named unit's count cleared, then a
    /// pass asked for, which finds those sections owed and calibrates them as
    /// it calibrates now. Their members stand as sealed. `None` while the
    /// model is not loaded.
    pub fn recalibrate(
        &self,
        timelines: &[u64],
        units: &[String],
    ) -> Option<anyhow::Result<Recalibrated>> {
        let state = self.inference.load_full()?;
        let engine = &state.engine;
        let conversation = &state.substrate;
        let mut done = Recalibrated {
            retired: 0,
            failures_cleared: 0,
            not_calibrations: Vec::new(),
        };
        let mut clear: Vec<String> = units.to_vec();
        for &raw in timelines {
            let marker = TimelineId::from_raw(raw)
                .and_then(|tl| Some((tl, engine.conversation_metadata_value(tl, MARKER_KEY)?)));
            let Some((tl, marker)) = marker else {
                done.not_calibrations.push(raw);
                continue;
            };
            if engine.tombstone_timeline(tl).is_ok() {
                done.retired += 1;
            }
            if let Some(unit) = CalibrateSpec::unit_of(&marker) {
                clear.push(unit.to_string());
            }
        }
        clear.sort();
        clear.dedup();
        for unit in &clear {
            if failures::recorded(conversation, unit).is_some() {
                if let Err(e) = failures::clear(conversation, unit) {
                    return Some(Err(e));
                }
                done.failures_cleared += 1;
            }
        }
        tracing::info!(
            retired = done.retired,
            failures_cleared = done.failures_cleared,
            not_calibrations = done.not_calibrations.len(),
            "named calibrations retired; the next pass calibrates their sections again",
        );
        if let Some(wake) = state.ingest_wake.get() {
            crate::ingest_worker::request(wake);
        }
        Some(Ok(done))
    }

    /// Seal and calibrate `paths` again, and nothing else: each file's
    /// records and members' generations retired, its calibrations tombstoned
    /// and its failure counts cleared, then a pass asked for. A path the
    /// knowledge base holds no file record of is answered with zeros. `None`
    /// while the model is not loaded.
    pub fn reseal_files(&self, paths: &[String]) -> Option<anyhow::Result<Vec<FileResealed>>> {
        let state = self.inference.load_full()?;
        let engine = &state.engine;
        let conversation = &state.substrate;
        let subjects: Vec<(TimelineId, String)> = engine
            .conversations_with_metadata_key(MARKER_KEY)
            .into_iter()
            .map(|(tl, _)| {
                (
                    tl,
                    engine
                        .conversation_metadata_value(tl, SUBJECT_KEY)
                        .unwrap_or_default(),
                )
            })
            .collect();
        let mut out = Vec::with_capacity(paths.len());
        // A path named twice is retired once: by the second a pass can have
        // sealed it again.
        let mut named: HashSet<&str> = HashSet::with_capacity(paths.len());
        for path in paths.iter().filter(|p| named.insert(p.as_str())) {
            let mut done = FileResealed {
                path: path.clone(),
                records: 0,
                streams: 0,
                calibrations: 0,
                failures: 0,
            };
            let retired = match retire_path(conversation, path, WHY) {
                Ok(retired) => retired,
                Err(e) => return Some(Err(e)),
            };
            done.records = retired.records.len();
            done.streams = retired.streams;
            for record in &retired.records {
                for c in &record.chunks {
                    let unit = format!("{}#{}-{}", record.content_key, c.lines.first, c.lines.last);
                    if failures::recorded(conversation, &unit).is_some() {
                        if let Err(e) = failures::clear(conversation, &unit) {
                            return Some(Err(e));
                        }
                        done.failures += 1;
                    }
                }
            }
            let one: HashSet<&str> = HashSet::from([path.as_str()]);
            for tl in calibrations_of(&subjects, &one) {
                if engine.tombstone_timeline(tl).is_ok() {
                    done.calibrations += 1;
                }
            }
            out.push(done);
        }
        tracing::info!(
            files = out.len(),
            records = out.iter().map(|f| f.records).sum::<usize>(),
            streams = out.iter().map(|f| f.streams).sum::<usize>(),
            calibrations = out.iter().map(|f| f.calibrations).sum::<usize>(),
            unknown = out.iter().filter(|f| f.records == 0).count(),
            "files named for a reseal are retired; the next pass seals and calibrates them again",
        );
        if let Some(wake) = state.ingest_wake.get() {
            crate::ingest_worker::request(wake);
        }
        Some(Ok(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only the named files' calibrations are taken**, whatever else shares
    /// a folder or a prefix with them.
    #[test]
    fn only_the_named_files_calibrations_are_taken() {
        let calibrations = vec![
            (1u64, "candle/a.rs".to_string()),
            (2, "candle/a.rs.bak".to_string()),
            (3, "candle/b.rs".to_string()),
            (4, "candle/a.rs".to_string()),
            (5, String::new()),
        ];
        let paths: HashSet<&str> = HashSet::from(["candle/a.rs", "candle/c.rs"]);
        assert_eq!(calibrations_of(&calibrations, &paths), vec![1, 4]);
        assert!(calibrations_of(&calibrations, &HashSet::new()).is_empty());
    }
}
