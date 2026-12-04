//! `POST /v1/substrate/zend/section-scores` — score a batch of probes against
//! every section of one of the knowledge base's kinds on the daemon's GPU
//! gallery arena, as a live question's scan scores them, and hand back each
//! section's raw score and the band value today's normalization reads it as.
//!
//! The data a normalization is fitted to
//! (`candle-conversation/examples/provenance_gates`, `sample`): the scan runs
//! where the gallery is resident, and the harness labels and fits on the
//! host. With no probes it lists the kind's sections — each by its scan id,
//! which its calibrations name — so the harness can pick a sample; with
//! `files`, only those files' sections are reported, while every section of
//! the kind still competes in the scan. A section's gallery holds its own
//! calibration questions, so a calibration question sent as a probe names its
//! turn stream in `exclude` and is scored without itself — as a new question
//! would be, its section's other calibrations still there. With
//! `questions_per_section`, the scan runs under that ranking cut rather than
//! the member's own, so a sweep measures each cut on the same data and the live
//! scan never sees it.

use std::collections::HashSet;
use std::sync::Arc;

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};

use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::{SampledSection, SectionScore};
use candle_conversation::tuning::ranking::QUESTIONS_PER_SECTION;
use candle_conversation::ScanRefused;

use super::probe_wire::decode_probes;
use crate::session::ZendSession;

/// The largest request the route reads: a batch of question probes in base64.
pub const BODY_LIMIT: usize = 64 << 20;

/// What to score, and which sections to report.
#[derive(Deserialize)]
pub struct SectionScoresReq {
    /// The knowledge base's kind, by its group's schema name (`scopes`).
    pub group: String,
    /// Each probe's signatures, base64 of its history (`encode_history`);
    /// none lists the kind's sections alone.
    #[serde(default)]
    pub probes: Vec<String>,
    /// Beside each probe, the turn stream (decimal) of the calibration it is,
    /// left out of its section's gallery for that probe; an empty string, or
    /// no entry, leaves nothing out.
    #[serde(default)]
    pub exclude: Vec<String>,
    /// The files whose sections are reported, by path; none reports every
    /// section of the kind.
    #[serde(default)]
    pub files: Vec<String>,
    /// The calibration ranking's cut to scan under: the questions a ranked
    /// section brings, 0 for every one (`docs/calibration_ranking.md` §5) —
    /// absent, this member's own `ranking.questions_per_section`, as the live
    /// scan reads it. A battery sweeps it here without moving the live dial.
    #[serde(default)]
    pub questions_per_section: Option<usize>,
}

/// One reported section.
#[derive(Serialize, Debug, PartialEq)]
pub struct SectionView {
    /// Its scan id, a decimal string: what its calibrations name.
    pub section: String,
    pub path: String,
}

/// One probe's scores, a pair per reported section in their order.
#[derive(Serialize, Debug, PartialEq)]
pub struct ProbeScores {
    pub raw: Vec<f32>,
    pub band: Vec<f32>,
}

#[derive(Serialize, Debug, PartialEq)]
pub struct SectionScoresView {
    pub sections: Vec<SectionView>,
    pub probes: Vec<ProbeScores>,
    /// How many probes' `exclude` named a calibration window that was there
    /// to leave out.
    pub excluded: usize,
}

/// `sections` and `scores` cut to the sections of `files` — every one when
/// `files` is empty.
pub fn reported(
    sections: &[SampledSection],
    scores: &[Vec<SectionScore>],
    files: &[String],
    excluded: usize,
) -> SectionScoresView {
    let wanted: HashSet<&str> = files.iter().map(String::as_str).collect();
    let keep: Vec<bool> = sections
        .iter()
        .map(|s| wanted.is_empty() || wanted.contains(s.path.as_str()))
        .collect();
    SectionScoresView {
        sections: sections
            .iter()
            .zip(&keep)
            .filter(|(_, &k)| k)
            .map(|(s, _)| SectionView {
                section: s.section.scan_id().raw().to_string(),
                path: s.path.clone(),
            })
            .collect(),
        probes: scores
            .iter()
            .map(|per| {
                let kept: Vec<&SectionScore> = per
                    .iter()
                    .zip(&keep)
                    .filter(|(_, &k)| k)
                    .map(|(s, _)| s)
                    .collect();
                ProbeScores {
                    raw: kept.iter().map(|s| s.raw).collect(),
                    band: kept.iter().map(|s| s.band).collect(),
                }
            })
            .collect(),
        excluded,
    }
}

/// Each probe's calibration to leave out, from decimal stream ids; an empty
/// entry is none.
fn decode_exclude(exclude: &[String]) -> Result<Vec<Option<StreamId>>, String> {
    exclude
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.is_empty() {
                return Ok(None);
            }
            s.parse::<u64>()
                .map(|v| Some(StreamId(v)))
                .map_err(|e| format!("exclude {i} is not a stream id: {e}"))
        })
        .collect()
}

pub async fn section_scores(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<SectionScoresReq>,
) -> Result<Json<SectionScoresView>, (StatusCode, String)> {
    let bad = |e: String| (StatusCode::BAD_REQUEST, e);
    let probes = decode_probes(&req.probes).map_err(bad)?;
    let exclude = decode_exclude(&req.exclude).map_err(bad)?;
    let id = session
        .projection_builder()
        .id_for_group(&req.group)
        .ok_or_else(|| bad(format!("no group named `{}`", req.group)))?;
    let schema = session.projection_builder().schema().clone();
    let scanner = session.group_scanner().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "the model is not loaded".to_string(),
    ))?;
    let group = req.group.clone();
    let per_section = req
        .questions_per_section
        .unwrap_or_else(|| QUESTIONS_PER_SECTION.count());
    let out = tokio::task::spawn_blocking(move || {
        let kinds: Vec<_> = schema
            .layers
            .iter()
            .flat_map(|l| l.groups.iter())
            .filter(|g| g.is_working_set())
            .collect();
        let Some(kind) = kinds.iter().copied().find(|g| g.id == id) else {
            return Err(format!(
                "`{group}` is not one of the knowledge base's kinds"
            ));
        };
        scanner
            .section_scores(&kinds, kind, &probes, &exclude, per_section)
            .map_err(|e| match e {
                ScanRefused::NoArena => "this daemon has no GPU gallery arena".to_string(),
                ScanRefused::Gone => "the scheduler has shut down".to_string(),
            })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let (sections, scores, excluded) = out;
    Ok(Json(reported(&sections, &scores, &req.files, excluded)))
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::{FileKey, SectionKey};

    use super::*;

    fn section(key: u64, path: &str) -> SampledSection {
        SampledSection {
            section: SectionKey(key),
            file: FileKey(key),
            path: path.into(),
        }
    }

    /// **Only the named files' sections are reported, each probe's scores
    /// cut alike**; naming none reports them all.
    #[test]
    fn only_the_named_files_sections_are_reported() {
        let sections = [section(5, "a.rs"), section(6, "b.rs"), section(7, "a.rs")];
        let s = |raw, band| SectionScore { raw, band };
        let scores = vec![vec![s(1.0, 10.0), s(2.0, 20.0), s(3.0, 30.0)]];
        let view = reported(&sections, &scores, &["a.rs".into()], 1);
        assert_eq!(view.excluded, 1);
        assert_eq!(
            view.sections,
            vec![
                SectionView {
                    section: "5".into(),
                    path: "a.rs".into()
                },
                SectionView {
                    section: "7".into(),
                    path: "a.rs".into()
                },
            ]
        );
        assert_eq!(
            view.probes,
            vec![ProbeScores {
                raw: vec![1.0, 3.0],
                band: vec![10.0, 30.0]
            }]
        );
        assert_eq!(reported(&sections, &scores, &[], 0).sections.len(), 3);
        assert!(reported(&sections, &[], &[], 0).probes.is_empty());
    }

    /// **Each probe names its calibration by stream id, or none**; anything
    /// else is refused, by its place.
    #[test]
    fn each_probe_names_its_calibration_or_none() {
        assert_eq!(
            decode_exclude(&["17".into(), String::new()]),
            Ok(vec![Some(StreamId(17)), None])
        );
        assert_eq!(
            decode_exclude(&["x".into()]).unwrap_err(),
            "exclude 0 is not a stream id: invalid digit found in string"
        );
    }
}
