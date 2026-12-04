//! `/v1/tuning` — the values that pace this member's work, read and set while
//! it runs: the scheduler's width ceilings, its rate model's dials, its
//! admission gate's and budget's throttles, the forward's prefill/decode split,
//! and the calibration sweep's widths.
//!
//! Each is a [`Tunable`]: read lock-free on every use, with one value for a
//! card that holds its experts and one for a card that streams them, the card
//! reading the one its [`mode`] names. Set here for this process only — a
//! restart is back at the defaults. A value outside a tunable's range is
//! refused rather than clamped, so a sweep that asks for one learns that it was
//! not run.

use axum::http::StatusCode;
use axum::Json;
use candle_conversation::tuning::{
    mode, Mode, Tunable, FORWARD, HANDOFF, PROJECTION, RANKING, SCHEDULER,
};
use serde::{Deserialize, Serialize};

use crate::calibrate::tuning::CALIBRATE;
use crate::ingest_tuning::INGEST;

/// One tunable as the API shows it: its value in each mode.
#[derive(Debug, Serialize, PartialEq)]
pub struct Shown {
    pub name: &'static str,
    pub resident: f64,
    pub streaming: f64,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    /// Whether it holds a value per mode; one that does not shows the same in
    /// both.
    pub per_mode: bool,
    pub doc: &'static str,
}

/// Every tunable, and the mode this card reads them in now.
#[derive(Debug, Serialize, PartialEq)]
pub struct Listed {
    pub mode: &'static str,
    pub tunables: Vec<Shown>,
}

/// What to set: one tunable, for one mode (`resident`, `streaming`) or both
/// when `mode` is absent, to `value` — its default when `value` is absent.
#[derive(Debug, Deserialize)]
pub struct Set {
    pub name: String,
    pub mode: Option<String>,
    pub value: Option<f64>,
}

fn every() -> impl Iterator<Item = &'static Tunable> {
    SCHEDULER
        .iter()
        .chain(FORWARD.iter())
        .chain(HANDOFF.iter())
        .chain(PROJECTION.iter())
        .chain(RANKING.iter())
        .chain(CALIBRATE.iter())
        .chain(INGEST.iter())
        .copied()
}

fn shown(t: &Tunable) -> Shown {
    Shown {
        name: t.name,
        resident: t.get_in(Mode::Resident),
        streaming: t.get_in(Mode::Streaming),
        default: t.default_value(),
        min: t.min(),
        max: t.max(),
        per_mode: t.per_mode(),
        doc: t.doc,
    }
}

/// `GET /v1/tuning` — every tunable, its values, default and range.
pub async fn list() -> Json<Listed> {
    Json(Listed {
        mode: mode().as_str(),
        tunables: every().map(shown).collect(),
    })
}

/// `PUT /v1/tuning` `{"name": …, "mode": …, "value": …}`. 404 for a name no
/// tunable has, 422 for an unknown mode or a value the tunable refuses.
pub async fn set(Json(req): Json<Set>) -> Result<Json<Shown>, (StatusCode, String)> {
    let Some(t) = every().find(|t| t.name == req.name) else {
        return Err((StatusCode::NOT_FOUND, format!("no tunable {:?}", req.name)));
    };
    let at = match req.mode.as_deref() {
        None => None,
        Some(m) => Some(Mode::parse(m).ok_or_else(|| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("mode {m:?} is neither resident nor streaming"),
            )
        })?),
    };
    match req.value {
        Some(v) => {
            t.set(at, v)
                .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, format!("{}: {e}", t.name)))?;
        }
        None => t.reset(at),
    }
    tracing::info!(
        target: "zend::tuning",
        name = t.name,
        mode = at.map_or("both", Mode::as_str),
        resident = t.get_in(Mode::Resident),
        streaming = t.get_in(Mode::Streaming),
        "tunable set"
    );
    Ok(Json(shown(t)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every tunable has a name of its own**, so a set reaches the one it
    /// names.
    #[test]
    fn every_tunable_has_a_name_of_its_own() {
        let mut names: Vec<&str> = every().map(|t| t.name).collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n);
    }

    /// **Each default sits in its own range.**
    #[test]
    fn each_default_sits_in_its_range() {
        for t in every() {
            assert!(
                (t.min()..=t.max()).contains(&t.default_value()),
                "{} default {} outside [{}, {}]",
                t.name,
                t.default_value(),
                t.min(),
                t.max()
            );
        }
    }
}
