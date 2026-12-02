//! This process's signature parameters, set once when the engine is built.
//!
//! A genuine singleton, not configuration: one process loads one model, and
//! its parameters are a function of that model. It exists so the substrate's
//! read paths can refuse a history signed under other parameters without every
//! caller threading the parameters down to them. Unset means "do not check" —
//! the shape it takes in tests, which build signatures directly rather than
//! through a model.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use super::params::SigParams;
use super::record::{decode_history, decode_records, history_stamp, HistoryError, SigRecord};

static ACTIVE: OnceLock<SigParams> = OnceLock::new();

/// Set once a refused history has been reported, so a scan that meets the
/// same foreign records on every pass says so once.
static MISMATCH_REPORTED: AtomicBool = AtomicBool::new(false);

/// Publish this process's parameters. The first call wins.
pub fn set_active_params(params: SigParams) {
    let _ = ACTIVE.set(params);
}

/// This process's parameters, if an engine has published them.
pub fn active_params() -> Option<&'static SigParams> {
    ACTIVE.get()
}

/// Whether a history stamped `stamp` may be read in this process: any stamp
/// when no parameters are published, else only theirs. A refusal is reported
/// once.
pub fn admits(stamp: u64) -> bool {
    let Some(params) = active_params() else {
        return true;
    };
    let expected = params.stamp();
    if stamp == expected {
        return true;
    }
    if !MISMATCH_REPORTED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            target: "candle_conversation::provenance",
            stamp = format!("{stamp:016x}"),
            expected = format!("{expected:016x}"),
            "a signature history signed under other parameters is refused; scans skip it"
        );
    }
    false
}

/// A stored history's records, refused when it was signed under parameters
/// other than this process's (see [`admits`]). `None` for bytes that are not a
/// readable history.
pub fn decode_history_for_scoring(bytes: &[u8]) -> Option<Vec<SigRecord>> {
    let stamp = history_stamp(bytes)?;
    if !admits(stamp) {
        return None;
    }
    match active_params() {
        Some(params) => decode_history(params, bytes).ok(),
        None => decode_records(bytes).ok(),
    }
}

/// Why `bytes` would not decode for scoring, for a caller that reports it.
pub fn history_refusal(bytes: &[u8]) -> Option<HistoryError> {
    let stamp = match history_stamp(bytes) {
        Some(s) => s,
        None => return Some(HistoryError::NotAHistory),
    };
    match active_params() {
        Some(p) if p.stamp() != stamp => Some(HistoryError::OtherParams {
            stamp,
            expected: p.stamp(),
        }),
        _ => decode_records(bytes).err(),
    }
}
