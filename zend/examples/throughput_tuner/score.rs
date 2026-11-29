//! What a window of the card's work scores: its aggregate rate, from the
//! engine's telemetry rows.
//!
//! `/v1/telemetry` answers one row per 5-second slot of the wall clock
//! (`waves`), each with the tokens every forward of the slot produced (`tok`) —
//! prefill and decode, every session together. A window's score is their sum
//! over the window's seconds: what the card did in aggregate, not what any one
//! stream ran at.

use serde_json::Value;

/// One window's reading.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// Tokens a second, every session together.
    pub tok_s: f64,
    /// Slots the window held.
    pub slots: usize,
    /// Mean decode rows, prefill rows and sessions on the card a slot.
    pub dec: f64,
    pub pre: f64,
    pub sessions: f64,
    /// Mean MiB the expert zone held.
    pub experts_mib: f64,
    /// Mean ms a slot spent reprojecting.
    pub reproj_ms: f64,
}

/// The reading of `telemetry`'s rows that start at or after `since_ms`, over
/// `secs` seconds.
pub fn reading(telemetry: &Value, since_ms: u64, secs: f64) -> Reading {
    let rows: Vec<&Value> = telemetry
        .get("waves")
        .and_then(Value::as_array)
        .map(|w| {
            w.iter()
                .filter(|r| r.get("at").and_then(Value::as_u64).unwrap_or(0) >= since_ms)
                .collect()
        })
        .unwrap_or_default();
    let field = |r: &Value, k: &str| r.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let mean = |f: &dyn Fn(&Value) -> f64| {
        if rows.is_empty() {
            0.0
        } else {
            rows.iter().map(|r| f(r)).sum::<f64>() / rows.len() as f64
        }
    };
    Reading {
        tok_s: rows.iter().map(|r| field(r, "tok")).sum::<f64>() / secs.max(1.0),
        slots: rows.len(),
        dec: mean(&|r| field(r, "dec")),
        pre: mean(&|r| field(r, "pre")),
        sessions: mean(&|r| field(r, "slots")),
        experts_mib: mean(&|r| r.get("vram").map_or(0.0, |v| field(v, "experts"))),
        reproj_ms: mean(&|r| field(r, "reproj")),
    }
}

/// Whether `trial` beats `baseline` by more than `margin` (a fraction).
pub fn beats(trial: f64, baseline: f64, margin: f64) -> bool {
    trial > baseline * (1.0 + margin)
}

/// Whether `trial` beats the baseline read on either side of it — `before` and
/// `after`, at the held values — by more than `margin`. The work under a sweep
/// drifts on its own (calibration's mix of files moved the same settings from
/// 296 to 254 tok/s in a quarter of an hour), and a trial read between two
/// baselines is judged against where the card stood while it ran, not where it
/// stood before.
pub fn beats_bracketed(trial: f64, before: f64, after: f64, margin: f64) -> bool {
    beats(trial, (before + after) / 2.0, margin)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// **A window scores the tokens of its own rows, over its seconds**, and
    /// leaves out the rows before it.
    #[test]
    fn a_window_scores_its_own_rows() {
        let t = json!({"waves": [
            {"at": 1_000, "tok": 9_999.0},
            {"at": 5_000, "tok": 500.0, "dec": 40.0, "pre": 20.0, "slots": 60.0,
             "reproj": 100.0, "vram": {"experts": 40_000.0}},
            {"at": 10_000, "tok": 700.0, "dec": 30.0, "pre": 24.0, "slots": 50.0,
             "reproj": 300.0, "vram": {"experts": 42_000.0}},
        ]});
        let r = reading(&t, 5_000, 10.0);
        assert_eq!(r.slots, 2);
        assert!((r.tok_s - 120.0).abs() < 1e-9);
        assert_eq!((r.dec, r.pre, r.sessions), (35.0, 22.0, 55.0));
        assert_eq!((r.experts_mib, r.reproj_ms), (41_000.0, 200.0));
    }

    /// **No rows read as nothing done.**
    #[test]
    fn no_rows_read_as_nothing() {
        assert_eq!(reading(&json!({}), 0, 60.0), Reading::default());
    }

    /// **A trial must clear the margin, not merely tie.**
    #[test]
    fn a_trial_must_clear_the_margin() {
        assert!(beats(103.0, 100.0, 0.02));
        assert!(!beats(102.0, 100.0, 0.02));
        assert!(!beats(90.0, 100.0, 0.02));
    }

    /// **A bracketed trial is judged against the baselines' mean**: a card
    /// drifting down from 300 to 250 makes 290 a win, though it lost to the
    /// first baseline; drifting up from 250 to 300, 280 loses, though it beat
    /// the first.
    #[test]
    fn a_bracketed_trial_is_judged_against_both_baselines() {
        assert!(beats_bracketed(290.0, 300.0, 250.0, 0.04));
        assert!(!beats_bracketed(280.0, 250.0, 300.0, 0.04));
    }
}
