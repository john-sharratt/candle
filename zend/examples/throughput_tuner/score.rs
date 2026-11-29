//! What a window of the card's work scores, read from three places at once:
//!
//! - `/v1/phases` — one row per phase per 5-second slot of the wall clock, each
//!   with the tokens it produced (`tok`), the wall-clock it held (`dur`, ms)
//!   and the slot's waves' windows (`win`, ms). From the `decode` and `prefill`
//!   rows: each one's rate, the share of the wall it held, how fast decode ran
//!   while it ran, and the gap between one session's tokens.
//! - `/v1/telemetry` — one row per slot with the sessions on the card and the
//!   whole card cut by what holds each byte (`vram`, MiB).
//! - `/v1/status` — the calibration units still owed, read at the window's two
//!   ends: what fell between them is the calibrations the window committed.
//!
//! **The score is a balance, not a sum.** Aggregate tokens a second rewards a
//! lever that floods the card with prefill while every decode stalls, and a
//! calibration needs both halves — its file read, then its questions decoded.
//! So the score is the geometric mean of decode's rate, prefill's rate, one
//! session's decode rate (the inverse of its token gap: latency) and the
//! calibrations a minute: a tenth gained in any one counts as a tenth gained
//! in any other, and a lever that buys one by starving another reads as the
//! trade it is.

use std::collections::BTreeMap;

use serde_json::Value;

/// One window's reading.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// Slots the window held.
    pub slots: usize,
    /// Decode's and prefill's tokens a second over the window, every session
    /// together.
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    /// Decode's tokens a second of the wall-clock decode held: how fast it ran
    /// while it ran.
    pub decode_velocity: f64,
    /// The share of the slots' wave windows decode and prefill held.
    pub decode_share: f64,
    pub prefill_share: f64,
    /// Mean ms between one decoding session's tokens.
    pub token_gap_ms: f64,
    /// Calibration units committed a minute; `None` when no calibration pass
    /// ran across the window, or one began inside it.
    pub calib_per_min: Option<f64>,
    /// Mean decode rows, prefill rows and sessions on the card a slot.
    pub dec: f64,
    pub pre: f64,
    pub sessions: f64,
    /// Mean MiB of each band of the card.
    pub vram: BTreeMap<String, f64>,
    /// How batched the window's reprojections were.
    pub batching: Batching,
    /// The share of the slots' wave windows the projection band held.
    pub projection_share: f64,
    /// The balance this window scores ([`balance`]).
    pub score: f64,
}

/// One phase's rows over a window, summed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PhaseSum {
    /// Tokens, or what the kind counts in `tok`.
    tok: f64,
    /// Wall-clock, ms.
    dur: f64,
    /// Operations — forwards, seals, batches.
    n: f64,
    /// The most any one slot's row carried in `seq`.
    seq_max: f64,
}

/// How batched a window's reprojections were, from its `projection` and
/// `scan` rows (`docs/reprojection_batching.md` §4).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Batching {
    /// Reprojection batches, and the reprojections they carried.
    pub batches: f64,
    pub reprojections: f64,
    /// The largest batch.
    pub largest: f64,
    /// Arena launches the scans asked for, and those the arena ran.
    pub launches_asked: f64,
    pub launches_run: f64,
}

/// The phase rows of `phases` that start at or after `since_ms`, summed by
/// kind, and the slots' windows (ms) once per slot.
fn phase_sums(phases: &Value, since_ms: u64) -> (BTreeMap<String, PhaseSum>, f64, usize) {
    let mut by_kind: BTreeMap<String, PhaseSum> = BTreeMap::new();
    let mut win_by_slot: BTreeMap<u64, f64> = BTreeMap::new();
    let points = phases
        .get("points")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for p in &points {
        let at = p.get("at").and_then(Value::as_u64).unwrap_or(0);
        if at < since_ms {
            continue;
        }
        let num = |k: &str| p.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        let kind = p
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let e = by_kind.entry(kind).or_default();
        e.tok += num("tok");
        e.dur += num("dur");
        e.n += num("n");
        e.seq_max = e.seq_max.max(num("seq"));
        win_by_slot.insert(at, num("win"));
    }
    let win = win_by_slot.values().sum();
    (by_kind, win, win_by_slot.len())
}

/// The telemetry rows that start at or after `since_ms`.
fn wave_rows(telemetry: &Value, since_ms: u64) -> Vec<&Value> {
    telemetry
        .get("waves")
        .and_then(Value::as_array)
        .map(|w| {
            w.iter()
                .filter(|r| r.get("at").and_then(Value::as_u64).unwrap_or(0) >= since_ms)
                .collect()
        })
        .unwrap_or_default()
}

/// The units a status answer says are still owed calibration.
pub fn owed(status: &Value) -> Option<f64> {
    status
        .pointer("/tenants/zend/calibration_owed")
        .and_then(Value::as_f64)
}

/// Calibrations a minute from the units owed at a window's two ends; `None`
/// when nothing was owed at its start or a new pass raised the count inside it.
pub fn calibrations_per_min(before: Option<f64>, after: Option<f64>, secs: f64) -> Option<f64> {
    let (b, a) = (before?, after?);
    (b > 0.0 && a <= b).then(|| (b - a) * 60.0 / secs.max(1.0))
}

/// The geometric mean of every factor above zero — a factor the window could
/// not read (no calibration ran) is left out rather than zeroing the rest.
pub fn balance(factors: &[Option<f64>]) -> f64 {
    let held: Vec<f64> = factors
        .iter()
        .flatten()
        .copied()
        .filter(|f| *f > 0.0)
        .collect();
    if held.is_empty() {
        return 0.0;
    }
    held.iter().product::<f64>().powf(1.0 / held.len() as f64)
}

/// A slot's width, seconds: every row covers one.
const SLOT_S: f64 = 5.0;

/// The reading of the rows that start at or after `since_ms`, with the
/// calibrations `calib_per_min` the window committed. Rates are over the slots
/// read, whole: the slot the window opened inside and the one still filling
/// at its close are not answered.
pub fn reading(
    phases: &Value,
    telemetry: &Value,
    since_ms: u64,
    calib_per_min: Option<f64>,
) -> Reading {
    let (by_kind, win_ms, slots) = phase_sums(phases, since_ms);
    let secs = (slots as f64 * SLOT_S).max(1.0);
    let kind = |k: &str| by_kind.get(k).copied().unwrap_or_default();
    let (decode, prefill) = (kind("decode"), kind("prefill"));
    let (dec_tok, dec_dur) = (decode.tok, decode.dur);
    let (pre_tok, pre_dur) = (prefill.tok, prefill.dur);
    let (projection, scan) = (kind("projection"), kind("scan"));
    let batching = Batching {
        batches: projection.n,
        reprojections: projection.tok,
        largest: projection.seq_max,
        launches_asked: scan.tok,
        launches_run: scan.n,
    };
    let share = |dur: f64| if win_ms > 0.0 { dur / win_ms } else { 0.0 };

    let rows = wave_rows(telemetry, since_ms);
    let field = |r: &Value, k: &str| r.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let mean = |f: &dyn Fn(&Value) -> f64| {
        if rows.is_empty() {
            0.0
        } else {
            rows.iter().map(|r| f(r)).sum::<f64>() / rows.len() as f64
        }
    };
    let dec = mean(&|r| field(r, "dec"));
    let mut vram: BTreeMap<String, f64> = BTreeMap::new();
    for r in &rows {
        if let Some(bands) = r.get("vram").and_then(Value::as_object) {
            for (k, v) in bands {
                *vram.entry(k.clone()).or_default() += v.as_f64().unwrap_or(0.0);
            }
        }
    }
    for v in vram.values_mut() {
        *v /= rows.len().max(1) as f64;
    }

    let decode_tok_s = dec_tok / secs;
    // Each decoding session's tokens a second is decode's rate shared among
    // the sessions decoding; its gap is the inverse.
    let session_rate = if dec > 0.0 { decode_tok_s / dec } else { 0.0 };
    let token_gap_ms = if session_rate > 0.0 {
        1000.0 / session_rate
    } else {
        0.0
    };
    let prefill_tok_s = pre_tok / secs;
    Reading {
        slots,
        decode_tok_s,
        prefill_tok_s,
        decode_velocity: if dec_dur > 0.0 {
            dec_tok * 1000.0 / dec_dur
        } else {
            0.0
        },
        decode_share: share(dec_dur),
        prefill_share: share(pre_dur),
        token_gap_ms,
        calib_per_min,
        dec,
        pre: mean(&|r| field(r, "pre")),
        sessions: mean(&|r| field(r, "slots")),
        vram,
        batching,
        projection_share: share(projection.dur),
        score: balance(&[
            Some(decode_tok_s),
            Some(prefill_tok_s),
            Some(session_rate),
            calib_per_min,
        ]),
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

    /// **A window reads each phase's rate, share and velocity, the session
    /// gap and the card's bands, from its own rows only.**
    #[test]
    fn a_window_reads_its_own_rows() {
        let phases = json!({"points": [
            {"at": 1_000, "kind": "decode", "tok": 9_999.0, "dur": 9_999.0, "win": 5_000.0},
            {"at": 5_000, "kind": "decode", "tok": 400.0, "dur": 2_000.0, "win": 5_000.0},
            {"at": 5_000, "kind": "prefill", "tok": 3_000.0, "dur": 2_500.0, "win": 5_000.0},
            {"at": 10_000, "kind": "decode", "tok": 600.0, "dur": 3_000.0, "win": 5_000.0},
            {"at": 10_000, "kind": "prefill", "tok": 1_000.0, "dur": 1_500.0, "win": 5_000.0},
            {"at": 5_000, "kind": "projection", "tok": 9.0, "dur": 1_000.0, "seq": 6.0,
             "n": 2.0, "win": 5_000.0},
            {"at": 10_000, "kind": "projection", "tok": 4.0, "dur": 500.0, "seq": 4.0,
             "n": 1.0, "win": 5_000.0},
            {"at": 5_000, "kind": "scan", "tok": 40.0, "dur": 0.0, "n": 12.0, "win": 5_000.0},
        ]});
        let telemetry = json!({"waves": [
            {"at": 1_000, "dec": 99.0},
            {"at": 5_000, "dec": 20.0, "pre": 4.0, "slots": 40.0,
             "vram": {"experts": 40_000.0, "kv": 8_000.0}},
            {"at": 10_000, "dec": 30.0, "pre": 2.0, "slots": 50.0,
             "vram": {"experts": 42_000.0, "kv": 6_000.0}},
        ]});
        let r = reading(&phases, &telemetry, 5_000, Some(6.0));
        assert_eq!(r.slots, 2);
        // 1,000 decode tokens and 4,000 prefill tokens over two 5 s slots.
        assert_eq!((r.decode_tok_s, r.prefill_tok_s), (100.0, 400.0));
        // 1,000 decode tokens over 5 s of decode: 200 a second while it ran.
        assert_eq!(r.decode_velocity, 200.0);
        // 5 s and 4 s of 10 s of windows.
        assert_eq!((r.decode_share, r.prefill_share), (0.5, 0.4));
        // 100 tokens a second among 25 sessions: 4 each, one every 250 ms.
        assert_eq!(r.token_gap_ms, 250.0);
        assert_eq!((r.dec, r.pre, r.sessions), (25.0, 3.0, 45.0));
        assert_eq!(r.vram["experts"], 41_000.0);
        assert_eq!(r.vram["kv"], 7_000.0);
        // Three batches carried 13 reprojections, 6 the most; 40 launches
        // asked, 12 run; the projection band held 1.5 s of 10.
        assert_eq!(
            r.batching,
            Batching {
                batches: 3.0,
                reprojections: 13.0,
                largest: 6.0,
                launches_asked: 40.0,
                launches_run: 12.0,
            }
        );
        assert_eq!(r.projection_share, 0.15);
        // The geometric mean of 100, 400, 4 and 6.
        let want = (100.0f64 * 400.0 * 4.0 * 6.0).powf(0.25);
        assert!((r.score - want).abs() < 1e-9);
    }

    /// **No rows read as nothing done.**
    #[test]
    fn no_rows_read_as_nothing() {
        let r = reading(&json!({}), &json!({}), 0, None);
        assert_eq!((r.slots, r.decode_tok_s, r.score), (0, 0.0, 0.0));
    }

    /// **Calibrations a minute are what the owed count fell by**, and nothing
    /// when no pass ran or one began inside the window.
    #[test]
    fn calibrations_are_what_the_owed_count_fell_by() {
        assert_eq!(
            calibrations_per_min(Some(1_000.0), Some(970.0), 300.0),
            Some(6.0)
        );
        assert_eq!(calibrations_per_min(Some(0.0), Some(0.0), 300.0), None);
        assert_eq!(calibrations_per_min(Some(100.0), Some(900.0), 300.0), None);
        assert_eq!(calibrations_per_min(None, Some(900.0), 300.0), None);
        let status = json!({"tenants": {"zend": {"calibration_owed": 42}}});
        assert_eq!(owed(&status), Some(42.0));
    }

    /// **The balance leaves out what the window could not read**, rather than
    /// zeroing everything beside it.
    #[test]
    fn the_balance_leaves_out_an_unread_factor() {
        assert_eq!(balance(&[Some(4.0), Some(16.0), None]), 8.0);
        assert_eq!(balance(&[None, Some(0.0)]), 0.0);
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
