//! The scheduler's tunables: the width ceilings beneath its rate model, the
//! rate model's own dials, and the expert-residency hold its admission gate
//! keeps. Each default is the value the scheduler ran at as a constant.

use super::Tunable;

/// How many in-flight prefills may coalesce into one ragged forward, whatever
/// the byte budget would allow — the backstop beneath the admission budget's
/// setpoint, so an error in the cost model costs throughput rather than the
/// daemon. Also what a caller that queues many turns at once sizes its window
/// by.
///
/// 32: under calibration on BlackWorld (2026-11-29) the prefill sat at 24, the
/// cap, every reading; 32 scored ~10% better, and 48 doubled the gap between a
/// stream's tokens (60 → 115 ms) for little more prefill.
pub static PREFILL_WIDTH: Tunable = Tunable::new(
    "scheduler.prefill_width",
    "most prefills one forward carries — the backstop beneath the admission budget",
    32.0,
    1.0,
    64.0,
);

/// [`DECODE_WIDTH`]'s default: the width the aggregate benchmark runs at — the
/// engine is known to carry that many sessions, so a ceiling below it would
/// refuse work the hardware has been shown to do. What a caller that sizes its
/// own concurrency by the decode is sized from.
pub const DECODE_WIDTH_DEFAULT: f64 = 64.0;

/// The decode counterpart of [`PREFILL_WIDTH`]. The range stops at twice its
/// default, a width no kernel has been shown past.
pub static DECODE_WIDTH: Tunable = Tunable::new(
    "scheduler.decode_width",
    "most sessions one decode forward carries — the backstop beneath the rate model",
    DECODE_WIDTH_DEFAULT,
    1.0,
    2.0 * DECODE_WIDTH_DEFAULT,
);

/// How far one forward moves the rate model's estimates: a sixth of the way at
/// most, against a machine whose throughput varies about two times between
/// runs.
pub static RATE_ALPHA: Tunable = Tunable::new(
    "rate.alpha",
    "how far one forward moves the rate model's estimates",
    0.15,
    0.01,
    1.0,
);

/// The least relative gain in throughput an admission must buy.
pub static RATE_MIN_GAIN: Tunable = Tunable::new(
    "rate.min_gain",
    "least relative throughput gain an admission must buy",
    0.01,
    0.0,
    0.5,
);

/// The rate model's first copy-rate estimate, as a fraction of the link the
/// device measured: conservative, so the model learns upward. Read when the
/// model is built, so a set applies from the next start.
pub static RATE_SEED_FRACTION: Tunable = Tunable::new(
    "rate.seed_fraction",
    "first copy-rate estimate as a fraction of the measured link (applies at start)",
    0.8,
    0.1,
    1.0,
);

/// The share of the model's experts the weight zone must be unable to hold,
/// at most, before a card counts as streaming them and a prefill that will
/// decode is held to the decode floor. What the mode is judged by, so one
/// value whatever the mode.
pub static STREAMING_SHARE: Tunable = Tunable::single(
    "admit.streaming_share",
    "share of experts the zone cannot hold before a card counts as streaming",
    0.30,
    0.0,
    1.0,
);

/// The admission budget's quantum, in MiB: the byte step its setpoint grows
/// by, and the floor it is never cut below. 256 MiB is roughly 1,300 tokens of
/// unsealed K/V on a 30B-class model — coarse enough that the controller is not
/// chasing single turns, fine enough that a card has many notches between the
/// floor and its ceiling.
pub static ADMIT_QUANTUM_MIB: Tunable = Tunable::new(
    "admit.quantum_mib",
    "MiB the admission budget steps by, and its floor",
    256.0,
    16.0,
    4096.0,
);

/// The least advance the engine hands a prefill, in rows — the width a forward
/// worth running is priced at. A multiple of the chunk.
pub static PREFILL_MIN_ADVANCE: Tunable = Tunable::new(
    "admit.prefill_min_advance",
    "least rows a prefill is advanced by, and the width a forward is priced at",
    128.0,
    32.0,
    2048.0,
);

/// Consecutive evidence ticks (one per ~2 s of regulator cadence) before a
/// budget cut to its floor reopens by one quantum: a wedged budget walks back
/// up in minutes while a transient spike still cuts it at once.
pub static EVIDENCE_GROW_TICKS: Tunable = Tunable::new(
    "admit.evidence_grow_ticks",
    "regulator ticks of clean throughput before a cut budget reopens a quantum",
    3.0,
    1.0,
    60.0,
);

/// Milliseconds between budget cuts a standing condition drives: a cut lowers
/// the seal rate, which takes about a drain pass to show in the signal that
/// caused it, so cutting faster decides against stale evidence.
pub static LEVEL_CUT_COOLDOWN_MS: Tunable = Tunable::new(
    "admit.level_cut_cooldown_ms",
    "ms between budget cuts a standing condition drives",
    5000.0,
    100.0,
    120_000.0,
);

/// The ground, in MiB, admission keeps clear above the expert cache's floor
/// for decode, so the cache always has a slot to evict.
pub static EVICTION_MARGIN_MIB: Tunable = Tunable::new(
    "admit.eviction_margin_mib",
    "MiB kept clear above the expert floor for decode, so the cache can evict",
    512.0,
    0.0,
    8192.0,
);

/// Every scheduler tunable, in the order the API lists them.
pub static SCHEDULER: [&Tunable; 11] = [
    &PREFILL_WIDTH,
    &DECODE_WIDTH,
    &RATE_ALPHA,
    &RATE_MIN_GAIN,
    &RATE_SEED_FRACTION,
    &STREAMING_SHARE,
    &EVICTION_MARGIN_MIB,
    &ADMIT_QUANTUM_MIB,
    &PREFILL_MIN_ADVANCE,
    &EVIDENCE_GROW_TICKS,
    &LEVEL_CUT_COOLDOWN_MS,
];
