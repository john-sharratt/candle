//! The forward's mode tunables: how a step's airtime is split between the
//! prompts the creep advances and the decodes riding beside them — prefill
//! alone, decode alone, or both — and how long a decode quantum runs before the
//! loop admits again. Each default is the value the scheduler ran at as a
//! constant (`scheduler::turn_airtime`, `prefill::decode_priority`,
//! `run::creep_airtime`, `creep_slice`, `prefill::rate_model`, `run`,
//! `urgent_hold`).

use super::Tunable;

/// Decode's airtime per second of the creep's for a `Low` decode beside a
/// prompt it outranks.
pub static RATIO_LOW: Tunable = Tunable::new(
    "forward.ratio_low",
    "decode airtime per second of prefill for a Low decode",
    1.0,
    1.0,
    256.0,
);

/// The same, for a `Normal` decode.
pub static RATIO_NORMAL: Tunable = Tunable::new(
    "forward.ratio_normal",
    "decode airtime per second of prefill for a Normal decode",
    16.0,
    1.0,
    512.0,
);

/// The same, for a `High` or `Urgent` decode.
pub static RATIO_HIGH: Tunable = Tunable::new(
    "forward.ratio_high",
    "decode airtime per second of prefill for a High or Urgent decode",
    64.0,
    1.0,
    1024.0,
);

/// The ratio a live prompt takes beside a decode of its own band before the
/// backlogs are measured, and what triggers the split by backlog.
pub static HIGH_BESIDE_HIGH: Tunable = Tunable::new(
    "forward.high_beside_high_ratio",
    "decode airtime per second of prefill for a live prompt beside its own band",
    2.0,
    1.0,
    64.0,
);

/// The widest the split by backlog may go either way.
pub static MAX_RATIO: Tunable = Tunable::new(
    "forward.max_ratio",
    "widest the backlog split may lean either way",
    64.0,
    2.0,
    1024.0,
);

/// The floor of the split on a card that streams its experts, so prompts
/// prefill in bursts and decode runs between them on a warm cache.
pub static STREAMING_FLOOR: Tunable = Tunable::new(
    "forward.streaming_floor",
    "least decode airtime per second of prefill on a card streaming its experts",
    2.0,
    1.0,
    64.0,
);

/// The longest a live decode may go between tokens and still read as a
/// stream, in ms — what bounds a co-batched step's slice of the creep.
pub static STREAM_GAP_MS: Tunable = Tunable::new(
    "forward.stream_gap_ms",
    "longest ms between a live decode's tokens; bounds a co-batched slice",
    250.0,
    20.0,
    5000.0,
);

/// The newest decode-only step's weight in its smoothed time, which sizes both
/// the debt a co-batched step owes decode and the creep's slice.
pub static DECODE_ONLY_WEIGHT: Tunable = Tunable::new(
    "forward.decode_only_weight",
    "smoothing of the decode-only step time the debt and slice are sized by",
    0.25,
    0.01,
    1.0,
);

/// The longest a prefill-only step's slice runs, in ms, and the slice a creep
/// that yields to nothing is given.
pub static DECODE_LESS_SLICE_MS: Tunable = Tunable::new(
    "forward.decode_less_slice_ms",
    "longest ms a prefill-only step's slice runs",
    250.0,
    20.0,
    10_000.0,
);

/// The newest step's weight in the per-layer-row prefill cost that sizes each
/// creep window.
pub static CREEP_COST_WEIGHT: Tunable = Tunable::new(
    "forward.creep_cost_weight",
    "smoothing of the per-layer-row prefill cost a creep window is sized by",
    0.25,
    0.01,
    1.0,
);

/// The longest a decode quantum runs, in ms, before the loop forms the
/// prefill group again and admits.
pub static WAVE_SLICE_MS: Tunable = Tunable::new(
    "forward.wave_slice_ms",
    "longest ms a decode quantum runs before the loop admits again",
    2000.0,
    100.0,
    60_000.0,
);

/// The most decode steps a quantum runs before the loop admits again.
pub static MAX_DECODE_STEPS: Tunable = Tunable::new(
    "forward.max_decode_steps",
    "most decode steps a quantum runs before the loop admits again",
    256.0,
    1.0,
    16_384.0,
);

/// While an `Urgent` turn runs, a `Low` decode rides one step in this many.
pub static LOW_RIDES_EVERY: Tunable = Tunable::new(
    "forward.low_rides_every",
    "one step in this many a Low decode rides while an Urgent turn runs",
    4.0,
    1.0,
    64.0,
);

/// Every forward-mode tunable, in the order the API lists them.
pub static FORWARD: [&Tunable; 13] = [
    &RATIO_LOW,
    &RATIO_NORMAL,
    &RATIO_HIGH,
    &HIGH_BESIDE_HIGH,
    &MAX_RATIO,
    &STREAMING_FLOOR,
    &STREAM_GAP_MS,
    &DECODE_ONLY_WEIGHT,
    &DECODE_LESS_SLICE_MS,
    &CREEP_COST_WEIGHT,
    &WAVE_SLICE_MS,
    &MAX_DECODE_STEPS,
    &LOW_RIDES_EVERY,
];
