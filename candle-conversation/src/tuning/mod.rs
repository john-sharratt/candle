//! Runtime values that shape how the engine paces its work — set while it
//! runs, through the daemon's tuning API, each read lock-free on every use and
//! held apart for a card that holds its experts and one that streams them.
//!
//! - `tunable`: one value per mode, its default and its range; the card's
//!   mode.
//! - `scheduler`: the scheduler's width ceilings, rate dials, and the
//!   admission gate's and budget's throttles.
//! - `forward`: how a step's airtime is split between prefill and decode, and
//!   how long a decode quantum runs.
//! - `handoff`: which finished prefills are checkpointed at the handoff to
//!   decode when the decode floor cannot carry them.
//! - `projection`: how reprojections gather into batches.
//! - `ranking`: how much of each ranked section the knowledge-base scan reads.

pub mod forward;
pub mod handoff;
pub mod projection;
pub mod ranking;
mod scheduler;
mod tunable;

pub use forward::FORWARD;
pub use handoff::HANDOFF;
pub use projection::PROJECTION;
pub use ranking::RANKING;

pub use scheduler::{
    ADMIT_QUANTUM_MIB, DECODE_WIDTH, DECODE_WIDTH_DEFAULT, EVICTION_MARGIN_MIB,
    EVIDENCE_GROW_TICKS, LEVEL_CUT_COOLDOWN_MS, PREFILL_MIN_ADVANCE, PREFILL_WIDTH, RATE_ALPHA,
    RATE_MIN_GAIN, RATE_SEED_FRACTION, SCHEDULER, STREAMING_SHARE,
};
pub use tunable::{mode, note_streaming, Mode, Refused, Tunable};
