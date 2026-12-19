//! The reading adapter's calibration phase (`docs/kv_reading_adapter.md`
//! §8.1): pairs drawn over the knowledge base, the class core summed and
//! solved, stored when it clears the gate, and installed by every member as
//! its record applies. The pass itself runs in `session::reading_calibration`.
//!
//! - [`phase`]: when the pass goes — once the question calibration has
//!   drained.
//! - [`progress`]: how far it has got, for the status and its bar.
//! - [`record`]: the adapter's keyed object, read and written.

pub mod phase;
pub mod progress;
pub mod record;

/// Pairs a pass fits on (`docs/kv_reading_adapter.md` §5.3: the lab's 160).
pub const FIT_PAIRS: usize = 160;

/// Pairs a pass scores on, apart from those.
pub const HELD_OUT_PAIRS: usize = 40;

/// The class core's rank: the most the kernels take.
pub const RANK: usize = 32;

/// The held-out share an adapter must explain to be stored.
pub const SHARE_FLOOR: f64 = 0.20;
