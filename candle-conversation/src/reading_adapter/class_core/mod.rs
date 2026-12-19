//! The class core (`docs/kv_reading_adapter.md` §3.4, §5.3, §8.1): the form
//! of the reading adapter the lab chose, fitted from statistics summed in one
//! pass.
//!
//! - `class`: a corrected token's class from its place in the fit's rows.
//! - `stats`: one KV head's sufficient statistics per class.
//! - `assemble`: the class core's normal equations from those statistics,
//!   under a projection `A`.
//! - `solve`: one head's class core, its ridge chosen and scored on held-out
//!   pairs.
//! - `pass`: a calibration pass's statistics over every KV head, pair by
//!   pair, and the adapter solved from them.

pub mod assemble;
pub mod class;
pub mod pass;
pub mod solve;
pub mod stats;

pub use assemble::Layout;
pub use class::{class_of, slice_byte, CLASSES};
pub use pass::{pair_classes, CorePass, SolvedPass};
pub use solve::{columns, solve_head, weighed_share, HeadCore};
pub use stats::ClassStats;
