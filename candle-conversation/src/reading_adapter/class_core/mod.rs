//! The class core (`docs/kv_reading_adapter.md` §3.4, §5.3, §8.1): the form
//! of the reading adapter the lab chose, fitted from statistics summed in one
//! pass.
//!
//! - `class`: a corrected token's class, and the class the slot's chunk
//!   table carries for it.
//! - `stats`: one KV head's sufficient statistics per class.
//! - `assemble`: the class core's normal equations from those statistics,
//!   under a projection `A`.
//! - `solve`: one head's class core, its ridge chosen and scored on held-out
//!   pairs.

pub mod assemble;
pub mod class;
pub mod solve;
pub mod stats;

pub use assemble::Layout;
pub use class::{class_of, slot_class, CLASSES};
pub use solve::{columns, solve_head, weighed_share, HeadCore};
pub use stats::ClassStats;
