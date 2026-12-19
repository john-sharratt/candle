//! The reading adapter's lab (`docs/kv_reading_adapter.md` §5.3): forms of the
//! adapter compared on captured pairs (`capture`), all fitted in closed form
//! on the same pairs and scored on the same held-out ones, so that the form
//! built into the attention kernels is the one the data supports.
//!
//! - `blocks`: the inputs a form may read — the token's V, a constant, its
//!   class, the class core, its section's context, random features of V —
//!   laid end to end as one feature row.
//! - `normal_eq`: the Gram statistics of the full row, and the ridge solve and
//!   held-out share of any subset of its columns.
//! - `run`: the splits, the two passes per KV layer, the forms, the scores.

pub mod blocks;
pub mod normal_eq;
pub mod run;

pub use run::{run, summarise, FormScore, FormSummary, LabArgs, FORMS};
