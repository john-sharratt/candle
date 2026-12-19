//! The reading adapter's lab (`docs/kv_reading_adapter.md` §5.3): forms of the
//! adapter compared on captured pairs (`capture`), all fitted in closed form
//! on the same pairs and scored on the same held-out ones, so that the form
//! built into the attention kernels is the one the data supports.
//!
//! - `blocks`: the inputs a form may read — the token's V, a constant, its
//!   class, the class core, its section's context, random features of V —
//!   laid end to end as one feature row.
//! - `output`: a form's output reduced to its top directions.
//! - `run`: the splits, the two passes per KV layer, the forms, the scores,
//!   each form solved by the Gram of its full row (`super::normal_eq`).

pub mod blocks;
pub mod output;
pub mod run;

pub use run::{run, summarise, FormScore, FormSummary, LabArgs, FORMS};
