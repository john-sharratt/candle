//! Experience as proposals (`docs/calibration_experience.md` §4): the records
//! calibration runs and live conversations keep, folded into a table from
//! where a reasoning stood to what it went on to use, and looked up at each
//! reprojection by where the slot's reasoning stands now.
//!
//! - [`reading`]: where a slot's reasoning stands — the sections it reads
//!   hardest.
//! - [`table`]: the table and its lookup.
//! - [`fold`]: the records folded in, a snapshot published per fold.
//! - [`cases`]: the stored reasoning windows as cases of the production scan.
//! - [`by_signature`]: a live reasoning window matched against them.

pub mod by_signature;
pub mod cases;
pub mod fold;
pub mod reading;
pub mod table;

pub use by_signature::BySignature;
pub use cases::{RecordCases, MATCHES};
pub use fold::Folded;
pub use reading::{reading_of, weighted_reading, READING};
pub use table::{ExperienceTable, Target, PROPOSED};
