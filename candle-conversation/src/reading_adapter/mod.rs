//! The reading adapter (`docs/kv_reading_adapter.md`): a map per KV head of
//! each attention layer — the class core, whose argument is the class of the
//! token read — that corrects what attention reads from placed sections,
//! fitted in closed form so that the V a sealed section carries reads as the
//! V the same tokens carry prefilled fresh; kept in the substrate, one per
//! trunk.
//!
//! Nothing here knows a tenant. A tenant opens a projected [`Sequence`] the
//! way its own turns are projected; the rest is the model's and the
//! substrate's.
//!
//! - `sealed`: a projection's sealed side — its prompt laid out, the reader
//!   text prefilled over the placed sections, the slot described and held.
//! - `pair`: the fresh side of the same prompt, and the placed sections'
//!   chunks matched between the two slots.
//! - `rows`: the matched rows of one KV layer, per head.
//! - `stats`: one KV head's sufficient statistics, summed pair by pair.
//! - `linalg`: the Cholesky and Jacobi solves the fit needs, in `f64`.
//! - `normal_eq`: ridge regression on a feature row from its Gram
//!   statistics, for any subset of its columns.
//! - `fit`: ridge regression, its reduced rank, the LoRA pair, the held-out
//!   share it explains, and the gain that rescales it to a bucket.
//! - `breakdown`: where each placed token sits — offset, section ordinal,
//!   section kind — and the statistics split by it.
//! - `breakdown_report`: the held-out share by bucket under one shared map, a
//!   gain per bucket, and a map per bucket.
//! - `fitting`: the statistics of every head over a run's pairs, the fit of
//!   each, its report and the adapter file.
//! - `context`: what precedes each corrected section in the reading slot.
//! - `capture`: a pair's rows and context kept on disk, for the lab.
//! - `class_core`: the form the lab chose — classes, per-class statistics,
//!   their assembly and solve.
//! - `lab`: forms of the adapter compared on captured pairs.
//! - `draw`: the seeded generator a run draws with.
//! - `stored`: the fitted adapter as the substrate keeps it, one keyed object
//!   per trunk.
//! - `class_correct`: sealed rows read less their classes' fitted mean
//!   displacements, for a decode.
//! - `offset`: the offset decode — each corrected section's shared
//!   displacement taken out of its sealed K or V, or its fresh rows given.
//! - `attention`: a pair measured as the reader's queries see it — score
//!   moves and attention mass, sealed against fresh.
//!
//! [`Sequence`]: crate::Sequence

pub mod attention;
pub mod breakdown;
pub mod breakdown_report;
pub mod capture;
pub mod class_core;
pub mod class_correct;
pub mod context;
pub mod correct;
pub mod draw;
pub mod fit;
pub mod fitting;
pub mod lab;
pub mod linalg;
pub mod normal_eq;
pub mod offset;
pub mod pair;
pub mod rows;
pub mod sealed;
pub mod stats;
pub mod stored;

/// The adapter as a model is handed it ([`StoredAdapter::host`]).
pub use candle_transformers::models::reading_adapter::AdapterHost;
/// The class offsets as a model is handed them (`attention::ClassOffsets::host`).
pub use candle_transformers::models::reading_adapter::OffsetsHost;
pub use draw::Draw;
pub use fitting::{Fitting, Report};
pub use pair::ReadingPair;
pub use sealed::SealedSide;
pub use stored::{Fitted, StoredAdapter};
