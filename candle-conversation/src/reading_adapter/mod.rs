//! Placed sections read against the same tokens prefilled fresh
//! (`docs/kv_reading_adapter.md`, `docs/kv_placed_unmask.md`): the pairs a
//! run draws, the linear map of what attention reads from them fitted in
//! closed form, the measures in attention space, and the class offsets the
//! attention kernels' class bias reads.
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
//! - `class`: a placed token's class from its place.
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
//!   each, and its report.
//! - `draw`: the seeded generator a run draws with.
//! - `class_correct`: sealed rows read less their classes' fitted mean
//!   displacements, for a decode.
//! - `offset`: the offset decode — each corrected section's shared
//!   displacement taken out of its sealed K or V, or its fresh rows given.
//! - `attention`: a pair measured as the reader's queries see it — score
//!   moves and attention mass, sealed against fresh.
//! - `runoff`: the first KV layer's K read by a learned matmul or a limited
//!   prefill, scored against a fresh prefill's and decoded.
//! - `arm`: what a reading slot's placed sections are given at read, chosen
//!   at run time.
//!
//! [`Sequence`]: crate::Sequence

pub mod arm;
pub mod attention;
pub mod breakdown;
pub mod breakdown_report;
pub mod class;
pub mod class_correct;
pub mod draw;
pub mod fit;
pub mod fitting;
pub mod linalg;
pub mod normal_eq;
pub mod offset;
pub mod pair;
pub mod rows;
pub mod runoff;
pub mod sealed;
pub mod stats;

/// The class offsets as a model is handed them (`attention::ClassOffsets::host`).
pub use candle_transformers::models::reading_adapter::OffsetsHost;
pub use draw::Draw;
pub use fitting::{Fitting, Report};
pub use pair::ReadingPair;
pub use sealed::SealedSide;
