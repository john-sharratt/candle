//! The reading adapter (`docs/kv_reading_adapter.md`): a low-rank transform
//! per KV head of each attention layer, `v' = v + B·(A·v)`, applied to the V
//! of placed sections, fitted in closed form so that the V a sealed section
//! carries reads as the V the same tokens carry prefilled fresh; and the
//! fitted adapters the repository carries, installed per trunk.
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
//! - `fit`: ridge regression, its reduced rank, the LoRA pair, the held-out
//!   share it explains.
//! - `fitting`: the statistics of every head over a run's pairs, the fit of
//!   each, its report and the adapter file.
//! - `draw`: the seeded generator a run draws with.
//! - `bolt_on`: the adapter file, and the adapters the repository carries
//!   (`reading_adapters/<trunk>.safetensors`), installed by an engine of that
//!   trunk.
//!
//! [`Sequence`]: crate::Sequence

pub mod bolt_on;
pub mod draw;
pub mod fit;
pub mod fitting;
pub mod linalg;
pub mod pair;
pub mod rows;
pub mod sealed;
pub mod stats;

pub use bolt_on::{Fitted, ReadingAdapter};
pub use draw::Draw;
pub use fitting::{Fitting, Report};
pub use pair::ReadingPair;
pub use sealed::SealedSide;
