//! The run-off of the first KV layer's corrections (`docs/kv_placed_unmask.md`
//! §11): what a slot's first KV layer reads instead of its placed sections'
//! stored K, short of the full pass of §10 — a learned matmul over what the
//! slot already holds, or a limited prefill of each section's first rows —
//! scored row by row against the full pass's K and decoded.
//!
//! - `depth`: where a row sits in its section, as buckets and bands.
//! - `draw_rows`: a draw's corrected sections, stored and fresh, with their
//!   place in the prompt and their stored context.
//! - `learned`: the learned matmul, fitted in closed form per head and band.
//! - `cascade`: the cascaded matmul — a low-rank bilinear map of a row and
//!   its section's context, the sections before it corrected first.
//! - `cascade_store`: a fitted cascade as the bytes a calibration stores.
//! - `cascade_train`: a cascade trained draw by draw, its ridge chosen on
//!   draws held apart.
//! - `window`: the limited prefill's windows and the rows they give.
//! - `fidelity`: the share of the stored rows' error an arm leaves, by depth.
//! - `writes`: an arm's rows given to a fork of the sealed slot's capture.
//! - `cache`: a draw's rows kept on disk, so a draw read once is fitted and
//!   scored again without the model.
//! - `collect`: a draw's rows read off its sealed slot and the engine, the
//!   pass of the whole prompt their reference, and each window's pass.

pub mod cache;
pub mod cascade;
pub mod cascade_store;
pub mod cascade_train;
pub mod collect;
pub mod depth;
pub mod draw_rows;
pub mod fidelity;
pub mod learned;
pub mod window;
pub mod writes;

pub use cascade::{
    choose_cascade_lambda, contexts, reference_contexts, CascadeBasis, CascadeConfig, CascadeFit,
    CascadeMap, Corrected, Reach, Source, StageRows, CASCADE_RANK,
};
pub use cascade_train::{CascadeTrainer, Trained};
pub use collect::{full_arm, sealed_rows, window_arm, PassArm, SealedRows, SectionAux};
pub use draw_rows::{relative_gap, DrawRows, PlacedRows, SectionRows};
pub use fidelity::Fidelity;
pub use learned::{choose_lambda, Form, LearnedFit, LearnedMap};
pub use window::{splice, window_tokens, Window};
pub use writes::{arm_capture, arm_writes};
