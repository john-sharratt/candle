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
//! - `window`: the limited prefill's windows and the rows they give.
//! - `fidelity`: the share of the stored rows' error an arm leaves, by depth.
//! - `writes`: an arm's rows given to a fork of the sealed slot's capture.
//! - `collect`: a draw's rows read off the engine, and the passes' arms —
//!   each window's and the full pass's — run on it.

pub mod collect;
pub mod depth;
pub mod draw_rows;
pub mod fidelity;
pub mod learned;
pub mod window;
pub mod writes;

pub use collect::{draw_rows, full_arm, window_arm, PassArm};
pub use draw_rows::{relative_gap, DrawRows, PlacedRows, SectionRows};
pub use fidelity::Fidelity;
pub use learned::{choose_lambda, Form, LearnedFit, LearnedMap};
pub use window::{splice, window_tokens, Window};
pub use writes::{arm_capture, arm_writes};
