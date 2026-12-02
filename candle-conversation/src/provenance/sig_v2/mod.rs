//! Version-2 provenance signatures: 256 bytes a token over three unfolded
//! layers — a token scale, a scale a head, 128 shared level bits a layer and
//! every head's signs — and the readings taken from them
//! (`docs/provenance_signature_v2.md`, `docs/provenance_selection_v2.md`).
//!
//! - [`params`]: a model's signed layers, dim order and level groups.
//! - [`models`]: each model's parameters, and the approximation for others.
//! - [`derive`]: a layer's order and massive dims from captured Q.
//! - [`scale`]: the scale bytes.
//! - [`record`]: the 256-byte record and a stamped history.
//! - [`capture`]: a token's record from its Q, the capture kernel's reference.
//! - [`gpu_capture`]: the capture kernel's launcher.
//! - [`gpu_probe`]: the probe rows kernel's launcher, Q or K in place.
//! - [`probe`]: a probe token's int8 rows, live or stored.
//! - [`dot`]: the scan's readings, its kernels' reference.
//! - [`scan_ref`]: the scan's per-case statistics, the scan kernel's reference.
//! - [`locks_ref`]: phase locks, the lock kernels' reference.

pub mod capture;
pub mod derive;
pub mod dot;
pub mod gpu_capture;
pub mod gpu_probe;
pub mod locks_ref;
pub mod models;
pub mod params;
pub mod probe;
pub mod record;
pub mod scale;
pub mod scan_ref;

#[cfg(test)]
mod gpu_scan_tests;

pub use capture::sign_token;
pub use params::{GroupLayout, SigParams, LEVEL_GROUPS, SIG_LAYERS};
pub use probe::{live_rows, stored_rows, ProbeRows};
pub use record::{decode_history, encode_history, HistoryError, SigRecord, SIG_BYTES};
