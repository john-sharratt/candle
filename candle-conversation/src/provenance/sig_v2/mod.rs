//! Version-2 provenance signatures: 256 bytes a token over three unfolded
//! layers — a token scale, a scale a head, 128 shared level bits a layer and
//! every head's signs — and the readings taken from them
//! (`docs/provenance_signature_v2.md`, `docs/provenance_selection_v2.md`).
//!
//! - [`params`]: a model's signed layers, dim order and level groups.
//! - [`models`]: each model's parameters, and the approximation for others.
//! - [`active`]: this process's parameters, which the read paths check.
//! - [`derive`]: a layer's order and massive dims from captured Q.
//! - [`scale`]: the scale bytes.
//! - [`record`]: the 256-byte record and a stamped history.
//! - [`capture`]: a token's record from its Q, the capture kernel's reference.
//! - [`gpu_capture`]: the capture kernel's launcher.
//! - [`gpu_probe`]: the probe rows kernel's launcher, Q or K in place.
//! - [`probe`]: a probe token's int8 rows, live or stored.
//! - [`dot`]: the scan's readings, its kernels' reference.
//! - [`scan_ref`]: the scan's per-case statistics, the scan kernel's reference.
//! - [`locks_ref`]: the phase-lock filter, and a filtered map's features.
//! - [`lock_score`]: a section's phase-lock score, the fused lock kernel's
//!   reference.
//! - [`lock_runs`]: a section's maximal runs, kept whole for offline scoring.
//! - [`lock_weights`]: how common each question row's lock is, and its weight.
//! - [`token_match`]: a question's tokens found by id in a section's.
//! - [`fixtures`]: records, histories and probes from a fill or a seed, for
//!   tests and offline harnesses.

pub mod active;
pub mod capture;
pub mod derive;
pub mod dot;
pub mod fixtures;
pub mod gpu_capture;
pub mod gpu_probe;
pub mod lock_runs;
pub mod lock_score;
pub mod lock_weights;
pub mod locks_ref;
pub mod models;
pub mod params;
pub mod probe;
pub mod record;
pub mod scale;
pub mod scan_ref;
pub mod token_match;

#[cfg(test)]
mod gpu_scan_tests;

pub use active::{active_params, admits, decode_history_for_scoring, set_active_params};
pub use capture::sign_token;
pub use params::{GroupLayout, SigParams, LEVEL_GROUPS, SIG_LAYERS};
pub use probe::{live_rows, stored_probe, stored_rows, ProbeRows};
pub use record::{
    decode_history, decode_records, encode_history, history_len, history_stamp, HistoryError,
    SigRecord, HISTORY_HEADER, SIG_BYTES,
};
