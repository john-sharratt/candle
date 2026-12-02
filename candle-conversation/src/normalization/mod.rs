//! Provenance score normalization: each probe's scores read against the other
//! candidates' scores on the same probe.
//!
//! Raw provenance scores are not comparable across candidates — a generic
//! "stopword" cluster (the repo root, whose listing names every crate) scores
//! high against almost any probe, drowning a specific target that is the genuine
//! best *relative* match. Every competition reads its candidates as robust
//! z-scores among themselves on the probe at hand, puts the z on the band where
//! 1000 is "1 in 100", and cuts the competition to a bounded pool
//! ([`robust_z`], `docs/provenance_selection_v2.md` §4.5). Nothing is learned
//! from traffic, so a candidate reads the same on its first probe as on its
//! thousandth.
//!
//! The module is deliberately std-only: it knows nothing about the schema,
//! substrate, or provenance types; everything here is `f32` arithmetic over a
//! competition's scores, so it unit-tests in isolation.

mod robust_z;

pub use robust_z::{band_of_z, path_kind, pool_of, pooled_band, robust_band, Pool, MIN_SAMPLE};

/// Which region of a turn a signature window covers.
///
/// A turn is `user question → <think>…</think> → assistant answer`, and those
/// regions do not carry the same retrieval signal. Measured for tool routing
/// (`docs/tool_selection_provenance_results.md` §20.3): routing on `user`
/// scores 65.6 and on `think+resp` 21.5 — "the task description is what maps
/// to the tool definition, while by the time the model is emitting the
/// `<tool_call>` JSON it has committed".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// The user's message — the question being asked.
    User,
    /// The `<think>…</think>` reasoning block.
    Thinking,
    /// The assistant's answer body, including any emitted tool call.
    Response,
}
