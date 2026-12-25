//! Attentional provenance retrieval subsystem.
//!
//! Captures each token's version-2 signature from the R16 Q at the model's three
//! signed layers ([`sig_v2`], `docs/provenance_signature_v2.md`), and scores a
//! live decode window against a gallery of past turns' signatures on the GPU to
//! drive belief-based section and tool selection
//! (`docs/provenance_selection_v2.md`).
//!
//! # Pipeline
//!
//! ## Index side (automatic, per turn seal)
//!
//! At the seal the scheduler captures each real token's signature layer parts
//! on the device, assembles them with the token id into a [`SigRecord`], and
//! stores the turn's history on the substrate.
//!
//! ## Query side (continuous, in-decode)
//!
//! Each reprojection reads the live window's Q as int8 probe rows
//! ([`ProbeRows`]), scans them against the resident gallery
//! ([`GalleryArena`]), tallies the votes ([`tally`]), and updates the online
//! belief ([`belief_step`]) that drives selection.
//!
//! ## Knowledge base (a question's first reading)
//!
//! The files a question reads are chosen by three phases over the knowledge
//! base's sections ([`three_phase`]): the phase lock shortlists, reverse
//! attention cuts, and forward attention orders what the cut keeps into the
//! budget.

pub mod belief;
pub mod boundaries;
pub mod chunk_exclusion;
pub mod dedup_codes;
pub mod fusion;
pub mod gallery_arena;
pub mod gather;
pub mod hubness;
pub mod probe_q;
pub mod probe_windows;
pub mod raw_store;
pub mod selection;
pub mod sig_v2;
pub mod sig_window;
pub mod stored_codebook;
pub mod tally;
pub mod three_phase;
pub mod vote_law;

pub use belief::{ToolBelief, DEFAULT_LEAK_BETA};
pub use fusion::FusionMode;
pub use gallery_arena::GalleryArena;
pub use gather::{belief_step, SlotBelief};
pub use probe_q::{ProbeBand, ProbeCapture};
pub use raw_store::extract_q_vector_r16;
pub use selection::{GroupBudget, SectionPolicy, SectionSelector};
pub use sig_v2::{
    active_params, decode_history_for_scoring, encode_history, set_active_params, ProbeRows,
    SigParams, SigRecord, SIG_LAYERS,
};
pub use sig_window::{CodesAt, SigHead, SigWindow, StoredCodes, StoredSig};
pub use tally::{gate, Vote};
pub use vote_law::VoteLaw;
