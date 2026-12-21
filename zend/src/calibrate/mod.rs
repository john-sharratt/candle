//! Calibrating the knowledge base's sections for provenance
//! (`docs/provenance_system_collection.md` §7.1, `docs/placed_section_layout.md`
//! §3.5d): each section writes the questions its content answers, and those
//! questions, asked behind the empty knowledge base, stand in the gallery for
//! it (`docs/provenance_scoped_signatures.md` §2.5).
//!
//! A section's own gallery windows are its content. A live probe is a
//! question. Scored against content, the question finds whatever shares its
//! words; against questions the content answers, it finds what answers it —
//! the lever the tool catalog measured at +10.6 points Top-1 when its
//! exemplars became questions (`docs/tool_selection_provenance_results.md`
//! §26.3).
//!
//! Each question is asked again, with thinking on, and what the model reasons
//! opens its calibration answer ([`thinking`]): a live probe is mostly the
//! model's thinking, and the question's thinking is the gallery's counterpart
//! to it.
//!
//! The files layer opts in with a `calibrate:` block ([`spec`]). Calibration
//! is the tools' resume filter applied to sections ([`plan`]): a pass finds
//! every sealed section without a calibration carrying its current marker and
//! calibrates it ([`run`]), so a section sealed again — a new version, a
//! changed prompt — is calibrated again.
//!
//! Behind it, once it has drained, the reading cascade is fitted over the
//! knowledge base it sealed ([`reading`]).

pub mod ask;
pub mod band;
pub mod count;
pub mod definitions;
pub mod draft_probe;
mod draft_sight;
pub mod experience;
pub mod failures;
pub mod framing;
pub mod grounding;
pub mod mark;
pub mod owed;
pub mod permits;
pub mod plan;
pub mod profile;
pub mod questions;
pub mod rank_wake;
pub mod reading;
pub mod retire_replies;
pub mod review;
pub mod run;
pub mod seal;
pub mod seal_grounding;
pub mod section_drafts;
pub mod sections;
pub mod spec;
pub mod stage;
pub mod thinking;
pub mod thinking_opener;
pub mod tuning;
pub mod wake;

pub use mark::mark_sealed;
pub(crate) use run::calibration_meta;
pub use run::{calibrate_layer, Frame, Layer, Report};
pub(crate) use seal::seal_calibration;
pub use spec::CalibrateSpec;
