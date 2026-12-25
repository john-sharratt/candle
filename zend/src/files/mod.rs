//! The knowledge base's zend side (`docs/provenance_system_collection.md`):
//! what the daemon renders into it from the workspace.
//!
//! - [`crowded_reseal`] — the files sealed behind a crowded listing, retired
//!   so the ingest seals them again behind the listing as it now reads;
//! - [`headed`] — the header each section of a file is sealed under;
//! - [`ingest`] — a file cut, sealed as members and recorded;
//! - [`item_name`] — a carved item's scope as a header names it: a method by
//!   its type's name;
//! - [`layer_tree`] — `repo_map`'s and `code_reading`'s records by path, for
//!   the substrate inspector;
//! - [`lead`] — what a file is sealed behind: its repository's listing;
//! - [`listing`] — a folder as the knowledge base shows it;
//! - [`listing_shown`] — which lines a folder's listing shows: a crowded
//!   folder's crowded extension as one;
//! - [`member_sweep`] — the member streams no live record names, released
//!   after a pass;
//! - [`records`] — the file records in the substrate;
//! - [`replaced_members`] — the members a file's new seal replaced, released
//!   once its record is written;
//! - [`sealing_build`] — which build sealed a record, and whether this
//!   process yields to it;
//! - [`section_groups`] — the parts of a file spanning more than one
//!   section, which promote together;
//! - [`section_header`] — the header a section opens on: its file, its lines,
//!   what it defines;
//! - [`section_scopes`] — the code items a section's text names;
//! - [`section_summary`] — what Zen writes of a section, for its header;
//! - [`sections`] — a file cut where `file_read` pages it, each section its
//!   read;
//! - [`seed`] — the seed every conversation opens on, rendered from the
//!   repositories' roots and installed into the schema at startup;
//! - [`tool_free`] — whether a seed document mentions calling a tool, which
//!   keeps it out of a turn with no tools;
//! - [`unit_sections`] — one unit's sealed sections, decoded, for the
//!   substrate inspector;
//! - [`workspace_map`] — the section ahead of the knowledge base that names
//!   each repository and its main files.

pub mod crowded_reseal;
pub mod headed;
pub mod ingest;
pub mod item_name;
pub mod layer_tree;
pub mod lead;
pub mod listing;
pub mod listing_shown;
pub mod member_sweep;
pub mod records;
pub mod replaced_members;
pub mod sealing_build;
pub mod section_groups;
pub mod section_header;
pub mod section_scopes;
pub mod section_summary;
pub mod sections;
pub mod seed;
pub mod tool_free;
pub mod unit_sections;
pub mod workspace_map;

/// The collection the knowledge base's files are placed through: filled per
/// projection from the corpus by the fill, never from a content folder.
pub const FILES_COLLECTION: &str = "files";
