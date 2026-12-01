//! Splitting a long design document into appendix documents.
//!
//! A document's movable units are its `## ` sections. A split leaves each
//! moved section's heading where it stood, under it one line linking its
//! appendix, `<stem>/<name>.md`, which holds the section whole after a line
//! linking back. Section numbers and headings are kept, so a reference by
//! number (`§3.5`) still finds its text. A moved section's relative links are
//! rebased one folder down. A split is refused unless putting each section
//! back in place of its link gives the document byte for byte, and every
//! rebased link undone gives each section as it was.
//!
//! `layout` finds the sections and writes the map; `split` builds, checks and
//! writes the appendices.

pub mod layout;
pub mod split;

use std::path::Path;

/// Whether `path` is a document this mode splits.
pub fn is_document(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("md")
}
