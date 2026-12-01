//! Splitting an HTML page's inline scripts and styles into files it loads.
//!
//! A page's own code is its inline `<script>` and `<style>` elements. A split
//! leaves the page where it is and moves the elements a plan names into files
//! under `<stem>/`, each loaded by a tag where the element stood: a classic
//! script as a deferred `<script src>`, a module as a module `<script src>`, a
//! style as a stylesheet `<link>`. Every byte stays either in the page or in
//! one part, and a split is refused unless putting each element back in place
//! of its tag gives the page byte for byte.
//!
//! `layout` finds the elements and writes the map; `split` builds, checks and
//! writes the parts.

pub mod layout;
pub mod split;

use std::path::Path;

/// Whether `path` is a page this mode splits.
pub fn is_page(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("html")
}
