//! A folder as the knowledge base shows it (`docs/provenance_system_collection.md`
//! §4, §12 D14): the lines [`shown`] gives of its immediate children, one a
//! line, repository-relative — a folder ending in `/`, a file followed by a
//! space and its size in bytes, and in a crowded folder the files of a crowded
//! extension as one line (`files::listing_shown`).

use super::listing_shown::shown;

/// The listing of a folder whose children are `children` — `(path, bytes,
/// is_dir)`, repository-relative, as `Tree::children` gives them — in the
/// order given, every line ending its `\n`.
pub fn listing_text(children: &[(String, Option<usize>, bool)]) -> String {
    let mut out = String::new();
    for line in shown(children) {
        out.push_str(&line.text());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A folder's listing names each child repository-relative**, a folder
    /// with its `/`, a file with its size.
    #[test]
    fn a_folders_listing_names_each_entry_repository_relative_with_its_size() {
        let children = vec![
            ("zend/src/api".to_string(), None, true),
            ("zend/src/lib.rs".to_string(), Some(2459), false),
            ("zend/src/main.rs".to_string(), Some(88), false),
        ];
        assert_eq!(
            listing_text(&children),
            "zend/src/api/\nzend/src/lib.rs 2459\nzend/src/main.rs 88\n"
        );
        assert_eq!(listing_text(&[]), "");
    }

    /// **A crowded folder's listing shows a crowded extension as one line**:
    /// 1,313 imports are `imports/claude-ai/*.md 1313 files`.
    #[test]
    fn a_crowded_folders_listing_shows_its_crowded_extension_as_one_line() {
        let mut children = vec![("imports/claude-ai/README".to_string(), Some(40), false)];
        children
            .extend((0..1313).map(|i| (format!("imports/claude-ai/{i:04}.md"), Some(900), false)));
        assert_eq!(
            listing_text(&children),
            "imports/claude-ai/README 40\nimports/claude-ai/*.md 1313 files\n"
        );
    }
}
