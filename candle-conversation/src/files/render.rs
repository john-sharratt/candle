//! The knowledge base's notation and the pieces the system prompt seals it as
//! (`docs/placed_section_layout.md` §3.5c).
//!
//! The knowledge base is `# Knowledge Base`, then each placed section of a
//! file: the parts a `file_read` of the section's range shows, byte for byte —
//! each in a fence that names its file, its part anchor and its lines, every
//! line behind its number in the part — without the read's closing line. A
//! folder's section is its listing, in a fence that names the folder. Each
//! section ends on a blank line, which parts it from whatever follows.
//!
//! A section is sealed on its own, so its tokens are its text's alone. Where
//! two sections meet is where their tokens could merge across the join: every
//! section therefore ends on its blank line's `\n\n` and opens on a fence's
//! backticks, which Qwen's vocabulary never merges (no token spans `\n\n` and
//! a backtick), and the knowledge base's title ends on a blank line too.

use super::chunk::Chunk;

/// The knowledge base's title, as [`knowledge_text`] opens with it.
pub const KNOWLEDGE_BASE: &str = "# Knowledge Base\n\n";

/// The piece that opens the knowledge base in the system prompt: the title,
/// after the blank line that parts it from the section before, which ends its
/// own line.
pub const FILES_OPEN: &str = "\n# Knowledge Base\n\n";

/// The blank line every section ends on.
pub const SECTION_END: &str = "\n";

/// A section of a file: `body` — its parts, whole lines, the last ending its
/// `\n` — and the blank line it ends on.
pub fn section_text(body: &str) -> String {
    debug_assert!(body.ends_with('\n'), "a section's body ends its line");
    format!("{body}{SECTION_END}")
}

/// `path` as a fence's `file=` value: quoted when it holds a space, so it
/// stays one attribute.
fn file_value(path: &str) -> String {
    match path.contains(' ') {
        true => format!("\"{path}\""),
        false => path.to_string(),
    }
}

/// The one section of the folder at `path`: its listing, every line ending
/// its `\n`, in a fence that names the folder.
pub fn listing_section(path: &str, listing: &str) -> String {
    let listing = if listing.is_empty() || listing.ends_with('\n') {
        listing.to_string()
    } else {
        format!("{listing}\n")
    };
    section_text(&format!(
        "```text file={}\n{listing}```\n",
        file_value(path)
    ))
}

/// A file as the knowledge base places it: its workspace path, and the
/// sections of it placed, each a [`Chunk`] whose text is the whole section.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RenderedFile {
    pub path: String,
    pub chunks: Vec<Chunk>,
}

/// The knowledge base: [`KNOWLEDGE_BASE`], then every placed section of
/// `files`, in order. No leading newline: [`assemble_pieces`] adds it.
pub fn knowledge_text(files: &[RenderedFile]) -> String {
    let sections: String = files
        .iter()
        .flat_map(|f| f.chunks.iter().map(|c| c.text.as_str()))
        .collect();
    format!("{KNOWLEDGE_BASE}{sections}")
}

/// The pieces the system prompt seals the knowledge base as: [`FILES_OPEN`],
/// then each placed section. Joined, they are `"\n" + knowledge_text(files)`.
pub fn assemble_pieces(files: &[RenderedFile]) -> Vec<String> {
    let mut out = vec![FILES_OPEN.to_string()];
    out.extend(
        files
            .iter()
            .flat_map(|f| f.chunks.iter().map(|c| c.text.clone())),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::key::LineSpan;

    fn chunk(first: u32, last: u32, text: &str) -> Chunk {
        Chunk {
            lines: LineSpan { first, last },
            text: text.to_string(),
        }
    }

    /// **A section is its parts and a blank line**: no heading, no marker.
    #[test]
    fn a_section_is_its_parts_and_a_blank_line() {
        assert_eq!(
            section_text("```rust file=r/a.rs part=Ab lines=1\n +1 x\n```\n"),
            "```rust file=r/a.rs part=Ab lines=1\n +1 x\n```\n\n"
        );
    }

    /// **A folder is one section, its listing in a fence naming it**, its
    /// last line given its `\n`, a path with a space quoted.
    #[test]
    fn a_folder_is_one_section_its_listing_fenced_and_named() {
        assert_eq!(
            listing_section("r/src/", "a.rs 12\nb/"),
            "```text file=r/src/\na.rs 12\nb/\n```\n\n"
        );
        assert_eq!(
            listing_section("r/My Docs/", "a.md 3\n"),
            "```text file=\"r/My Docs/\"\na.md 3\n```\n\n"
        );
    }

    /// **The pieces join to the knowledge text**, a newline ahead: the title,
    /// then every section of every file in order.
    #[test]
    fn the_pieces_join_to_the_knowledge_text() {
        let files = [
            RenderedFile {
                path: "r/a.rs".into(),
                chunks: vec![
                    chunk(1, 2, &section_text("one\n")),
                    chunk(3, 4, &section_text("two\n")),
                ],
            },
            RenderedFile {
                path: "r/b/".into(),
                chunks: vec![chunk(1, 1, &listing_section("r/b/", "c.rs 3\n"))],
            },
        ];
        let text = "# Knowledge Base\n\none\n\ntwo\n\n```text file=r/b/\nc.rs 3\n```\n\n";
        assert_eq!(knowledge_text(&files), text);
        assert_eq!(assemble_pieces(&files).concat(), format!("\n{text}"));
        assert_eq!(assemble_pieces(&files).len(), 4);
    }

    /// With no file placed, the knowledge base is its title alone.
    #[test]
    fn an_empty_knowledge_base_is_its_title() {
        assert_eq!(knowledge_text(&[]), "# Knowledge Base\n\n");
        assert_eq!(assemble_pieces(&[]), vec!["\n# Knowledge Base\n\n"]);
    }
}
