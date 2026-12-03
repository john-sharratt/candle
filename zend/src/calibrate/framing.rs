//! How a section's draft is shown its section and asked about it.
//!
//! A file's section *k* is sealed behind its repository's and its folder's
//! listings (`files::lead`) and the file's sections before it
//! (`conversation/member_seal.rs`). Production's draft is shown section *k*
//! alone ([`Place::Alone`]), so its K/V is read without what it was computed
//! behind: a later section's draft writes about names its file never holds
//! four times in ten, a first section's twice in a thousand
//! (`docs/results/calibration_review_2026-12-04/`). The other placings give
//! the draft that context; the namings say which file and which lines.

use candle_conversation::files::{FileRecord, SectionKey};
use candle_conversation::projection::Conversation;
use serde::{Deserialize, Serialize};

use crate::files::lead::{listing_paths, version_for};
use crate::files::records;

/// What a draft of section *k* is shown, in order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    /// Section *k* alone.
    #[default]
    Alone,
    /// The file's sections 1…*k*.
    Through,
    /// The listings the file is sealed behind, then its sections 1…*k*: the
    /// context section *k*'s K/V was computed in.
    Led,
}

/// How a draft's prompts name the file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Naming {
    /// By its path inside its repository (`zend-vfs/src/runner.rs`).
    #[default]
    Repo,
    /// By its workspace path, as the knowledge base's heading spells it
    /// (`candle/zend-vfs/src/runner.rs`).
    Workspace,
}

/// How a draft is framed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Framing {
    #[serde(default)]
    pub place: Place,
    #[serde(default)]
    pub naming: Naming,
    /// Open the message by naming the section's lines, the last part shown.
    #[serde(default)]
    pub focus: bool,
}

impl Framing {
    /// How `subject` is spelled where a prompt names it.
    pub fn shown<'a>(&self, subject: &'a str) -> &'a str {
        match self.naming {
            Naming::Repo => crate::repo_path::split(subject).1,
            Naming::Workspace => subject,
        }
    }

    /// The line that opens the message under [`Framing::focus`]: section `i`
    /// of `record`'s lines, named as [`Self::shown`] spells the file.
    pub fn focus_line(&self, record: &FileRecord, i: usize) -> Option<String> {
        let lines = record.chunks.get(i)?.lines;
        self.focus.then(|| {
            format!(
                "Ask only about lines {}-{} of `{}`, the last part of it in the knowledge base \
                 above.\n\n",
                lines.first,
                lines.last,
                self.shown(&record.path)
            )
        })
    }
}

/// The sections a draft of `record`'s section `i` is pinned to under `place`,
/// in the order they are placed. A listing this process holds no record of
/// is left out, as the seal leaves it out of the lead.
pub fn pinned(
    conversation: &Conversation,
    record: &FileRecord,
    i: usize,
    place: Place,
) -> Vec<SectionKey> {
    let keys = record.section_keys();
    let through = keys.iter().take(i + 1).copied();
    match place {
        Place::Alone => keys.get(i).copied().into_iter().collect(),
        Place::Through => through.collect(),
        Place::Led => listing_paths(&record.path)
            .iter()
            .filter_map(|listing| {
                let versions = records::of_path(conversation, listing);
                version_for(&versions, &record.branches).map(FileRecord::section_keys)
            })
            .flatten()
            .chain(through)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;

    use super::*;

    fn record(path: &str, unit: FileUnit, spans: &[(u32, u32)]) -> FileRecord {
        FileRecord {
            content_key: format!("v8:{path}@b"),
            path: path.into(),
            blob: "b".into(),
            unit,
            lines: spans.last().map_or(0, |s| s.1),
            lang: String::new(),
            branches: vec!["main".into()],
            chunks: spans
                .iter()
                .map(|&(first, last)| ChunkRecord {
                    lines: LineSpan { first, last },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash { lo: 1, hi: 0 },
                            section_hash: ContentHash {
                                lo: first as u64,
                                hi: 0,
                            },
                        },
                        tokens: 10,
                    },
                })
                .collect(),
        }
    }

    /// **Production's naming is the repository path, the heading's the
    /// workspace path**; focus names the section's lines.
    #[test]
    fn a_framing_names_the_file_and_its_lines() {
        let file = record(
            "candle/zend-vfs/src/runner.rs",
            FileUnit::File,
            &[(1, 90), (91, 200)],
        );
        let production = Framing::default();
        assert_eq!(production.shown(&file.path), "zend-vfs/src/runner.rs");
        assert_eq!(production.focus_line(&file, 1), None);
        let heading = Framing {
            naming: Naming::Workspace,
            focus: true,
            ..Framing::default()
        };
        assert_eq!(heading.shown(&file.path), "candle/zend-vfs/src/runner.rs");
        assert_eq!(
            heading.focus_line(&file, 1).as_deref(),
            Some(
                "Ask only about lines 91-200 of `candle/zend-vfs/src/runner.rs`, the last part \
                 of it in the knowledge base above.\n\n"
            )
        );
        assert_eq!(heading.focus_line(&file, 2), None);
    }

    /// **Alone is the section, through its file up to it, led the listings
    /// held and then the file up to it**, in that order.
    #[test]
    fn each_placing_pins_its_sections_in_order() {
        let conversation = Conversation::new();
        let file = record("r/src/a.rs", FileUnit::File, &[(1, 10), (11, 20), (21, 30)]);
        let root = record("r/", FileUnit::Folder, &[(1, 4)]);
        let keys = file.section_keys();
        assert_eq!(pinned(&conversation, &file, 1, Place::Alone), vec![keys[1]]);
        assert_eq!(
            pinned(&conversation, &file, 1, Place::Through),
            vec![keys[0], keys[1]]
        );
        // Neither listing held: the file up to the section.
        assert_eq!(
            pinned(&conversation, &file, 1, Place::Led),
            vec![keys[0], keys[1]]
        );
        records::put(&conversation, &root).unwrap();
        assert_eq!(
            pinned(&conversation, &file, 1, Place::Led),
            vec![root.section_keys()[0], keys[0], keys[1]]
        );
    }
}
