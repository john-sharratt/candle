//! What a tool's read of a knowledge-base file places
//! (`docs/calibration_experience.md` §2): a calibration run answers a
//! `file_read` of a file the knowledge base holds by placing its sections
//! rather than writing its text into the dialogue. A read of lines places the
//! sections those lines fall in; any other read of the file, every section.

use std::borrow::Borrow;

use super::chosen::{holding_kind, working_set_kinds, ChosenSection};
use crate::files::{FileRecord, LineSpan};
use crate::projection::{Conversation, GroupId, Schema};

/// Whether `span` holds any of lines `first..=last`.
fn overlaps(span: LineSpan, first: u32, last: u32) -> bool {
    span.first <= last && first <= span.last
}

/// `record`'s sections a read of `lines` (`first..=last`, or the whole file)
/// places, in line order, each with the file and `kind`.
pub fn sections_read(
    record: &FileRecord,
    kind: GroupId,
    lines: Option<(u32, u32)>,
) -> Vec<ChosenSection> {
    let file = record.key();
    record
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, c)| lines.is_none_or(|(first, last)| overlaps(c.lines, first, last)))
        .map(|(i, _)| (record.section_key(i), file, kind))
        .collect()
}

/// The record of `records` whose content key is `content_key`.
fn record_of<'a, R: Borrow<FileRecord>>(
    records: &'a [R],
    content_key: &str,
) -> Option<&'a FileRecord> {
    records
        .iter()
        .map(Borrow::borrow)
        .find(|r| r.content_key == content_key)
}

impl Conversation {
    /// The sections a read of the file under `content_key` places — of
    /// `lines` when the read names them — each with its file and the kind of
    /// `schema` that holds it; none for a file the knowledge base does not
    /// hold, or no kind holds.
    pub fn read_sections(
        &self,
        schema: &Schema,
        content_key: &str,
        lines: Option<(u32, u32)>,
    ) -> Vec<ChosenSection> {
        let kinds = working_set_kinds(schema);
        let records = self.files_records();
        let Some(record) = record_of(&records, content_key) else {
            return Vec::new();
        };
        match holding_kind(&kinds, record) {
            Some(kind) => sections_read(record, kind, lines),
            None => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::{ChunkRecord, FileUnit, MemberRef};
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::streams::ContentAddress;

    /// A record of three 10-line sections: lines 1–10, 11–20, 21–30.
    fn record() -> FileRecord {
        FileRecord {
            content_key: "v1:candle/a.rs@01".into(),
            path: "candle/a.rs".into(),
            blob: "01".into(),
            unit: FileUnit::File,
            lines: 30,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: (0..3)
                .map(|i| ChunkRecord {
                    lines: LineSpan {
                        first: i * 10 + 1,
                        last: i * 10 + 10,
                    },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash::ZERO,
                            section_hash: ContentHash::ZERO,
                        },
                        tokens: 100,
                    },
                })
                .collect(),
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// **A read of lines places the sections they fall in; any other read,
    /// every section** — a range straddling a boundary takes both sides.
    #[test]
    fn a_read_places_the_sections_its_lines_fall_in() {
        let r = record();
        let kind = GroupId::from_raw(3).unwrap();
        let keys = |lines| -> Vec<u64> {
            sections_read(&r, kind, lines)
                .iter()
                .map(|(s, _, _)| s.0)
                .collect()
        };
        let all: Vec<u64> = (0..3).map(|i| r.section_key(i).0).collect();
        assert_eq!(keys(None), all);
        assert_eq!(keys(Some((12, 14))), vec![all[1]]);
        assert_eq!(keys(Some((8, 22))), all);
        assert_eq!(keys(Some((30, 30))), vec![all[2]]);
        assert!(keys(Some((31, 40))).is_empty());
        assert_eq!(sections_read(&r, kind, None)[0].1, r.key());
        let held = [r];
        assert_eq!(record_of(&held, "v1:candle/a.rs@01"), Some(&held[0]));
        assert_eq!(record_of(&held, "v1:candle/b.rs@01"), None);
    }
}
