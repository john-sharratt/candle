//! The groups of the records written before ingest computed them
//! (`docs/placed_section_layout.md` §3.5c): each such file is read again at
//! the commit it was found on, its parts found from its units against the
//! sections its record names, and the record written back with them — its
//! members untouched, so nothing is sealed again.

use candle_conversation::files::LineSpan;

use super::*;
use crate::files::section_groups::section_groups;

/// The records that carry no groups and would use them — a file's of more
/// than one section — by content key.
pub fn ungrouped(engine: &ConversationEngine) -> HashMap<String, FileRecord> {
    records::all(&engine.conversation())
        .into_iter()
        .filter(needs_groups)
        .map(|r| (r.content_key.clone(), r))
        .collect()
}

/// Whether `record` carries no groups and would use them.
fn needs_groups(record: &FileRecord) -> bool {
    record.unit == FileUnit::File && record.groups.is_none() && record.chunks.len() > 1
}

/// Write the groups of each of `files` — a file and its record, which carries
/// none — read at its commit; how many records were written.
pub fn group_records(ctx: &RefreshContext<'_>, files: &[(FileJob, FileRecord)]) -> usize {
    if files.is_empty() {
        return 0;
    }
    let conversation = ctx.engine.conversation();
    let mut written = 0usize;
    for (job, record) in files {
        let Some(text) = text_of(ctx, job) else {
            continue;
        };
        let spans: Vec<LineSpan> = record.chunks.iter().map(|c| c.lines).collect();
        let mut grouped = record.clone();
        grouped.groups = Some(section_groups(&job.path, &text, &spans));
        match records::put(&conversation, &grouped) {
            Ok(()) => written += 1,
            Err(err) => tracing::warn!(
                target: "zend::code_read::ingest",
                file = %job.path,
                "writing a file's groups into its record failed: {err:#}",
            ),
        }
    }
    tracing::info!(
        target: "zend::code_read::ingest",
        files = files.len(),
        written,
        "wrote the groups of the records written before ingest computed them",
    );
    written
}

/// `job`'s text at the commit it was found on, or `None` when it cannot be
/// read there.
fn text_of(ctx: &RefreshContext<'_>, job: &FileJob) -> Option<String> {
    let tools = file_tools(&ctx.tool_ctx, job)?;
    let (repo, inner) = split(&job.path);
    let bytes = tools
        .files
        .repo(repo)
        .ok()?
        .read_bytes(inner)
        .ok()
        .flatten()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::{ChunkRecord, MemberRef, SectionGroups};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;

    use super::*;

    fn record(unit: FileUnit, sections: u32, groups: Option<SectionGroups>) -> FileRecord {
        let member = MemberRef {
            address: ContentAddress {
                prefix_hash: ContentHash::ZERO,
                section_hash: ContentHash::ZERO,
            },
            tokens: 10,
        };
        FileRecord {
            content_key: "v1:candle/a.md@ab".into(),
            path: "candle/a.md".into(),
            blob: "ab".into(),
            unit,
            lines: sections * 10,
            lang: "md".into(),
            branches: vec!["main".into()],
            chunks: (0..sections)
                .map(|i| ChunkRecord {
                    lines: LineSpan {
                        first: i * 10 + 1,
                        last: i * 10 + 10,
                    },
                    member,
                })
                .collect(),
            sealed_by: 0,
            groups,
            headers: None,
        }
    }

    /// **Only a file of several sections without groups is read again**: one
    /// section, a folder, or groups already written, and it is left.
    #[test]
    fn only_a_file_of_several_sections_without_groups_is_read_again() {
        assert!(needs_groups(&record(FileUnit::File, 2, None)));
        assert!(!needs_groups(&record(FileUnit::File, 1, None)));
        assert!(!needs_groups(&record(FileUnit::Folder, 2, None)));
        assert!(!needs_groups(&record(
            FileUnit::File,
            2,
            Some(SectionGroups::default())
        )));
    }
}
