//! The files sealed behind a crowded listing, found and retired so the ingest
//! seals them again behind the listing as it now reads
//! (`docs/provenance_system_collection.md` §12 D14).
//!
//! A file's members are sealed behind its repository's root listing and its
//! folder's (`files::lead`), but addressed without them, so a listing that
//! changes leaves the files it led as they were sealed. When crowded
//! extensions became one line each (`files::listing_shown`), the files of a
//! crowded folder stayed sealed behind the listing that named every one of
//! their siblings — ~45,000 tokens for `journals/imports/claude-ai/`. The
//! listing that now carries a summary line is exactly the one that was crowded,
//! so it names them: every file directly inside a folder whose listing shows
//! one, and every file of a repository whose root listing shows one.
//!
//! Retiring a file ends the persisted generation of each of its members'
//! streams — so the next seal prefills them rather than restoring them by
//! address — and its record, so the ingest's next pass seals it. Resident
//! copies keep serving until then
//! ([`Conversation::retire_section_generation`]).

use std::collections::HashSet;

use candle_conversation::files::{FileRecord, FileUnit};
use candle_conversation::persistence::content_hash::section_stream_id;
use candle_conversation::projection::Conversation;

use super::lead::listing_paths;
use super::records;
use crate::code_read::file_claim::claim;

/// Whether `line` of the listing of `folder` — repository-relative, ending in
/// `/`, empty for the repository's root — is a summary line as
/// `listing_shown::Shown` writes one: `{folder}*.{ext} {n} files`,
/// `{folder}*/ {n} folders` or `{folder}* {n} other files`.
pub fn is_summary_line(folder: &str, line: &str) -> bool {
    let Some(rest) = line.strip_prefix(folder).and_then(|r| r.strip_prefix('*')) else {
        return false;
    };
    let is_count = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    if let Some(count) = rest
        .strip_prefix("/ ")
        .and_then(|r| r.strip_suffix(" folders"))
    {
        return is_count(count);
    }
    if let Some(count) = rest
        .strip_prefix(' ')
        .and_then(|r| r.strip_suffix(" other files"))
    {
        return is_count(count);
    }
    let Some((extension, count)) = rest.strip_prefix('.').and_then(|r| r.split_once(' ')) else {
        return false;
    };
    let Some(count) = count.strip_suffix(" files") else {
        return false;
    };
    !extension.is_empty() && !extension.contains('/') && is_count(count)
}

/// Whether the folder listing at the workspace path `dir` (`journals/imports/
/// claude-ai/`), whose sealed sections read `texts`, shows a summary line.
pub fn listing_is_crowded(dir: &str, texts: &[String]) -> bool {
    let inner = dir.split_once('/').map_or("", |(_, rest)| rest);
    texts
        .iter()
        .flat_map(|t| t.lines())
        .any(|line| is_summary_line(inner, line))
}

/// Of `records`, the files a listing in `crowded` leads — their root's or
/// their own folder's — in the order given.
pub fn led_by_crowded<'a>(
    records: &'a [FileRecord],
    crowded: &HashSet<String>,
) -> Vec<&'a FileRecord> {
    records
        .iter()
        .filter(|r| r.unit == FileUnit::File)
        .filter(|r| listing_paths(&r.path).iter().any(|l| crowded.contains(l)))
        .collect()
}

/// What retiring a path for its seal again retired.
#[derive(Debug, Default)]
pub struct RetiredPath {
    /// Its file records, one per version the knowledge base held.
    pub records: Vec<FileRecord>,
    /// The member streams whose generations it ended, each once: two versions
    /// share the members of their common head.
    pub streams: usize,
}

/// Retire the file `path` for its seal again, `why` naming the reason: end the
/// persisted generations of every member's stream, then retire each record.
///
/// **While no pass seals it**: the path is claimed from the records read to
/// the last retired (`code_read::file_claim`), so what is retired is what
/// stands, and a seal that was under way is retired whole with its record.
pub fn retire_path(
    conversation: &Conversation,
    path: &str,
    why: &str,
) -> anyhow::Result<RetiredPath> {
    let _claim = claim(path);
    let mut retired = RetiredPath::default();
    for record in records::of_path(conversation, path)
        .into_iter()
        .filter(|r| r.unit == FileUnit::File)
    {
        for chunk in &record.chunks {
            let ended = conversation
                .retire_section_generation(section_stream_id(chunk.member.address), why)
                .map_err(|e| anyhow::anyhow!("retiring a member of {path}: {e}"))?;
            retired.streams += usize::from(ended > 0);
        }
        records::retire(conversation, &record)?;
        retired.records.push(record);
    }
    Ok(retired)
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::{ChunkRecord, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::{ContentAddress, StreamId};
    use std::thread;
    use std::time::Duration;

    use super::*;

    /// **A summary line is exactly one `listing_shown` writes for the
    /// folder**: a run of an extension's files, of its subfolders, or its
    /// other files — the folder, `*`, and a count.
    #[test]
    fn a_summary_line_is_one_listing_shown_writes() {
        assert!(is_summary_line(
            "imports/claude-ai/",
            "imports/claude-ai/*.md 1313 files"
        ));
        assert!(is_summary_line("", "*.md 98 files"));
        assert!(is_summary_line("f/", "f/*/ 120 folders"));
        assert!(is_summary_line("f/", "f/* 4 other files"));
        assert!(is_summary_line("", "* 30 other files"));
        assert!(!is_summary_line(
            "imports/claude-ai/",
            "imports/claude-ai/a.md 1167"
        ));
        assert!(!is_summary_line(
            "imports/claude-ai/",
            "imports/other/*.md 3 files"
        ));
        assert!(!is_summary_line("f/", "f/*. 3 files"));
        assert!(!is_summary_line("f/", "f/*.md files"));
        assert!(!is_summary_line("f/", "f/*.md 3x files"));
        assert!(!is_summary_line("f/", "f/*.a/b 3 files"));
        assert!(!is_summary_line("f/", "f/*/ folders"));
        assert!(!is_summary_line("f/", "f/* other files"));
        assert!(!is_summary_line("f/", "f/sub/"));
    }

    /// **A listing is crowded when a section of it shows a summary line**,
    /// read inside its fence; a listing of every child is not.
    #[test]
    fn a_listing_is_crowded_when_it_shows_a_run_line() {
        let crowded = "```text file=journals/imports/claude-ai/\n\
                       imports/claude-ai/README 40\nimports/claude-ai/*.md 1313 files\n```\n\n";
        let plain = "```text file=candle/zend/src/\nzend/src/api/\nzend/src/lib.rs 2459\n```\n\n";
        assert!(listing_is_crowded(
            "journals/imports/claude-ai/",
            &[crowded.to_string()]
        ));
        assert!(!listing_is_crowded(
            "candle/zend/src/",
            &[plain.to_string()]
        ));
        let root = "```text file=r/\nsrc/\n*.md 120 files\n```\n\n";
        assert!(listing_is_crowded("r/", &[root.to_string()]));
    }

    fn record(path: &str, unit: FileUnit) -> FileRecord {
        FileRecord {
            content_key: format!("v8:{path}@b"),
            path: path.into(),
            blob: "b".into(),
            unit,
            lines: 1,
            lang: String::new(),
            branches: vec!["main".into()],
            chunks: vec![ChunkRecord {
                lines: LineSpan { first: 1, last: 1 },
                member: MemberRef {
                    address: ContentAddress {
                        prefix_hash: ContentHash { lo: 1, hi: 0 },
                        section_hash: ContentHash { lo: 2, hi: 0 },
                    },
                    tokens: 9,
                },
            }],
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// **The files a crowded listing leads are the ones directly in its
    /// folder, or every file of its repository for a root**; a subfolder's
    /// files, other folders' and the listings themselves are not.
    #[test]
    fn a_crowded_listing_leads_its_folders_files_or_its_repositorys() {
        let records = vec![
            record("journals/imports/claude-ai/", FileUnit::Folder),
            record("journals/imports/claude-ai/a.md", FileUnit::File),
            record("journals/imports/claude-ai/sub/b.md", FileUnit::File),
            record("journals/imports/c.md", FileUnit::File),
            record("r/x.rs", FileUnit::File),
            record("r/deep/y.rs", FileUnit::File),
            record("candle/a.rs", FileUnit::File),
        ];
        let crowded: HashSet<String> = ["journals/imports/claude-ai/", "r/"]
            .into_iter()
            .map(String::from)
            .collect();
        let paths: Vec<&str> = led_by_crowded(&records, &crowded)
            .iter()
            .map(|r| r.path.as_str())
            .collect();
        assert_eq!(
            paths,
            ["journals/imports/claude-ai/a.md", "r/x.rs", "r/deep/y.rs"]
        );
    }

    /// Declare `record`'s one member, as its seal does.
    fn declare(conversation: &Conversation, record: &FileRecord) -> StreamId {
        conversation
            .declare_section_stream(record.chunks[0].member.address, "shared/files/a@b#1-1")
            .unwrap()
    }

    /// **Retiring a file retires every version's record and each member once**:
    /// two versions sharing their one member end it once, and leave no unnamed
    /// end behind for the second.
    #[test]
    fn retiring_a_file_retires_its_records_and_each_member_once() {
        let conversation = Conversation::new();
        let file = record("journals/imports/claude-ai/a.md", FileUnit::File);
        let other = FileRecord {
            content_key: "v8:journals/imports/claude-ai/a.md@c".into(),
            blob: "c".into(),
            ..file.clone()
        };
        let stream = declare(&conversation, &file);
        for r in [&file, &other] {
            records::put(&conversation, r).unwrap();
        }
        let retired = retire_path(&conversation, &file.path, "a test").unwrap();
        assert_eq!(retired.records, vec![file.clone(), other]);
        assert_eq!(retired.streams, 1);
        assert!(records::of_path(&conversation, &file.path).is_empty());
        let view = conversation.read();
        assert!(view.is_section_tombstoned(stream));
        assert_eq!(view.ended_unstamped_sections().count(), 0);
    }

    /// **A reseal waits out the seal under way and retires what it wrote**:
    /// begun while a pass holds the path, it finds the record the pass then
    /// writes, and leaves no live record over a member it ended.
    #[test]
    fn a_reseal_waits_out_a_seal_under_way() {
        let conversation = Conversation::new();
        let file = record("claim-test/reseal.md", FileUnit::File);
        let sealing = claim(&file.path);
        let resealing = thread::spawn({
            let (conversation, path) = (conversation.clone(), file.path.clone());
            move || retire_path(&conversation, &path, "a test").unwrap()
        });
        thread::sleep(Duration::from_millis(100));
        let stream = declare(&conversation, &file);
        records::put(&conversation, &file).unwrap();
        drop(sealing);

        let retired = resealing.join().unwrap();
        assert_eq!((retired.records.len(), retired.streams), (1, 1));
        assert!(records::of_path(&conversation, &file.path).is_empty());
        assert!(conversation.read().is_section_tombstoned(stream));
    }
}
