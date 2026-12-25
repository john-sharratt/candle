//! The knowledge-base sections a slot's target holds, by the section each is
//! held as here: the placed ones the assembly declares as hit rounds, and the
//! ones that may enter, for residency (`docs/placed_section_layout.md` §3.4,
//! §3.5).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use crate::files::names::chunk_name;
use crate::files::{files_owner, FileKey, FileRecord, LineSpan, SectionKey};
use crate::projection::{ProjectionTarget, SectionId};
use crate::substrate::Substrate;

/// One section as this process holds it: its member, its tokens, and the
/// file and lines it is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct HeldSection {
    pub(in super::super) id: SectionId,
    pub(in super::super) tokens: usize,
    pub(in super::super) file: FileKey,
    pub(in super::super) lines: LineSpan,
    /// Whether it is its file's head ([`FileRecord::is_head`]).
    pub(in super::super) head: bool,
}

/// Each of `wanted` this process holds a member for, by its key.
pub(in super::super) fn held_sections(
    conv: &Substrate,
    wanted: &HashSet<SectionKey>,
) -> HashMap<SectionKey, HeldSection> {
    let mut out = HashMap::with_capacity(wanted.len());
    // Each wanted section's record as the substrate holds it: of several
    // holding it, the last in key order whose member this process holds.
    let held = |record: &FileRecord, i: usize| -> Option<SectionId> {
        let name = chunk_name(&record.path, &record.blob, record.chunks[i].lines);
        conv.owned_section_named(files_owner(), &name)
    };
    for &key in wanted {
        // The member the accepted holder names, found once.
        let found: Cell<Option<SectionId>> = Cell::new(None);
        let accepted = conv.file_section_where(key, |r, i| {
            found.set(held(r, i));
            found.get().is_some()
        });
        let (Some((record, i)), Some(id)) = (accepted, found.get()) else {
            continue;
        };
        let c = &record.chunks[i];
        out.insert(
            key,
            HeldSection {
                id,
                tokens: c.member.tokens as usize,
                file: record.key(),
                lines: c.lines,
                head: record.is_head(i),
            },
        );
    }
    out
}

/// Every section `target`'s files set holds in its range, by the section id
/// this process holds it as; empty for a slot with no target, no range, or
/// nothing placed.
pub(in super::super) fn kb_sections(
    conv: &Substrate,
    target: Option<ProjectionTarget>,
) -> HashMap<SectionId, SectionKey> {
    let Some(target) = target else {
        return HashMap::new();
    };
    let Some(scope) = conv
        .files_set_of(target.timeline)
        .and_then(|s| s.scope.as_ref())
    else {
        return HashMap::new();
    };
    let wanted: HashSet<SectionKey> = scope.sections().map(|e| e.key).collect();
    held_sections(conv, &wanted)
        .into_iter()
        .map(|(key, held)| (held.id, key))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::{ChunkRecord, FileUnit, MemberRef};
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::identity::RecordIdentity;
    use crate::persistence::streams::ContentAddress;

    fn record(path: &str, spans: usize) -> FileRecord {
        FileRecord {
            content_key: format!("v1:{path}@b"),
            path: path.into(),
            blob: "b".into(),
            unit: FileUnit::File,
            lines: spans as u32 * 100,
            lang: "rs".into(),
            branches: vec![],
            chunks: (0..spans as u32)
                .map(|c| ChunkRecord {
                    lines: LineSpan {
                        first: c * 100 + 1,
                        last: c * 100 + 100,
                    },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash::ZERO,
                            section_hash: ContentHash::ZERO,
                        },
                        tokens: 100 + c,
                    },
                })
                .collect(),
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// **A wanted section is held as its record and its member say**: the
    /// member's id, tokens, file and lines; a section whose member this
    /// process does not hold, or that no record holds, is left out.
    #[test]
    fn a_wanted_section_is_held_as_its_record_and_member_say() {
        let mut sub = Substrate::new();
        let (a, b) = (record("candle/a.rs", 2), record("candle/b.rs", 1));
        sub.apply_custom_object(a.to_object(), RecordIdentity::NONE);
        sub.apply_custom_object(b.to_object(), RecordIdentity::NONE);
        let id = sub.allocate_owned_section().unwrap();
        sub.register_owned_section(
            files_owner(),
            &chunk_name(&a.path, &a.blob, a.chunks[1].lines),
            id,
        );
        let wanted: HashSet<SectionKey> = [
            a.section_key(0),
            a.section_key(1),
            b.section_key(0),
            SectionKey(7),
        ]
        .into_iter()
        .collect();
        let held = held_sections(&sub, &wanted);
        assert_eq!(
            held,
            HashMap::from([(
                a.section_key(1),
                HeldSection {
                    id,
                    tokens: 101,
                    file: a.key(),
                    lines: a.chunks[1].lines,
                    head: false,
                }
            )])
        );
    }

    /// `cargo test --release -p candle-conversation --lib held_sections_bench
    /// -- --ignored --nocapture`: a residency refresh's 9,000 wanted sections
    /// of 9,000 files, every member held.
    #[test]
    #[ignore = "a timing, not a check"]
    fn held_sections_bench() {
        use std::time::Instant;
        let mut sub = Substrate::new();
        let mut wanted: HashSet<SectionKey> = HashSet::new();
        for i in 0..9_000 {
            let r = record(&format!("candle/crate{}/src/file{i}.rs", i % 40), 1);
            sub.apply_custom_object(r.to_object(), RecordIdentity::NONE);
            let id = sub.allocate_owned_section().unwrap();
            sub.register_owned_section(
                files_owner(),
                &chunk_name(&r.path, &r.blob, r.chunks[0].lines),
                id,
            );
            wanted.insert(r.section_key(0));
        }
        let t = Instant::now();
        for _ in 0..5 {
            assert_eq!(held_sections(&sub, &wanted).len(), 9_000);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / 5.0;
        println!("9000 wanted sections held: {ms:.2} ms");
    }
}
