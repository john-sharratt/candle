//! The groups the sections entering at a decode step bring
//! (`docs/placed_section_layout.md` §3.5c): for each, the other sections of
//! its part of its file under the range's group cap, as its record names them
//! ([`FileRecord::group_of`]), each not placed and held by this process.

use std::collections::{HashMap, HashSet};

use super::projection_assembler::held_sections;
use crate::files::scope::{Candidate, RangeScope};
use crate::files::{FileRecord, SectionKey};
use crate::substrate::Substrate;

/// The group each of `entering` brings into `scope`, by the entering
/// section's key; one bringing nothing is left out.
pub(super) fn entering_groups(
    read: &Substrate,
    scope: &RangeScope,
    entering: impl Iterator<Item = SectionKey>,
) -> HashMap<SectionKey, Vec<Candidate>> {
    if scope.group_cap == 0 {
        return HashMap::new();
    }
    let mut members: Vec<(SectionKey, Vec<SectionKey>)> = Vec::new();
    for key in entering {
        let Some((record, i)) = read.file_section(key) else {
            continue;
        };
        let others = group_keys(&record, i, scope);
        if !others.is_empty() {
            members.push((key, others));
        }
    }
    if members.is_empty() {
        return HashMap::new();
    }
    let wanted: HashSet<SectionKey> = members
        .iter()
        .flat_map(|(_, m)| m.iter().copied())
        .collect();
    let held = held_sections(read, &wanted);
    members
        .into_iter()
        .map(|(key, others)| {
            let group: Vec<Candidate> = others
                .iter()
                .filter_map(|k| {
                    held.get(k).map(|h| Candidate {
                        key: *k,
                        tokens: h.tokens,
                        file: h.file,
                        first: h.lines.first,
                        head: h.head,
                    })
                })
                .collect();
            (key, group)
        })
        .filter(|(_, group)| !group.is_empty())
        .collect()
}

/// The keys of the sections section `i` of `record` brings under `scope`'s
/// group cap that `scope` does not place, in line order.
fn group_keys(record: &FileRecord, i: usize, scope: &RangeScope) -> Vec<SectionKey> {
    record
        .group_of(i, scope.group_cap)
        .into_iter()
        .filter(|&j| j != i)
        .map(|j| record.section_key(j))
        .filter(|k| !scope.holds(*k))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::names::chunk_name;
    use crate::files::{
        files_owner, ChunkRecord, FileUnit, LineSpan, MemberRef, SectionGroups, SectionRun,
    };
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::identity::RecordIdentity;
    use crate::persistence::streams::ContentAddress;

    /// A code file of four 100-token sections: head 0, an `impl` over 2-3.
    fn record() -> FileRecord {
        FileRecord {
            content_key: "v1:candle/a.rs@b".into(),
            path: "candle/a.rs".into(),
            blob: "b".into(),
            unit: FileUnit::File,
            lines: 400,
            lang: "rs".into(),
            branches: vec![],
            chunks: (0..4u32)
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
                        tokens: 100,
                    },
                })
                .collect(),
            sealed_by: 0,
            groups: Some(SectionGroups {
                head: true,
                runs: vec![SectionRun { first: 2, last: 3 }],
            }),
            headers: None,
        }
    }

    /// **An entering section brings the held sections of its group the range
    /// does not place**: section 3 brings the head 0 and section 2; with 2
    /// placed, the head alone; with no group cap, nothing; a section whose
    /// member is not held here is not brought.
    #[test]
    fn an_entering_section_brings_its_held_group() {
        let mut sub = Substrate::new();
        let r = record();
        sub.apply_custom_object(r.to_object(), RecordIdentity::NONE);
        for i in [0usize, 2, 3] {
            let id = sub.allocate_owned_section().unwrap();
            sub.register_owned_section(
                files_owner(),
                &chunk_name(&r.path, &r.blob, r.chunks[i].lines),
                id,
            );
        }
        let mut scope = RangeScope::new(10_000);
        scope.group_cap = 1_000;
        let groups = entering_groups(&sub, &scope, [r.section_key(3)].into_iter());
        let brought: Vec<(SectionKey, bool)> = groups[&r.section_key(3)]
            .iter()
            .map(|c| (c.key, c.head))
            .collect();
        assert_eq!(
            brought,
            vec![(r.section_key(0), true), (r.section_key(2), false)]
        );
        scope.enter(groups[&r.section_key(3)][1], false);
        let groups = entering_groups(&sub, &scope, [r.section_key(3)].into_iter());
        assert_eq!(groups[&r.section_key(3)].len(), 1);
        // Section 1 is in no run: it brings the head alone.
        let groups = entering_groups(&sub, &scope, [r.section_key(1)].into_iter());
        assert_eq!(groups[&r.section_key(1)][0].key, r.section_key(0));
        scope.group_cap = 0;
        assert!(entering_groups(&sub, &scope, [r.section_key(3)].into_iter()).is_empty());
    }

    /// **A group whose members are not held brings nothing.**
    #[test]
    fn a_group_not_held_brings_nothing() {
        let mut sub = Substrate::new();
        let r = record();
        sub.apply_custom_object(r.to_object(), RecordIdentity::NONE);
        let mut scope = RangeScope::new(10_000);
        scope.group_cap = 1_000;
        assert!(entering_groups(&sub, &scope, [r.section_key(3)].into_iter()).is_empty());
    }
}
