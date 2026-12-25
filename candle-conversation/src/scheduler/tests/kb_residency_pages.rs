//! **A section kept resident beside the range is one the shadow scan can
//! rate, and its page has a price.**
//!
//! A section is sealed as one bare index page, where a turn's payload frames a
//! page per record. A resident section whose page is not read has no rows to be
//! rated by, so it can never enter the range while a turn decodes. These run
//! the scheduler's own residency and pricing on the CPU double.

use super::*;
use crate::files::names::chunk_name;
use crate::files::scope::RangeScope;
use crate::files::{files_owner, ChunkRecord, FileRecord, FileUnit, LineSpan, MemberRef};
use crate::persistence::content_hash::ContentHash;
use crate::persistence::identity::RecordIdentity;
use crate::persistence::streams::ContentAddress;
use crate::projection::GroupId;

/// The one section of a file of 40 lines, 40 tokens.
fn record() -> FileRecord {
    FileRecord {
        content_key: "v1:candle/a.rs@b".into(),
        path: "candle/a.rs".into(),
        blob: "b".into(),
        unit: FileUnit::File,
        lines: 40,
        lang: "rs".into(),
        branches: vec![],
        chunks: vec![ChunkRecord {
            lines: LineSpan { first: 1, last: 40 },
            member: MemberRef {
                address: ContentAddress {
                    prefix_hash: ContentHash::ZERO,
                    section_hash: ContentHash::ZERO,
                },
                tokens: 40,
            },
        }],
        sealed_by: 0,
        groups: None,
        headers: None,
    }
}

/// A conversation holding [`record`]'s section at `stream`, a member of
/// `target`'s files set and out of its empty range; the section's id.
fn holding(target: TimelineId, stream: StreamId) -> (Conversation, SectionId) {
    let r = record();
    let conversation = Conversation::new();
    let id = conversation.update(|s| {
        s.apply_custom_object(r.to_object(), RecordIdentity::NONE);
        let id = s.allocate_owned_section().expect("a section id");
        let name = chunk_name(&r.path, &r.blob, r.chunks[0].lines);
        s.register_owned_section(files_owner(), &name, id);
        s.restore_section(
            id,
            stream,
            40,
            Vec::new(),
            Vec::new(),
            Arc::new(vec![0; 40]),
        );
        let kind = GroupId::from_raw(1).expect("a kind");
        s.files_choose(target, &[(r.section_key(0), r.key(), kind)]);
        s.files_scope(target, RangeScope::new(1_000));
        id
    });
    (conversation, id)
}

#[test]
fn a_resident_sections_page_is_pooled_whole_under_its_placed_key() {
    let (mut scheduler, _tx, _probe) = make_test_scheduler_recurrent();
    let (target, stream) = (TimelineId::from_raw(41).unwrap(), StreamId(21));
    let (conversation, id) = holding(target, stream);
    let page = [TOY_PAGE, b"-a section"].concat();
    let stored = Arc::new(StoredPages::new(page.clone()));
    scheduler
        .section_positional
        .insert(stream, &conversation, stored);
    let slot = create_scratch_slot(&mut scheduler, &conversation);
    scheduler.slot_projection_state.entry(slot).or_default();

    let keep = scheduler.refresh_kb_residency(slot, &conversation, target);

    let key = PieceKey::of(&page);
    assert_eq!(keep, vec![key], "the pool keeps the section's page");
    let resident = &scheduler.slot_projection_state[&slot].kb_resident;
    assert_eq!(resident.len(), 1);
    assert_eq!(resident[0].id, id);
    assert_eq!(resident[0].tokens, 40);
    assert_eq!(resident[0].page, Some(key));
}

/// The double prices a page at its length.
#[test]
fn a_sections_page_is_priced_whole() {
    let (mut scheduler, _tx, _probe) = make_test_scheduler_recurrent();
    let (target, stream) = (TimelineId::from_raw(42).unwrap(), StreamId(22));
    let (conversation, id) = holding(target, stream);
    assert_eq!(scheduler.projection_lift(&conversation, &[id], &[]), 0);
    let page = [TOY_PAGE, b"-a section"].concat();
    let bytes = page.len() as u64;
    scheduler
        .section_positional
        .insert(stream, &conversation, Arc::new(StoredPages::new(page)));
    assert_eq!(scheduler.projection_lift(&conversation, &[id], &[]), bytes);
}
