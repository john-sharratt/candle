//! **A transient section's index page is kept and never written.**
//!
//! A section held only while something reads it — a throwaway frame, a view spot
//! — is never restored from the log, so its page there is a record nobody
//! reads. In memory it is needed like any other: what borrows the section is
//! indexed by it.

use super::*;

#[test]
fn a_transient_sections_page_is_kept_in_memory_alone() {
    let (mut scheduler, _tx) = make_test_scheduler();
    let conversation = Conversation::new();
    let (kept, scratch) = (SectionId::new(2), SectionId::new(3));
    let (kept_stream, scratch_stream) = (StreamId(12), StreamId(13));
    conversation.mark_section_transient(scratch);

    for (section, stream) in [(kept, kept_stream), (scratch, scratch_stream)] {
        scheduler.keep_index_page(&conversation, section, stream, b"page".to_vec());
        assert!(scheduler
            .section_positional
            .get(stream, &conversation)
            .is_some());
    }

    let view = conversation.read();
    assert!(view.index_page_of(kept_stream).is_some());
    assert!(view.index_page_of(scratch_stream).is_none());
}
