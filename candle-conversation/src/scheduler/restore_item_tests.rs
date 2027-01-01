//! Tests that a restore's index page is read where its item is made, on the
//! sender's thread, and that the scheduler is told only whether it reads.

use crate::persistence::streams::StreamId;
use crate::projection::{Conversation, SectionId};
use crate::scheduler::RestoreItem;
use crate::token_buffer::TokenBuffer;

/// **The item says whether the stream has a page that reads**, beside the
/// section, stream and tokens it was made with: for a page the substrate still
/// holds, and for one only the log has. A stream with no page is not indexed,
/// which the restore refuses for a model that keeps per-position state.
#[test]
fn a_restore_item_says_whether_its_stream_is_indexed() {
    let conv = Conversation::ephemeral();
    let paged = StreamId(0x5151);
    let page = vec![0xC3u8, 0x3C, 0x07, 0x00, 0xFF];
    conv.enqueue_index_page(paged, page);
    let section = SectionId::new(12);

    let item = RestoreItem::read(&conv, section, paged, TokenBuffer::from(vec![4, 5, 6]));
    assert_eq!(item.section_id, section);
    assert_eq!(item.stream_id, paged);
    assert_eq!(&item.tokens[..], &[4, 5, 6]);
    assert!(item.indexed);

    conv.flush_writer();
    let stored = conv
        .read()
        .index_page_of(paged)
        .and_then(|p| p.stored())
        .is_some();
    assert!(stored, "the page is in the log, not RAM");
    let item = RestoreItem::read(&conv, section, paged, TokenBuffer::from(vec![4, 5, 6]));
    assert!(item.indexed);

    let bare = RestoreItem::read(&conv, section, StreamId(0x5152), TokenBuffer::from(vec![1]));
    assert!(!bare.indexed);
}
