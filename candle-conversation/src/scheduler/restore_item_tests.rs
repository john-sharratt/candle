//! Tests that a restore's index page is read where its item is made, on the
//! sender's thread, and handed to the scheduler whole.

use crate::persistence::streams::StreamId;
use crate::projection::{Conversation, SectionId};
use crate::scheduler::RestoreItem;
use crate::token_buffer::TokenBuffer;

/// **The item carries the stream's page as the substrate holds it**: the
/// bytes enqueued for stream 0x5151 come back on the item byte for byte,
/// beside the section, stream and tokens it was made with. A stream with no
/// page gives `None`, which the restore refuses for a model that keeps
/// per-position state.
#[test]
fn a_restore_item_carries_its_streams_index_page() {
    let conv = Conversation::ephemeral();
    let paged = StreamId(0x5151);
    let page = vec![0xC3u8, 0x3C, 0x07, 0x00, 0xFF];
    conv.enqueue_index_page(paged, page.clone());
    let section = SectionId::new(12);

    let item = RestoreItem::read(&conv, section, paged, TokenBuffer::from(vec![4, 5, 6]));
    assert_eq!(item.section_id, section);
    assert_eq!(item.stream_id, paged);
    assert_eq!(&item.tokens[..], &[4, 5, 6]);
    assert_eq!(item.page.map(|p| p.bytes().to_vec()), Some(page));

    let bare = RestoreItem::read(&conv, section, StreamId(0x5152), TokenBuffer::from(vec![1]));
    assert!(bare.page.is_none());
}
