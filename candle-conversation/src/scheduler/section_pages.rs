//! Each sealed section's per-position model state, shared by every substrate
//! that holds the section.
//!
//! The index page a section's own prefill produced, kept so the next section
//! that borrows this one's chunks — or a projection that injects it — can be
//! handed the rows that go with them (`ManagedBatchedModel::push_positional_state`).
//! Empty for every model that carries no such state.
//!
//! **Keyed by the section's stream id, never its `SectionId`.** A `SectionId`
//! is its schema's own — allocated in order as the schema is built — so two
//! tenants sharing one engine each hold a section `7` that are different
//! sections. The stream id is the section's content address, so the same text
//! under the same prefix has one page whoever holds it, and two different
//! sections never share one. Each page records which substrates hold it, and
//! goes only when the last of them lets it go.
//!
//! **A page this process sealed is held; a restored section's stays in the
//! log** and is read through the index page cache when a slot borrows the
//! section. A knowledge base restores thousands of sections, of which a
//! conversation ever borrows a few, and a page somebody holds is a page that
//! cache cannot evict: held for every restored section, they took the whole
//! cache for good, and every turn's page was then read off the disk at every
//! projection. A section that has no page selects against a prefix it never
//! indexed, and says so.

use std::collections::HashMap;
use std::sync::Arc;

use crate::index_pages::StoredPages;
use crate::persistence::streams::StreamId;
use crate::projection::{Conversation, SubstrateRef};

/// Where a section's page is.
enum PageAt {
    /// Its bytes, as this process sealed them.
    Held(Arc<StoredPages>),
    /// The section's stream in the log of each substrate that holds it.
    Logged,
}

/// One section's page and the substrates holding it.
struct Held {
    page: PageAt,
    holders: Vec<SubstrateRef>,
}

impl Held {
    fn add_holder(&mut self, holder: &Conversation) {
        self.holders.retain(|h| !h.is_gone());
        if !self.holders.iter().any(|h| h.is(holder)) {
            self.holders.push(holder.substrate_ref());
        }
    }
}

/// Every sealed section's index page, by stream id.
#[derive(Default)]
pub(crate) struct SectionPages {
    pages: HashMap<StreamId, Held>,
}

impl SectionPages {
    /// `holder` holds the section at `stream`, whose page is `page`. A later
    /// page for the same stream replaces the earlier one: they index the same
    /// tokens under the same prefix.
    pub(crate) fn insert(
        &mut self,
        stream: StreamId,
        holder: &Conversation,
        page: Arc<StoredPages>,
    ) {
        let held = self.pages.entry(stream).or_insert_with(|| Held {
            page: PageAt::Logged,
            holders: Vec::new(),
        });
        held.page = PageAt::Held(page);
        held.add_holder(holder);
    }

    /// `holder` holds the section at `stream`, whose page its log keeps. A
    /// page already held for the stream stays: it indexes the same tokens
    /// under the same prefix.
    pub(crate) fn insert_logged(&mut self, stream: StreamId, holder: &Conversation) {
        self.pages
            .entry(stream)
            .or_insert_with(|| Held {
                page: PageAt::Logged,
                holders: Vec::new(),
            })
            .add_holder(holder);
    }

    /// The page for the section at `stream`, for a slot of `reader`, which
    /// holds the section: the bytes held, or `reader`'s own record of them,
    /// read through the index page cache ([`Conversation::read_index_page`]).
    /// A record that does not read is logged and is no page.
    pub(crate) fn get(&self, stream: StreamId, reader: &Conversation) -> Option<Arc<StoredPages>> {
        match &self.pages.get(&stream)?.page {
            PageAt::Held(page) => Some(Arc::clone(page)),
            PageAt::Logged => reader.read_index_page(stream).unwrap_or_else(|e| {
                tracing::warn!(
                    target: "candle_conversation::scheduler::section",
                    ?stream,
                    "a restored section's index page did not read ({e})"
                );
                None
            }),
        }
    }

    /// `holder` no longer holds the section at `stream`; its page goes when no
    /// substrate does.
    pub(crate) fn release(&mut self, stream: StreamId, holder: &Conversation) {
        let Some(held) = self.pages.get_mut(&stream) else {
            return;
        };
        held.holders.retain(|h| !h.is(holder) && !h.is_gone());
        if held.holders.is_empty() {
            self.pages.remove(&stream);
        }
    }

    /// `holder` has detached: it holds nothing any more.
    pub(crate) fn forget(&mut self, holder: &Conversation) {
        self.pages.retain(|_, held| {
            held.holders.retain(|h| !h.is(holder) && !h.is_gone());
            !held.holders.is_empty()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(byte: u8) -> Arc<StoredPages> {
        Arc::new(StoredPages::new(vec![byte; 4]))
    }

    fn stream(n: u64) -> StreamId {
        StreamId(n)
    }

    /// Two substrates holding one section share its page; it stays while
    /// either holds it, and goes with the last.
    #[test]
    fn a_page_shared_by_two_substrates_goes_with_the_last() {
        let (zend, npcd) = (Conversation::new(), Conversation::new());
        let mut pages = SectionPages::default();
        pages.insert(stream(1), &zend, page(1));
        pages.insert(stream(1), &npcd, page(1));
        assert_eq!(pages.pages.len(), 1);
        assert_eq!(pages.pages[&stream(1)].holders.len(), 2);

        pages.release(stream(1), &zend);
        assert!(pages.get(stream(1), &npcd).is_some(), "npcd still holds it");
        pages.release(stream(1), &npcd);
        assert!(pages.get(stream(1), &npcd).is_none());
    }

    /// **A restored section's page is its reader's record, and nobody holds
    /// it**: each `get` answers with the bytes the log has, and dropping them
    /// leaves no reference behind, so the index page cache may evict it. The
    /// entry goes with its holder as any other does.
    #[test]
    fn a_restored_sections_page_is_read_from_its_holders_log() {
        let conv = Conversation::new();
        conv.enqueue_index_page(stream(4), vec![9; 64]);
        conv.flush_writer();
        let mut pages = SectionPages::default();
        pages.insert_logged(stream(4), &conv);

        let read = pages.get(stream(4), &conv).expect("the record reads");
        assert_eq!(read.bytes(), &[9; 64]);
        assert!(matches!(pages.pages[&stream(4)].page, PageAt::Logged));

        pages.release(stream(4), &conv);
        assert!(pages.get(stream(4), &conv).is_none());
    }

    /// A restored section whose log names no page has none.
    #[test]
    fn a_logged_section_without_a_record_has_no_page() {
        let conv = Conversation::new();
        let mut pages = SectionPages::default();
        pages.insert_logged(stream(5), &conv);
        assert!(pages.get(stream(5), &conv).is_none());
    }

    /// A page sealed here answers for every holder, whichever came first: a
    /// second substrate restoring the section does not send its slots to the
    /// log, and a seal after a restore is the page from then on.
    #[test]
    fn a_held_page_stands_over_a_logged_one() {
        let (zend, npcd) = (Conversation::new(), Conversation::new());
        let mut pages = SectionPages::default();
        pages.insert(stream(6), &zend, page(6));
        pages.insert_logged(stream(6), &npcd);
        assert_eq!(pages.get(stream(6), &npcd).unwrap().bytes(), &[6; 4]);
        assert_eq!(pages.pages[&stream(6)].holders.len(), 2);

        pages.insert_logged(stream(7), &npcd);
        pages.insert(stream(7), &zend, page(7));
        assert_eq!(pages.get(stream(7), &npcd).unwrap().bytes(), &[7; 4]);
    }

    /// A detach lets go of everything its substrate held, and nothing another
    /// substrate holds.
    #[test]
    fn a_detach_forgets_only_its_own() {
        let (zend, npcd) = (Conversation::new(), Conversation::new());
        let mut pages = SectionPages::default();
        pages.insert(stream(1), &zend, page(1));
        pages.insert(stream(2), &npcd, page(2));
        pages.insert(stream(3), &zend, page(3));
        pages.insert(stream(3), &npcd, page(3));
        pages.forget(&npcd);
        assert!(pages.get(stream(1), &zend).is_some());
        assert!(pages.get(stream(2), &npcd).is_none());
        assert!(pages.get(stream(3), &zend).is_some(), "zend still holds it");
    }

    /// A substrate whose every handle has gone holds nothing.
    #[test]
    fn a_vanished_holder_holds_nothing() {
        let mut pages = SectionPages::default();
        let gone = Conversation::new();
        pages.insert(stream(1), &gone, page(1));
        drop(gone);
        let other = Conversation::new();
        pages.release(stream(1), &other);
        assert!(pages.get(stream(1), &other).is_none());
    }
}
