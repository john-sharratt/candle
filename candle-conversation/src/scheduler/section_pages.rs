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
//! projection. **Once its generation ends the page is held too**: the log no
//! longer names it, and the copies still placed go on serving
//! ([`LoggedPage`]). A section that has no page selects against a prefix it
//! never indexed, and says so.

use std::collections::HashMap;
use std::sync::Arc;

use crate::index_pages::StoredPages;
use crate::persistence::streams::StreamId;
use crate::projection::{Conversation, LoggedPage, SubstrateRef};

/// A substrate holding a section, with the page its log keeps if the section
/// was restored from it.
struct Holder {
    substrate: SubstrateRef,
    logged: Option<Arc<LoggedPage>>,
}

/// One section's page, as this process sealed it, and the substrates holding
/// the section.
#[derive(Default)]
struct Held {
    sealed: Option<Arc<StoredPages>>,
    holders: Vec<Holder>,
}

impl Held {
    fn add_holder(&mut self, holder: &Conversation, logged: Option<Arc<LoggedPage>>) {
        self.holders.retain(|h| !h.substrate.is_gone());
        match self.holders.iter_mut().find(|h| h.substrate.is(holder)) {
            Some(held) => held.logged = logged.or(held.logged.take()),
            None => self.holders.push(Holder {
                substrate: holder.substrate_ref(),
                logged,
            }),
        }
    }

    /// The page in memory: sealed here, or held since a generation ended.
    fn in_memory(&self) -> Option<Arc<StoredPages>> {
        self.sealed
            .as_ref()
            .or_else(|| self.holders.iter().find_map(|h| h.logged.as_ref()?.held()))
            .map(Arc::clone)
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
        let held = self.pages.entry(stream).or_default();
        held.sealed = Some(page);
        held.add_holder(holder, None);
    }

    /// `holder` holds the section at `stream`, whose page its log keeps as
    /// `page` ([`Conversation::logged_page`]). A page already held for the
    /// stream stays: it indexes the same tokens under the same prefix.
    pub(crate) fn insert_logged(
        &mut self,
        stream: StreamId,
        holder: &Conversation,
        page: Arc<LoggedPage>,
    ) {
        self.pages
            .entry(stream)
            .or_default()
            .add_holder(holder, Some(page));
    }

    /// The page for the section at `stream`, for a slot of `reader`, which
    /// holds the section: the bytes held, or `reader`'s own record of them,
    /// read through the index page cache ([`Conversation::read_index_page`]).
    /// A record that does not read is logged and is no page.
    pub(crate) fn get(&self, stream: StreamId, reader: &Conversation) -> Option<Arc<StoredPages>> {
        let held = self.pages.get(&stream)?;
        if let Some(page) = held.in_memory() {
            return Some(page);
        }
        match reader.read_index_page(stream) {
            Ok(Some(page)) => Some(page),
            // The section's generation ended since the look above, and the page
            // was held before it did.
            Ok(None) => held.in_memory(),
            Err(e) => {
                let page = held.in_memory();
                if page.is_none() {
                    tracing::warn!(
                        target: "candle_conversation::scheduler::section",
                        ?stream,
                        "a restored section's index page did not read ({e})"
                    );
                }
                page
            }
        }
    }

    /// `holder` no longer holds the section at `stream`; its page goes when no
    /// substrate does.
    pub(crate) fn release(&mut self, stream: StreamId, holder: &Conversation) {
        let Some(held) = self.pages.get_mut(&stream) else {
            return;
        };
        held.holders
            .retain(|h| !h.substrate.is(holder) && !h.substrate.is_gone());
        if held.holders.is_empty() {
            self.pages.remove(&stream);
        }
    }

    /// `holder` has detached: it holds nothing any more.
    pub(crate) fn forget(&mut self, holder: &Conversation) {
        self.pages.retain(|_, held| {
            held.holders
                .retain(|h| !h.substrate.is(holder) && !h.substrate.is_gone());
            !held.holders.is_empty()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::streams::ContentAddress;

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
        pages.insert_logged(stream(4), &conv, conv.logged_page(stream(4)));

        let read = pages.get(stream(4), &conv).expect("the record reads");
        assert_eq!(read.bytes(), &[9; 64]);
        assert!(pages.pages[&stream(4)].in_memory().is_none());

        pages.release(stream(4), &conv);
        assert!(pages.get(stream(4), &conv).is_none());
    }

    /// **A restored section whose generation has ended is borrowed with its
    /// page**, though the log names it no more: a resident copy serves until
    /// the last conversation reading it is done. The page goes with the entry.
    #[test]
    fn a_retired_restored_section_keeps_its_page() {
        let conv = Conversation::new();
        let address = ContentAddress {
            prefix_hash: ContentHash { lo: 1, hi: 2 },
            section_hash: ContentHash { lo: 3, hi: 4 },
        };
        let restored = conv.declare_section_stream(address, "a file").unwrap();
        conv.enqueue_index_page(restored, vec![9; 64]);
        conv.flush_writer();
        let mut pages = SectionPages::default();
        pages.insert_logged(restored, &conv, conv.logged_page(restored));

        conv.retire_section_generation(restored, "test").unwrap();
        assert!(conv.read_index_page(restored).unwrap().is_none());
        let page = pages.get(restored, &conv).expect("the copy still serves");
        assert_eq!(page.bytes(), &[9; 64]);

        pages.release(restored, &conv);
        assert!(conv.logged_page(restored).held().is_none());
    }

    /// A restored section whose log names no page has none.
    #[test]
    fn a_logged_section_without_a_record_has_no_page() {
        let conv = Conversation::new();
        let mut pages = SectionPages::default();
        pages.insert_logged(stream(5), &conv, conv.logged_page(stream(5)));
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
        pages.insert_logged(stream(6), &npcd, npcd.logged_page(stream(6)));
        assert_eq!(pages.get(stream(6), &npcd).unwrap().bytes(), &[6; 4]);
        assert_eq!(pages.pages[&stream(6)].holders.len(), 2);

        pages.insert_logged(stream(7), &npcd, npcd.logged_page(stream(7)));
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
