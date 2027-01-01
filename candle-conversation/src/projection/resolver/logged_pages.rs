//! The index pages restored sections leave in the log, held from the moment
//! their generation ends.
//!
//! A restored section's page is read when a slot borrows the section
//! (`scheduler::section_pages`). Ending the section's generation takes the page
//! out of the index at once, while the resident copies of the section go on
//! serving ([`Conversation::retire_section_generations`]): a file edited under
//! the conversations that read it. Borrowed after that, the K/V would go in
//! with no index over it. So **whoever ends a generation reads the page
//! first**, and the scheduler's entry holds it for as long as it holds the
//! section.

use std::sync::{Arc, OnceLock};

use crate::index_pages::StoredPages;
use crate::persistence::record::RecordType;
use crate::persistence::remote::Prepared;
use crate::persistence::streams::StreamId;
use crate::projection::Conversation;

/// A restored section's page: in the log, or held since its generation ended.
#[derive(Default)]
pub(crate) struct LoggedPage(OnceLock<Arc<StoredPages>>);

impl LoggedPage {
    /// The page, once the generation it belongs to has ended.
    pub(crate) fn held(&self) -> Option<&Arc<StoredPages>> {
        self.0.get()
    }
}

impl Conversation {
    /// The page this substrate's log keeps for the section at `stream`. It is
    /// held when a generation of the section ends, if what this returns is
    /// still held then. Asked for before a restore looks for the section's K/V,
    /// no end of a generation falls between the two.
    pub(crate) fn logged_page(&self, stream: StreamId) -> Arc<LoggedPage> {
        self.logged_pages.get_or_name(stream)
    }

    /// Hold the page of the section at `stream`, a generation of which is about
    /// to end, if a restored copy of the section is registered here. The bytes
    /// are the holder's own, no block of the index page cache.
    pub(super) fn hold_logged_page(&self, stream: StreamId) {
        let Some(page) = self.logged_pages.get(&stream) else {
            return;
        };
        if page.held().is_some() {
            return;
        }
        match self.read_index_page(stream) {
            Ok(Some(read)) => {
                let _ = page
                    .0
                    .set(Arc::new(StoredPages::new(read.bytes().to_vec())));
            }
            Ok(None) => {}
            Err(e) => tracing::warn!(
                target: "candle_conversation::scheduler::section",
                ?stream,
                "a retired section's index page did not read ({e}); copies of it \
                 borrowed from here on are not indexed"
            ),
        }
    }

    /// [`Self::hold_logged_page`] of every section a batch from another member
    /// ends a generation of.
    pub(super) fn hold_pages_ended_by(&self, batch: &[Prepared]) {
        for (incoming, _) in batch.iter().flatten() {
            if incoming.header.record_type == RecordType::SectionTombstone {
                self.hold_logged_page(StreamId(incoming.header.stream_id));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::streams::ContentAddress;
    use crate::persistence::SubstratePersistence;
    use crate::substrate::Substrate;

    fn open(dir: &TempDir) -> Conversation {
        let mut substrate = Substrate::new();
        let sp = SubstratePersistence::open_in_with_substrate(dir.path(), &mut substrate).unwrap();
        Conversation::from_parts(substrate, sp)
    }

    /// A section declared with an index page in `conv`'s log.
    fn section(conv: &Conversation) -> StreamId {
        let address = ContentAddress {
            prefix_hash: ContentHash { lo: 0x31, hi: 0x32 },
            section_hash: ContentHash { lo: 0x33, hi: 0x34 },
        };
        let stream = conv.declare_section_stream(address, "a file").unwrap();
        conv.enqueue_index_page(stream, vec![9; 64]);
        conv.flush_writer();
        stream
    }

    /// The bytes held, once the log names the page no more.
    fn held(conv: &Conversation, stream: StreamId, page: &LoggedPage) -> Option<Vec<u8>> {
        assert!(conv.read_index_page(stream).unwrap().is_none());
        page.held().map(|p| p.bytes().to_vec())
    }

    /// **A section's page is held from the end of its generation**, whichever
    /// way it is retired, and not before.
    #[test]
    fn a_retired_sections_page_is_held() {
        let dir = TempDir::new().unwrap();
        let conv = open(&dir);
        let stream = section(&conv);
        let page = conv.logged_page(stream);
        assert!(page.held().is_none());
        assert_eq!(conv.retire_section_generation(stream, "test").unwrap(), 1);
        assert_eq!(held(&conv, stream, &page), Some(vec![9; 64]));

        let dir = TempDir::new().unwrap();
        let conv = open(&dir);
        let stream = section(&conv);
        let page = conv.logged_page(stream);
        let seen = conv.read().section_generations(stream);
        let ended = conv.retire_section_generations(stream, &seen, "test");
        assert_eq!(ended.unwrap(), 1);
        assert_eq!(held(&conv, stream, &page), Some(vec![9; 64]));
    }

    /// A section no restored copy of which is registered keeps nothing.
    #[test]
    fn a_page_nobody_registered_is_not_held() {
        let dir = TempDir::new().unwrap();
        let conv = open(&dir);
        let stream = section(&conv);
        drop(conv.logged_page(stream));
        conv.retire_section_generation(stream, "test").unwrap();
        assert!(held(&conv, stream, &conv.logged_page(stream)).is_none());
    }

    /// **Another member's end of a generation holds the page here too.**
    #[test]
    fn a_page_is_held_when_another_member_ends_the_generation() {
        let (da, db) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        let (a, b) = (open(&da), open(&db));
        let send = |from: u64| {
            let records: Vec<Vec<u8>> = (from..=a.last_oseq())
                .map(|oseq| a.read_event(a.node(), oseq).unwrap())
                .collect();
            let refs: Vec<&[u8]> = records.iter().map(Vec::as_slice).collect();
            b.apply_remote(&refs, 0).unwrap();
        };
        let stream = section(&a);
        send(1);
        let page = b.logged_page(stream);
        assert!(page.held().is_none());

        let sent = a.last_oseq();
        a.retire_section_generation(stream, "test").unwrap();
        a.flush_writer();
        send(sent + 1);
        assert_eq!(held(&b, stream, &page), Some(vec![9; 64]));
    }
}
