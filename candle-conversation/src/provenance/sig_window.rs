//! A turn's stored signature window, sized from its header and decoded only on
//! demand.
//!
//! A belief scan needs each turn's length and a residency fingerprint on every
//! pass, and its records only when the turn has to be uploaded to the GPU
//! gallery arena or read as a probe. [`SigWindow`] carries the first two from
//! the history's header ([`SigHead`]) and reaches the records only when asked:
//! from the bytes this process still holds, or by reading the record back from
//! the log ([`StoredSig`]). A gallery resident on the device therefore costs no
//! host memory at all.
//!
//! Nothing decoded is kept between scans: keeping the corpus decoded would hold
//! a second copy of it on the host, growing with the corpus without bound.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::dedup_codes::DedupCodes;
use super::sig_v2::{admits, decode_records, history_len, history_stamp, SigRecord};
use super::sig_v2::{HISTORY_HEADER, SIG_BYTES};
use crate::persistence::identity::RecordIdentity;
use crate::persistence::manifest::RecordLoc;
use crate::substrate::PayloadSource;

/// What a window's history header says: enough to size the window and judge
/// whether a scan may read it, without its records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigHead {
    n_tokens: usize,
    stamp: u64,
}

impl SigHead {
    /// The header `bytes` begin with, or `None` for bytes that are not a
    /// version-2 history. `bytes` need hold no more than the header.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        Some(Self {
            n_tokens: history_len(bytes)?,
            stamp: history_stamp(bytes)?,
        })
    }

    /// The payload length a history with this header must have to hold every
    /// record it states.
    fn needs(&self) -> usize {
        HISTORY_HEADER + self.n_tokens * SIG_BYTES
    }
}

/// A window's record in the log: what reads it back.
#[derive(Clone, Debug)]
pub struct StoredSig {
    /// The substrate's reader for stored records.
    pub source: Arc<PayloadSource>,
    /// The record holding the window.
    pub id: RecordIdentity,
    /// Where the substrate last placed it.
    pub loc: RecordLoc,
}

/// Where a window's bytes are.
#[derive(Clone, Debug)]
enum SigBytes {
    Held(Arc<[u8]>),
    Stored(StoredSig),
}

/// One turn's signature window, validated and sized, not decoded.
#[derive(Clone, Debug)]
pub struct SigWindow {
    bytes: SigBytes,
    head: SigHead,
    /// [`Self::fingerprint`], taken once: a scan reads it per window, per scan.
    fingerprint: u64,
    /// The turn's dedup codes as the substrate keeps them, when it keeps any
    /// (`docs/gallery_dedup.md` §2.2), and the window record they must name.
    codes: Option<StoredCodes>,
}

/// A turn's dedup codes as the substrate keeps them: their bytes, held, or
/// the record in the log that holds them, and the identity of the window
/// record they are to name.
#[derive(Clone, Debug)]
pub struct StoredCodes {
    pub bytes: CodesAt,
    /// The window record the stream holds — codes naming another are stale.
    pub window: RecordIdentity,
}

/// Where a turn's dedup codes are.
#[derive(Clone, Debug)]
pub enum CodesAt {
    Held(Arc<[u8]>),
    Stored(StoredSig),
}

/// Set once an unreadable stored window has been reported.
static UNREADABLE_REPORTED: AtomicBool = AtomicBool::new(false);

impl SigWindow {
    /// The window `blob` holds, its fingerprint the buffer's address — a window
    /// nothing else stamps. `None` for one a scan must not read
    /// ([`Self::from_head`]).
    pub fn new(blob: Arc<[u8]>) -> Option<Self> {
        let head = SigHead::parse(&blob)?;
        let stamp = blob.as_ptr() as usize as u64;
        Self::held(head, blob, stamp)
    }

    /// The window held in `blob`, whose header is `head`, stamped `stamp`.
    pub fn held(head: SigHead, blob: Arc<[u8]>, stamp: u64) -> Option<Self> {
        let len = blob.len();
        Self::from_head(head, len, SigBytes::Held(blob), stamp)
    }

    /// The window in the log at `stored.loc`, whose header is `head`, stamped
    /// `stamp`.
    pub fn stored(head: SigHead, stored: StoredSig, stamp: u64) -> Option<Self> {
        let len = stored.loc.payload_len as usize;
        Self::from_head(head, len, SigBytes::Stored(stored), stamp)
    }

    /// `None` for a window a scan must not read: an empty one, one shorter
    /// than its header states, or one signed under parameters other than this
    /// process's ([`admits`]).
    fn from_head(head: SigHead, len: usize, bytes: SigBytes, stamp: u64) -> Option<Self> {
        if !admits(head.stamp) {
            return None;
        }
        if head.n_tokens == 0 || len < head.needs() {
            return None;
        }
        let mut hasher = DefaultHasher::new();
        stamp.hash(&mut hasher);
        head.n_tokens.hash(&mut hasher);
        Some(Self {
            bytes,
            head,
            fingerprint: hasher.finish(),
            codes: None,
        })
    }

    /// This window with the turn's dedup codes as the substrate keeps them.
    /// The fingerprint stands: the codes name the window, they are not it.
    pub fn with_codes(mut self, codes: StoredCodes) -> Self {
        self.codes = Some(codes);
        self
    }

    /// The turn's dedup codes under the codebook `book`, when the substrate
    /// keeps codes that name this window under it. Stale codes — of another
    /// codebook or another window record — unreadable ones, and ones of
    /// another length are none.
    pub fn codes_under(&self, book: u64) -> Option<Vec<u16>> {
        let stored = self.codes.as_ref()?;
        let decode = |bytes: &[u8]| DedupCodes::decode(bytes).ok();
        let codes = match &stored.bytes {
            CodesAt::Held(bytes) => decode(bytes),
            CodesAt::Stored(s) => s.source.read(s.id, s.loc).ok().and_then(|b| decode(&b)),
        }?;
        (codes.name(book, stored.window) && codes.codes.len() == self.head.n_tokens)
            .then_some(codes.codes)
    }
    /// Tokens in the window.
    pub fn len(&self) -> usize {
        self.head.n_tokens
    }

    /// Always `false`: an empty window is refused.
    pub fn is_empty(&self) -> bool {
        self.head.n_tokens == 0
    }

    /// The window's residency fingerprint, from the stamp the substrate gave
    /// its value when it was written and its length. A value is stamped anew
    /// exactly when it is rewritten — moving its record, or settling it from
    /// held to stored, leaves the stamp — so a scan against unchanged turns
    /// sees the same fingerprint and uploads nothing.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The window's records, decoded now. Nothing keeps the result: a caller
    /// holds it only as long as its upload or probe needs it. Empty when a
    /// stored window cannot be read back.
    pub fn decode(&self) -> Vec<SigRecord> {
        self.with_bytes(|b| decode_records(b).unwrap_or_default())
            .unwrap_or_default()
    }

    /// The window's records as raw bytes, token-major, [`SIG_BYTES`] to a
    /// token, read now into one buffer — what a page transposition reads,
    /// without a record per token. Empty when a stored window cannot be read
    /// back.
    pub fn record_bytes(&self) -> Vec<u8> {
        let (from, to) = (HISTORY_HEADER, self.head.needs());
        self.with_bytes(|b| b[from..to].to_vec())
            .unwrap_or_default()
    }

    /// The window's token ids, read now from each record's token field
    /// without decoding its signatures. Empty when a stored window cannot be
    /// read back.
    pub fn tokens(&self) -> Vec<u32> {
        let n = self.head.n_tokens;
        self.with_bytes(|b| {
            b[HISTORY_HEADER..HISTORY_HEADER + n * SIG_BYTES]
                .chunks_exact(SIG_BYTES)
                .map(|r| u32::from_le_bytes([r[8], r[9], r[10], r[11]]))
                .collect()
        })
        .unwrap_or_default()
    }

    /// `f` over the window's bytes: the held buffer, or the record read back.
    fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        match &self.bytes {
            SigBytes::Held(blob) => Some(f(blob)),
            SigBytes::Stored(s) => match s.source.read(s.id, s.loc) {
                Ok(bytes) if bytes.len() >= self.head.needs() => Some(f(&bytes)),
                Ok(bytes) => {
                    report_unreadable(
                        s,
                        &format!("{} of {} bytes", bytes.len(), self.head.needs()),
                    );
                    None
                }
                Err(e) => {
                    report_unreadable(s, &e.to_string());
                    None
                }
            },
        }
    }
}

/// Say once that a stored window could not be read back: the scan goes on
/// without it, and every later failure is the same fault.
fn report_unreadable(s: &StoredSig, why: &str) {
    if !UNREADABLE_REPORTED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            target: "candle_conversation::provenance",
            origin = format!("{:x}", s.id.origin),
            oseq = s.id.oseq,
            segment = s.loc.segment.0,
            offset = s.loc.offset,
            "a stored signature window could not be read back ({why}); scans skip it"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::segment::SegmentId;
    use crate::provenance::sig_v2::{encode_history, models::qwen4exp};

    fn sig(fill: u8) -> SigRecord {
        SigRecord([fill; SIG_BYTES])
    }

    fn blob(sigs: &[SigRecord]) -> Arc<[u8]> {
        Arc::from(encode_history(&qwen4exp::params(), sigs))
    }

    /// The window reports its length from the header alone, and decodes to
    /// exactly the records that were encoded.
    #[test]
    fn a_window_is_sized_from_its_header_and_decodes_to_what_was_stored() {
        let sigs = vec![sig(0xAA), sig(0x55), sig(7)];
        let w = SigWindow::new(blob(&sigs)).expect("a valid window");
        assert_eq!(w.len(), 3);
        assert!(!w.is_empty());
        assert_eq!(w.decode(), sigs);
        let bytes = w.record_bytes();
        assert_eq!(bytes.len(), 3 * SIG_BYTES);
        assert_eq!(bytes[0], 0xAA);
        assert_eq!(bytes[SIG_BYTES], 0x55);
        assert_eq!(bytes[3 * SIG_BYTES - 1], 7);
    }

    /// **A window's tokens are its records' token fields**, read without
    /// decoding: records filled 0x01 and 0x02 hold tokens 0x01010101 and
    /// 0x02020202.
    #[test]
    fn a_windows_tokens_are_its_records_token_fields() {
        let w = SigWindow::new(blob(&[sig(1), sig(2)])).unwrap();
        assert_eq!(w.tokens(), vec![0x0101_0101, 0x0202_0202]);
        assert_eq!(
            w.tokens(),
            w.decode().iter().map(SigRecord::token).collect::<Vec<_>>()
        );
    }

    /// The header alone sizes a window: its first bytes parse to what the
    /// whole history states.
    #[test]
    fn the_head_parses_from_the_first_bytes_alone() {
        let b = blob(&[sig(1), sig(2), sig(3)]);
        let head = SigHead::parse(&b[..HISTORY_HEADER]).expect("the header is 16 bytes");
        assert_eq!(head, SigHead::parse(&b).unwrap());
        assert_eq!(head.n_tokens, 3);
        assert_eq!(head.stamp, qwen4exp::params().stamp());
        assert_eq!(head.needs(), b.len());
    }

    /// The fingerprint follows the stamp: one stamp, one fingerprint, whatever
    /// buffer holds the bytes; a new stamp is a new fingerprint.
    #[test]
    fn the_fingerprint_follows_the_stamp() {
        let sigs = vec![sig(1), sig(2)];
        let head = SigHead::parse(&blob(&sigs)).unwrap();
        let a = SigWindow::held(head, blob(&sigs), 7).unwrap();
        let b = SigWindow::held(head, blob(&sigs), 7).unwrap();
        assert_eq!(
            a.fingerprint(),
            b.fingerprint(),
            "one stamp, one fingerprint"
        );
        let rewritten = SigWindow::held(head, blob(&sigs), 8).unwrap();
        assert_ne!(
            a.fingerprint(),
            rewritten.fingerprint(),
            "a rewritten value is stamped anew and must re-upload"
        );
    }

    /// A window a scan must not read is refused: empty, truncated or foreign.
    #[test]
    fn empty_truncated_and_foreign_blobs_are_refused() {
        assert!(SigWindow::new(blob(&[])).is_none(), "empty");
        let full = encode_history(&qwen4exp::params(), &[sig(3), sig(4)]);
        let truncated: Arc<[u8]> = Arc::from(&full[..full.len() - 1]);
        assert!(SigWindow::new(truncated).is_none(), "truncated");
        let foreign: Arc<[u8]> = Arc::from(&b"not a signature record"[..]);
        assert!(SigWindow::new(foreign).is_none(), "foreign");
    }

    /// A stored window nothing can read back decodes to nothing rather than
    /// failing the scan.
    #[test]
    fn a_stored_window_with_no_reader_decodes_to_nothing() {
        let b = blob(&[sig(5)]);
        let head = SigHead::parse(&b).unwrap();
        let stored = StoredSig {
            source: Arc::new(PayloadSource::default()),
            id: RecordIdentity::NONE,
            loc: RecordLoc {
                segment: SegmentId(1),
                offset: 4096,
                payload_len: b.len() as u64,
                record_size: 8192,
            },
        };
        let w = SigWindow::stored(head, stored, 1).expect("sized from its header");
        assert_eq!(w.len(), 1);
        assert!(w.decode().is_empty());
        assert!(w.record_bytes().is_empty());
    }
}
