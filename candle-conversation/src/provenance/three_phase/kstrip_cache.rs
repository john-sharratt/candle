//! Sections' K pages kept on the host between phase-3 calls
//! (`docs/provenance_selection_v2.md` §9.11).
//!
//! Building a section's K pages reads its L43 records off the log, decodes them
//! and quantizes every (token, head) row to Q2_K — the dearest step of phase 3
//! by far. The card keeps them beside the turn's signatures while the turn is
//! resident; this cache keeps them for when it is not, keyed by the section's
//! stream and its signature window's fingerprint, so a re-sealed section is
//! never read through a stale entry. Entries past the byte budget go least
//! recently used first.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::persistence::streams::StreamId;

/// Host bytes the process's cache holds at most: 168 B a token, so about 12.8
/// million section tokens.
pub const KSTRIP_CACHE_BYTES: usize = 2 << 30;

struct Entry {
    strip: Arc<Vec<u8>>,
    used: u64,
}

#[derive(Default)]
struct Inner {
    map: HashMap<(StreamId, u64), Entry>,
    bytes: usize,
    clock: u64,
}

/// K pages by (stream, window fingerprint), within a byte budget.
pub struct KStripCache {
    budget: usize,
    inner: Mutex<Inner>,
}

impl KStripCache {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            inner: Mutex::new(Inner::default()),
        }
    }

    /// The K pages of `sid` at window `fingerprint`, when held.
    pub fn get(&self, sid: StreamId, fingerprint: u64) -> Option<Arc<Vec<u8>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.clock += 1;
        let now = inner.clock;
        let e = inner.map.get_mut(&(sid, fingerprint))?;
        e.used = now;
        Some(e.strip.clone())
    }

    /// Hold `strip` as `sid`'s K pages at window `fingerprint`, giving up the
    /// least recently used entries until the budget holds — never the one
    /// just put. Answers the strip shared.
    pub fn put(&self, sid: StreamId, fingerprint: u64, strip: Vec<u8>) -> Arc<Vec<u8>> {
        let strip = Arc::new(strip);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.clock += 1;
        let used = inner.clock;
        inner.bytes += strip.len();
        if let Some(old) = inner.map.insert(
            (sid, fingerprint),
            Entry {
                strip: strip.clone(),
                used,
            },
        ) {
            inner.bytes -= old.strip.len();
        }
        while inner.bytes > self.budget && inner.map.len() > 1 {
            let Some(oldest) = inner
                .map
                .iter()
                .filter(|(_, e)| e.used != used)
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(gone) = inner.map.remove(&oldest) {
                inner.bytes -= gone.strip.len();
            }
        }
        strip
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).bytes
    }
}

/// The process's cache, [`KSTRIP_CACHE_BYTES`] wide.
pub fn kstrips() -> &'static KStripCache {
    static CACHE: OnceLock<KStripCache> = OnceLock::new();
    CACHE.get_or_init(|| KStripCache::new(KSTRIP_CACHE_BYTES))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Past its budget the cache gives up the least recently used**: a
    /// budget of 10 bytes holds strips of 4 (a) and 4 (b); reading a, then
    /// putting 4 more (c), gives up b. A strip alone past the budget is kept.
    /// Another fingerprint of the same stream is another entry.
    #[test]
    fn past_its_budget_the_least_recently_used_goes() {
        let cache = KStripCache::new(10);
        let (a, b, c) = (StreamId(1), StreamId(2), StreamId(3));
        cache.put(a, 7, vec![1; 4]);
        cache.put(b, 7, vec![2; 4]);
        assert_eq!(cache.get(a, 7).as_deref(), Some(&vec![1u8; 4]));
        assert!(cache.get(a, 8).is_none(), "another window is another entry");
        cache.put(c, 7, vec![3; 4]);
        assert!(cache.get(b, 7).is_none());
        assert!(cache.get(a, 7).is_some() && cache.get(c, 7).is_some());
        assert_eq!(cache.bytes(), 8);
        cache.put(b, 7, vec![9; 30]);
        assert_eq!(cache.bytes(), 30);
        assert!(cache.get(b, 7).is_some());
    }
}
