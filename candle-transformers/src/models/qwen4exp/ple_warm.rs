//! A prompt's PLE rows read into the row cache ahead of the forward that
//! consumes them.
//!
//! A decode step's PLE rows are a few dozen and only known once its tokens
//! are; a prompt's are tens of thousands, every one known the moment the
//! prompt is. Read in the forward, a prompt chunk's rows held every decode
//! riding the same wave for the length of the read — on BlackWorld
//! (2026-12-22) 0.9–1.5 s a chunk, several times a minute, with the card idle
//! behind it. So the scheduler asks, before a prompt chunk joins a wave,
//! whether its rows are ready ([`PleWarmer::ready`]); a chunk whose rows are
//! not has them read here, on a thread of its own, and joins a later wave
//! once they are — the decodes going on meanwhile.

use std::collections::HashSet;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, PoisonError};

use ahash::RandomState;

use super::ple_cache::PleRows;

/// Most finished reads remembered before the record is cleared: one per
/// chunk asked about and never asked again, a few bytes each.
const READ_REMEMBERED: usize = 4096;

/// The batches of rows asked about, by the hash of the tokens they are the
/// rows of and the window carried before them.
#[derive(Default)]
struct Asked {
    /// Being read now.
    reading: HashSet<u64>,
    /// Read and not yet asked about again.
    read: HashSet<u64>,
}

/// One read for the background reader: the batch's key and its rows.
type Job = (u64, Vec<u32>);

/// The background reader in front of one row store.
pub(super) struct PleWarmer {
    cache: Arc<dyn PleRows>,
    asked: Arc<Mutex<Asked>>,
    /// The reader thread's queue, made at the first read asked for.
    jobs: Mutex<Option<Sender<Job>>>,
    /// Hashes a batch's tokens to its key in `asked`.
    keys: RandomState,
}

impl PleWarmer {
    pub(super) fn new(cache: Arc<dyn PleRows>) -> Self {
        Self {
            cache,
            asked: Arc::new(Mutex::new(Asked::default())),
            jobs: Mutex::new(None),
            keys: RandomState::new(),
        }
    }

    /// Whether the rows of `tokens`, after the carried window `prev`, can be
    /// gathered without waiting on the disk: every row cached, or a
    /// background read of exactly these rows already finished — what it could
    /// not leave cached the forward reads itself. Otherwise the read is
    /// started, once, and this answers false until it ends. `ids` derives the
    /// rows, and is called only when the record cannot answer.
    pub(super) fn ready(&self, prev: &[u32], tokens: &[u32], ids: &dyn Fn() -> Vec<u32>) -> bool {
        if tokens.is_empty() {
            return true;
        }
        // Asked again while its read runs — every wave until it ends — this
        // answers from the record alone: the key is the tokens' hash, so
        // neither the rows nor the cache are walked.
        let key = self.keys.hash_one((prev, tokens));
        {
            let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
            if asked.reading.contains(&key) {
                return false;
            }
            if asked.read.remove(&key) {
                return true;
            }
        }
        let ids = ids();
        if self.cache.holds_all(&ids) {
            return true;
        }
        if !self
            .asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reading
            .insert(key)
        {
            return false;
        }
        let sent = self.sender().is_some_and(|tx| tx.send((key, ids)).is_ok());
        if !sent {
            // No reader to ask: the forward reads them, as it always could.
            self.asked
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .reading
                .remove(&key);
            return true;
        }
        false
    }

    /// The reader's queue, starting the reader at the first ask.
    fn sender(&self) -> Option<Sender<Job>> {
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        if jobs.is_none() {
            let (tx, rx) = channel::<Job>();
            let cache = Arc::clone(&self.cache);
            let asked = Arc::clone(&self.asked);
            let spawned = std::thread::Builder::new()
                .name("ple-warm".into())
                .spawn(move || {
                    let mut scratch = Vec::new();
                    for (key, ids) in rx {
                        if let Err(e) = cache.gather(&ids, &mut scratch) {
                            tracing::warn!(
                                rows = ids.len(),
                                "ple: a prompt's rows could not be read ahead; its forward \
                                 reads them itself: {e}"
                            );
                        }
                        let mut asked = asked.lock().unwrap_or_else(PoisonError::into_inner);
                        asked.reading.remove(&key);
                        if asked.read.len() >= READ_REMEMBERED {
                            asked.read.clear();
                        }
                        asked.read.insert(key);
                    }
                });
            if spawned.is_err() {
                return None;
            }
            *jobs = Some(tx);
        }
        jobs.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4exp::ple_cache::{PleRowCache, PleRowFetch};
    use std::time::{Duration, Instant};

    /// A table whose row `id` is `id`'s bytes, counting the rows it reads.
    struct Counting(Arc<Mutex<usize>>);

    impl PleRowFetch for Counting {
        fn fetch(&self, id: u32, dst: &mut [u8]) -> candle::Result<()> {
            *self.0.lock().unwrap() += 1;
            dst.fill(id as u8);
            Ok(())
        }
    }

    fn until(mut f: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            if f() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        false
    }

    /// **Rows not cached are read once in the background and then ready.**
    /// Three uncached rows answer not ready and start one read; asked again
    /// while it runs or once it is done, the read is not repeated, and once
    /// it is done they are ready and the cache answers them without a read.
    #[test]
    fn uncached_rows_are_read_once_then_ready() {
        let reads = Arc::new(Mutex::new(0usize));
        let cache = Arc::new(PleRowCache::new(Counting(reads.clone()), 4, 64).unwrap());
        let warmer = PleWarmer::new(Arc::clone(&cache) as Arc<dyn PleRows>);
        let ids = [3u32, 9, 3, 12];
        let derived = Mutex::new(0usize);
        let rows = || {
            *derived.lock().unwrap() += 1;
            ids.to_vec()
        };
        let tokens = [40u32, 41];
        assert!(
            !warmer.ready(&[7], &tokens, &rows),
            "nothing cached: read ahead"
        );
        assert!(
            until(|| warmer.ready(&[7], &tokens, &rows)),
            "ready once read"
        );
        assert_eq!(
            *derived.lock().unwrap(),
            1,
            "asked while reading and once read, the rows are not derived again"
        );
        assert_eq!(*reads.lock().unwrap(), 3, "each distinct row read once");
        let mut out = Vec::new();
        cache.gather(&ids, &mut out).unwrap();
        assert_eq!(
            *reads.lock().unwrap(),
            3,
            "the forward's gather reads nothing"
        );
        assert_eq!(out, [[3u8; 4], [9; 4], [3; 4], [12; 4]].concat());
        assert!(
            warmer.ready(&[7], &[], &Vec::new),
            "no rows are always ready"
        );
    }
}
