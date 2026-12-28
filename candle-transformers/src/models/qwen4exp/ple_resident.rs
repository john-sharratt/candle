//! The whole PLE table held in RAM, filled in the background from one
//! sequential read and indexed by row.
//!
//! On a machine whose share of RAM holds the table ([`super::ple_cache_size`])
//! the bounded row cache's map, clock and eviction buy nothing: every row has a
//! place of its own, at its row index. And a cache that starts empty is a cold
//! one for as long as it takes the traffic to warm it — after every restart, a
//! decode step's sixteen rows a token and a prompt chunk's tens of thousands
//! read one sector at a time off a drive that answers scattered reads at
//! ~25k a second (BlackWorld, 2026-12-22): 1.5–4 ms of a decode step and
//! 0.3–1.5 s a prompt chunk until it had. The table itself is one run of the
//! pack, so a background reader reads it in long sequential reads from the
//! moment the table opens, and a gather reads only the rows the reader has not
//! reached yet.
//!
//! **Each row is written once.** A row is claimed before its bytes are
//! written and published after ([`ResidentTable::claim`],
//! [`ResidentTable::publish`]); a reader copies a row only once it is
//! published, and a gather that reads a row the background reader claimed
//! first uses its own copy and writes nothing.
//!
//! **Written, it is locked in RAM** (`ple_lock`): its rows are touched too
//! rarely for the OS to leave them there by itself.
//!
//! **A wide gather copies its rows side by side.** Hashed rows fall one to a
//! page, so each copy waits on memory the last one did not touch. The rows are
//! independent, so past [`SPLIT_ROWS`] they are copied by as many threads as
//! the step's pool has ([`step_pool`]), which no other work holds.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle::{step_pool, Result};
use rayon::prelude::*;

use super::ple_cache::{PleCacheStats, PleRowFetch, PleRows};
use super::ple_lock::hold_in_ram;
use super::ple_misses::Misses;

/// Bytes the background reader reads in one go.
const FILL_BYTES: usize = 64 << 20;

/// Rows one task of a wide gather copies; a gather of no more, a decode step's,
/// is copied where it stands.
const SPLIT_ROWS: usize = 128;

/// Bit `i` of a bitmap of words.
fn bit(words: &[AtomicU64], i: usize) -> (&AtomicU64, u64) {
    (&words[i / 64], 1u64 << (i % 64))
}

/// The whole table, row `i` at `i × record_bytes`.
pub struct ResidentTable<F: PleRowFetch> {
    fetch: F,
    record_bytes: usize,
    rows: usize,
    /// `rows × record_bytes` bytes, zeroed lazily by the allocator, each row
    /// written once (see the module documentation) and read only once its
    /// `ready` bit is set. Owned: freed on drop.
    bytes: *mut u8,
    /// Rows whose bytes some writer has taken the right to write.
    claimed: Vec<AtomicU64>,
    /// Rows whose bytes are written.
    ready: Vec<AtomicU64>,
    hits: AtomicU64,
    misses: AtomicU64,
}

// SAFETY: a row's bytes are written by the one writer that claimed it, before
// its `ready` bit is published with Release; they are read only after that bit
// is observed with Acquire, and never written again. The allocation is the
// table's own, so moving the table between threads moves its ownership.
unsafe impl<F: PleRowFetch> Sync for ResidentTable<F> {}
unsafe impl<F: PleRowFetch> Send for ResidentTable<F> {}

impl<F: PleRowFetch> Drop for ResidentTable<F> {
    fn drop(&mut self) {
        let len = self.rows * self.record_bytes;
        // SAFETY: `bytes` is the boxed slice of `len` bytes `new` leaked, freed
        // once, here.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.bytes, len,
            )))
        };
    }
}

impl<F: PleRowFetch> ResidentTable<F> {
    /// A table of `rows` records of `record_bytes`, empty: every row reads
    /// through `fetch` until it is written.
    pub fn new(fetch: F, record_bytes: usize, rows: usize) -> Result<Self> {
        if record_bytes == 0 || rows == 0 {
            candle::bail!("ple table: {rows} rows of {record_bytes} bytes");
        }
        let words = rows.div_ceil(64);
        // Zeroed by the allocator's own means — pages the OS hands over
        // zeroed as they are first touched — not by a pass over 14 GB.
        let bytes = Box::into_raw(vec![0u8; rows * record_bytes].into_boxed_slice()) as *mut u8;
        Ok(Self {
            fetch,
            record_bytes,
            rows,
            bytes,
            claimed: (0..words).map(|_| AtomicU64::new(0)).collect(),
            ready: (0..words).map(|_| AtomicU64::new(0)).collect(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    fn is_ready(&self, row: usize) -> bool {
        let (w, m) = bit(&self.ready, row);
        w.load(Ordering::Acquire) & m != 0
    }

    /// Take the right to write `row`; false when another writer has it.
    fn claim(&self, row: usize) -> bool {
        let (w, m) = bit(&self.claimed, row);
        w.fetch_or(m, Ordering::AcqRel) & m == 0
    }

    /// Write `row`'s bytes, which this writer claimed, and publish them.
    fn publish(&self, row: usize, record: &[u8]) {
        let rb = self.record_bytes;
        // SAFETY: the caller claimed `row`, so no other writer touches its
        // bytes, and no reader reads them before the Release below.
        unsafe {
            std::ptr::copy_nonoverlapping(record.as_ptr(), self.bytes.add(row * rb), rb);
        }
        let (w, m) = bit(&self.ready, row);
        w.fetch_or(m, Ordering::Release);
    }

    fn row(&self, row: usize) -> &[u8] {
        let rb = self.record_bytes;
        // SAFETY: called only for a row observed ready, whose bytes are
        // written and never written again.
        unsafe { std::slice::from_raw_parts(self.bytes.add(row * rb), rb) }
    }

    /// Copy the rows of `ids` that are written into `out`, each at its place;
    /// the places of those that are not.
    fn copy_held(&self, ids: &[u32], out: &mut [u8]) -> Vec<usize> {
        let rb = self.record_bytes;
        let mut unread = Vec::new();
        for (at, (&id, dst)) in ids.iter().zip(out.chunks_exact_mut(rb)).enumerate() {
            match self.is_ready(id as usize) {
                true => dst.copy_from_slice(self.row(id as usize)),
                false => unread.push(at),
            }
        }
        unread
    }

    /// Keep the table's pages in RAM.
    fn lock(&self) -> Result<()> {
        // SAFETY: `bytes` is this table's own allocation of that many bytes.
        unsafe { hold_in_ram(self.bytes, self.rows * self.record_bytes) }
    }

    /// Rows held, of the table's.
    pub fn held(&self) -> usize {
        self.ready
            .iter()
            .map(|w| w.load(Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    /// Read the whole table in order, `FILL_BYTES` at a time, writing every
    /// row no gather has written first. What the background reader runs.
    pub fn fill(&self) -> Result<()> {
        let rb = self.record_bytes;
        let per = (FILL_BYTES / rb).max(1);
        let mut buf = vec![0u8; per * rb];
        let mut first = 0usize;
        while first < self.rows {
            let n = per.min(self.rows - first);
            self.fetch
                .fetch_range(first as u32, n as u32, &mut buf[..n * rb])?;
            for k in 0..n {
                let row = first + k;
                if self.claim(row) {
                    self.publish(row, &buf[k * rb..(k + 1) * rb]);
                }
            }
            first += n;
        }
        Ok(())
    }
}

impl<F: PleRowFetch> PleRows for ResidentTable<F> {
    fn gather(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()> {
        let rb = self.record_bytes;
        out.clear();
        out.resize(ids.len() * rb, 0);
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.rows) {
            candle::bail!("ple: row {id} past the {}-row table", self.rows);
        }
        let mut missing = Misses::default();
        let unread: Vec<Vec<usize>> = match ids.len() > SPLIT_ROWS {
            true => step_pool::run(|| {
                ids.par_chunks(SPLIT_ROWS)
                    .zip(out.par_chunks_mut(SPLIT_ROWS * rb))
                    .map(|(ids, out)| self.copy_held(ids, out))
                    .collect()
            }),
            false => vec![self.copy_held(ids, out)],
        };
        for (chunk, unread) in unread.into_iter().enumerate() {
            for at in unread {
                let pos = chunk * SPLIT_ROWS + at;
                missing.note(pos, ids[pos]);
            }
        }
        // A repeat of a row this gather reads is served by that read.
        let misses = missing.ids.len();
        self.hits
            .fetch_add((ids.len() - misses) as u64, Ordering::Relaxed);
        self.misses.fetch_add(misses as u64, Ordering::Relaxed);
        let fetched = missing.read(&self.fetch, rb, out)?;
        for (at, &id) in missing.ids.iter().enumerate() {
            if self.claim(id as usize) {
                self.publish(id as usize, &fetched[at * rb..(at + 1) * rb]);
            }
        }
        Ok(())
    }

    fn holds_all(&self, ids: &[u32]) -> bool {
        ids.iter()
            .all(|&id| (id as usize) < self.rows && self.is_ready(id as usize))
    }

    fn stats(&self) -> PleCacheStats {
        PleCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: 0,
        }
    }
}

/// Start the background reader that fills `table`; a failed read is logged
/// and leaves the rest to the gathers.
pub fn fill_in_background<F: PleRowFetch + 'static>(table: Arc<ResidentTable<F>>) {
    let spawned = std::thread::Builder::new()
        .name("ple-fill".into())
        .spawn(move || {
            let t = std::time::Instant::now();
            match table.fill() {
                Ok(()) => {
                    let mib = (table.rows * table.record_bytes) >> 20;
                    match table.lock() {
                        Ok(()) => tracing::info!(
                            rows = table.rows,
                            mib,
                            ms = t.elapsed().as_millis() as u64,
                            "ple: the whole table is held in RAM, locked"
                        ),
                        Err(e) => tracing::warn!(
                            rows = table.rows,
                            mib,
                            "ple: the whole table is read, but its pages are not locked and \
                             the OS may take them back: {e}"
                        ),
                    }
                }
                Err(e) => tracing::warn!(
                    held = table.held(),
                    rows = table.rows,
                    "ple: the table's background read stopped; gathers read the rest: {e}"
                ),
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("ple: no background reader for the table ({e}); gathers read every row");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Row `id` is `id`'s low byte repeated, and every read is counted.
    struct Rows {
        rb: usize,
        reads: Mutex<Vec<(u32, u32)>>,
    }

    impl PleRowFetch for Rows {
        fn fetch(&self, id: u32, dst: &mut [u8]) -> Result<()> {
            self.reads.lock().unwrap().push((id, 1));
            dst.fill(id as u8);
            Ok(())
        }

        fn fetch_range(&self, first: u32, n: u32, dst: &mut [u8]) -> Result<()> {
            self.reads.lock().unwrap().push((first, n));
            for k in 0..n as usize {
                dst[k * self.rb..(k + 1) * self.rb].fill((first as usize + k) as u8);
            }
            Ok(())
        }
    }

    fn table(rows: usize, rb: usize) -> ResidentTable<Rows> {
        ResidentTable::new(
            Rows {
                rb,
                reads: Mutex::new(Vec::new()),
            },
            rb,
            rows,
        )
        .unwrap()
    }

    /// **Before the fill a gather reads its rows and keeps them; after it,
    /// nothing is read.** A 300-row table of 4-byte rows: gathering rows 7,
    /// 200, 7 reads 7 and 200 once each and holds them; the fill then reads
    /// the table in one run of 300 and writes the other 298; a gather after
    /// reads nothing, and every row reads as its own bytes.
    #[test]
    fn a_gather_reads_what_the_fill_has_not_and_nothing_after() {
        let t = table(300, 4);
        let mut out = Vec::new();
        t.gather(&[7, 200, 7], &mut out).unwrap();
        assert_eq!(out, [[7u8; 4], [200; 4], [7; 4]].concat());
        assert_eq!(*t.fetch.reads.lock().unwrap(), vec![(7, 1), (200, 1)]);
        assert_eq!(t.held(), 2);
        assert!(t.holds_all(&[7, 200]));
        assert!(!t.holds_all(&[7, 8]));

        t.fill().unwrap();
        assert_eq!(t.fetch.reads.lock().unwrap().last(), Some(&(0, 300)));
        assert_eq!(t.held(), 300);
        let reads = t.fetch.reads.lock().unwrap().len();
        t.gather(&[0, 299, 128], &mut out).unwrap();
        assert_eq!(out, [[0u8; 4], [43; 4], [128; 4]].concat());
        assert_eq!(t.fetch.reads.lock().unwrap().len(), reads, "nothing read");
        assert_eq!(
            t.stats(),
            PleCacheStats {
                hits: 4,
                misses: 2,
                evictions: 0
            }
        );
        assert!(t.gather(&[300], &mut out).is_err(), "past the table");
    }

    /// **A gather past [`SPLIT_ROWS`] reads as one that is not**: every row in
    /// its place, held or read now, a repeat across two tasks read once.
    #[test]
    fn a_wide_gather_lays_every_row_in_its_place() {
        let t = table(1000, 4);
        let mut out = Vec::new();
        t.gather(&[3, 501], &mut out).unwrap();
        let ids: Vec<u32> = (0..2 * SPLIT_ROWS as u32 + 5)
            .map(|i| i * 7 % 256)
            .collect();
        t.gather(&ids, &mut out).unwrap();
        for (i, (row, id)) in out.chunks(4).zip(&ids).enumerate() {
            assert_eq!(row, &[*id as u8; 4][..], "row {i}");
        }
        assert_eq!(t.held(), 257, "256 rows gathered wide and row 501");
        assert_eq!(t.fetch.reads.lock().unwrap().len(), 257, "each read once");
    }

    /// **A fill running beside gathers leaves every row its own bytes.**
    /// Four threads gather while the fill runs; every row of a 5000-row table
    /// reads as its own byte after, each held once.
    #[test]
    fn a_fill_beside_gathers_leaves_every_row_its_own() {
        let t = Arc::new(table(5000, 8));
        std::thread::scope(|s| {
            let filler = Arc::clone(&t);
            s.spawn(move || filler.fill().unwrap());
            for g in 0..4u32 {
                let t = Arc::clone(&t);
                s.spawn(move || {
                    let mut out = Vec::new();
                    for i in 0..200u32 {
                        let id = (i * 25 + g * 7) % 5000;
                        t.gather(&[id], &mut out).unwrap();
                        assert_eq!(out, vec![id as u8; 8], "row {id}");
                    }
                });
            }
        });
        assert_eq!(t.held(), 5000);
        let mut out = Vec::new();
        let all: Vec<u32> = (0..5000).collect();
        t.gather(&all, &mut out).unwrap();
        for (i, row) in out.chunks(8).enumerate() {
            assert_eq!(row, &[i as u8; 8][..], "row {i}");
        }
    }
}
