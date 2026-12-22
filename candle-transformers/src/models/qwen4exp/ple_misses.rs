//! The rows a gather does not hold, listed once each and read in one batch.
//!
//! Both row stores ([`super::ple_cache::PleRowCache`] and
//! [`super::ple_resident::ResidentTable`]) copy out what they hold and leave
//! the rest here: each distinct missing row is listed once, every output
//! position it fills remembered, and the list read together through
//! [`PleRowFetch::fetch_many`] — the drive's queue kept full rather than one
//! round trip a row.

use candle::Result;

use super::ple_cache::PleRowFetch;
use crate::models::profile::span as profile_span;

/// The most misses a gather reads that its profile span counts as a decode
/// step's rather than a prompt's: sixteen rows a token, a verify block's few
/// tokens a sequence, a wave's few sequences.
const SMALL_FETCH: usize = 512;

/// A gather's missing rows.
#[derive(Default)]
pub(super) struct Misses {
    /// Each missing row once, in the order first asked.
    pub(super) ids: Vec<u32>,
    /// Where each id sits in `ids`.
    listed: ahash::HashMap<u32, usize>,
    /// (output position, index into `ids`) for every position a miss fills.
    wants: Vec<(usize, usize)>,
}

impl Misses {
    /// Note that output position `pos` wants row `id`, which the store does
    /// not hold; true when `id` is new to the list, false for a repeat a
    /// listed read already serves.
    pub(super) fn note(&mut self, pos: usize, id: u32) -> bool {
        let mut new = false;
        let at = *self.listed.entry(id).or_insert_with(|| {
            new = true;
            self.ids.push(id);
            self.ids.len() - 1
        });
        self.wants.push((pos, at));
        new
    }

    /// Read every listed row through `fetch` and copy each into the output
    /// positions that want it; the rows read, `ids.len() × rb` bytes in
    /// `ids` order, for the store to keep.
    pub(super) fn read(
        &self,
        fetch: &impl PleRowFetch,
        rb: usize,
        out: &mut [u8],
    ) -> Result<Vec<u8>> {
        let mut fetched = vec![0u8; self.ids.len() * rb];
        if self.ids.is_empty() {
            return Ok(fetched);
        }
        {
            // A decode step's few rows apart from a prompt's thousands, so the
            // one the forward's latency rides on reads as itself.
            let _fetch = profile_span(match self.ids.len() {
                0..=SMALL_FETCH => "ple:fetch:step",
                _ => "ple:fetch:bulk",
            });
            fetch.fetch_many(&self.ids, &mut fetched)?;
        }
        for &(pos, at) in &self.wants {
            out[pos * rb..(pos + 1) * rb].copy_from_slice(&fetched[at * rb..(at + 1) * rb]);
        }
        Ok(fetched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row `id` is `id`'s low byte, and every batch read is recorded.
    struct Rows(std::sync::Mutex<Vec<Vec<u32>>>);

    impl PleRowFetch for Rows {
        fn fetch(&self, id: u32, dst: &mut [u8]) -> Result<()> {
            dst.fill(id as u8);
            Ok(())
        }

        fn fetch_many(&self, ids: &[u32], dst: &mut [u8]) -> Result<()> {
            self.0.lock().unwrap().push(ids.to_vec());
            for (i, &id) in ids.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].fill(id as u8);
            }
            Ok(())
        }
    }

    /// **A repeat is listed once and every position it fills gets it**:
    /// positions 0, 2 and 3 want rows 5, 9 and 5 (position 1 held); rows 5
    /// and 9 are read in one batch, position 3 gets 5's bytes, and position
    /// 1 is left as the store wrote it.
    #[test]
    fn a_repeat_is_read_once_and_fills_every_position() {
        let mut m = Misses::default();
        assert!(m.note(0, 5));
        assert!(m.note(2, 9));
        assert!(!m.note(3, 5), "a repeat");
        let rows = Rows(Default::default());
        let mut out = vec![1u8; 8];
        let fetched = m.read(&rows, 2, &mut out).unwrap();
        assert_eq!(*rows.0.lock().unwrap(), vec![vec![5, 9]]);
        assert_eq!(fetched, [5, 5, 9, 9]);
        assert_eq!(out, [5, 5, 1, 1, 9, 9, 5, 5]);
        let none = Misses::default().read(&rows, 2, &mut out).unwrap();
        assert!(none.is_empty());
        assert_eq!(
            rows.0.lock().unwrap().len(),
            1,
            "nothing missing reads nothing"
        );
    }
}
