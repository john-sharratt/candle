//! The public entry points of the paged belief scan: the weighted scan, the raw
//! votes, and the statistics mode.
//!
//! `scan_weighted` ensures residency, builds or reuses the index, launches the
//! version-2 kernel and tallies, giving one vote vector per probe.

use super::*;

impl GalleryArena {
    /// Paged belief scan over the resident gallery. Ensures residency, builds the
    /// index, launches the scan, and tallies — one per-case vote vector per
    /// probe.
    pub fn scan_weighted(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        group_weights: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        self.scan_weighted_impl(segments, probes, &every(segments, group_weights))
    }

    /// [`Self::scan_weighted`] with each segment's signed layers weighed by its
    /// own `segment_weights[s]` — one launch, the weights applied in the tally.
    pub fn scan_segment_weighted(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        segment_weights: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        if segment_weights.len() != segments.len() {
            return Err(candle::Error::Msg(format!(
                "paged scan: {} segment weightings for {} segments",
                segment_weights.len(),
                segments.len()
            )));
        }
        self.scan_weighted_impl(segments, probes, segment_weights)
    }

    /// Every probe token's raw vote in every signed layer and segment, before
    /// the needle gate and the tally — one launch. For an offline harness that
    /// weighs, gates and folds the same votes under many settings; the live
    /// scan is [`Self::scan_weighted`].
    pub fn scan_votes(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
    ) -> Result<TokenVotes> {
        self.with_index(segments, |idx, weighed| {
            self.token_votes(idx, weighed, probes)
                .map(|(votes, _)| votes)
        })
    }

    /// Every probe token's statistics in every segment, in each signed layer
    /// the segments weigh — the statistics mode
    /// (`docs/incremental_chunk_exclusion.md` §4.5): what its vote is made of,
    /// for a caller merging scans of parts of a gallery itself.
    ///
    /// **The index is the one the live scans' cache holds for the segments.** A
    /// learner scans each slice of a gallery once per chunk of its probes, so
    /// the slice's index is built for the first chunk and reused, its turns
    /// checked current, by every later one; once the learner moves on it
    /// idles out of the cache like any other.
    pub fn scan_stats(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
    ) -> Result<TokenStats> {
        let dev = match self.device() {
            Device::Cuda(d) => d,
            _ => return Err(candle::Error::Msg("paged scan requires CUDA".into())),
        };
        self.with_index(segments, |idx, _| self.stats_of(dev, idx, probes))
    }

    pub(super) fn scan_weighted_impl(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        segment_weights: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        self.with_index(segments, |idx, weighed| {
            self.launch_paged(idx, weighed, probes, segment_weights)
        })
    }
}
