//! Pages a launch reads without the gallery holding them: the selection's
//! phases 2 and 3 read the turns phase 1 kept, and the lock reads a turn the
//! gallery holds under a wider keep than the lock's
//! (`docs/provenance_selection_v2.md` §9.10, §9.11).
//!
//! A staged page is laid exactly as a resident one ([`transpose_into`]) — or,
//! for phase 3, is a turn's K page as the host laid it — and copied into the
//! launch's own carve of the wave thread's transient tier ([`Transient`]), so
//! it costs the card nothing once the launch returns and never widens what the
//! gallery holds. A launch over more than [`STAGE_BYTES`] of pages runs in
//! chunks of whole turns ([`chunks`]); each turn's answer is its own, so the
//! chunks' answers are the one launch's.

use std::ops::Range;
use std::sync::Arc;

use candle::cuda_backend::cudarc::driver::result::memcpy_htod_async;
use candle::cuda_backend::cudarc::driver::CudaStream;
use candle::{step_pool, CudaDevice, Result};
use rayon::prelude::*;

use super::dedup::KeepMask;
use super::groups::GroupSet;
use super::pages::{page_words, pages_for, transpose_into};
use super::turn_sigs::TurnSigs;

/// Bytes of pages one launch stages at most, before it runs in chunks.
pub(super) const STAGE_BYTES: usize = 256 << 20;

/// Bytes of one staged page: every signed layer, then the header strip.
pub(super) fn page_bytes(layers: usize) -> usize {
    page_words(GroupSet::all(layers)) * std::mem::size_of::<u64>()
}

/// The turns of `sizes` (bytes each) cut into runs of whole turns of at most
/// `limit` bytes, in order; a turn alone past the limit is its own run.
pub(super) fn chunks(sizes: &[usize], limit: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < sizes.len() {
        let mut end = at;
        let mut sum = 0usize;
        while end < sizes.len() && (end == at || sum + sizes[end] <= limit) {
            sum += sizes[end];
            end += 1;
        }
        out.push(at..end);
        at = end;
    }
    out
}

/// Each turn's page addresses when `pages[t]` pages are laid end to end from
/// `base`, `page` bytes apart.
pub(super) fn page_addrs(base: u64, pages: &[usize], page: usize) -> Vec<Vec<u64>> {
    let mut at = base;
    pages
        .iter()
        .map(|&n| {
            (0..n)
                .map(|_| {
                    let a = at;
                    at += page as u64;
                    a
                })
                .collect()
        })
        .collect()
}

/// The pages of `turns` — each one's tokens its mask keeps, every one of
/// `layers` signed layers — laid end to end on the host as [`page_addrs`]
/// places them.
pub(super) fn lay_pages(turns: &[(TurnSigs<'_>, Arc<KeepMask>)], layers: usize) -> Vec<u64> {
    let groups = GroupSet::all(layers);
    let stride = page_words(groups);
    let counts: Vec<usize> = turns.iter().map(|(_, m)| pages_for(m.kept())).collect();
    let mut host = vec![0u64; counts.iter().sum::<usize>() * stride];
    let mut parts: Vec<&mut [u64]> = Vec::with_capacity(turns.len());
    let mut rest: &mut [u64] = &mut host;
    for &n in &counts {
        let (part, tail) = rest.split_at_mut(n * stride);
        parts.push(part);
        rest = tail;
    }
    step_pool::run(|| {
        parts
            .into_par_iter()
            .zip(turns.par_iter())
            .for_each(|(part, (sigs, mask))| {
                transpose_into(&sigs.record_bytes(), mask, groups, stride, part);
            });
    });
    host
}

/// Copy `words` to `at` on `stream`, ahead of the launch that reads them on the
/// same stream.
///
/// # Safety
/// `at..at + size_of_val(words)` must be device memory the caller owns until
/// that launch has run.
pub(super) unsafe fn upload<T: Copy>(
    dev: &CudaDevice,
    stream: &Arc<CudaStream>,
    at: u64,
    words: &[T],
) -> Result<()> {
    if words.is_empty() {
        return Ok(());
    }
    // A raw driver copy on a raw stream: this thread needs the context current.
    dev.bind_to_thread()?;
    // SAFETY: the caller's range; a pageable source is staged before the call
    // returns.
    unsafe {
        memcpy_htod_async(at, words, stream.cu_stream())
            .map_err(|e| candle::Error::Msg(format!("staged pages H2D: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Turns go in runs of whole turns within the limit**: 40, 50, 30 and 70
    /// bytes under 100 are [0, 1] and [2, 3]; a turn alone past the limit is
    /// its own run; none, none.
    #[test]
    fn turns_go_in_runs_within_the_limit() {
        assert_eq!(chunks(&[40, 50, 30, 70], 100), vec![0..2, 2..4]);
        assert_eq!(chunks(&[120, 10, 95], 100), vec![0..1, 1..2, 2..3]);
        assert!(chunks(&[], 100).is_empty());
    }

    /// **Pages lie end to end**: turns of 2, 0 and 1 pages of 8,192 bytes from
    /// 0x10000 stand at 0x10000 and 0x12000, nowhere, and 0x14000.
    #[test]
    fn pages_lie_end_to_end() {
        assert_eq!(
            page_addrs(0x10000, &[2, 0, 1], 8192),
            vec![vec![0x10000, 0x12000], vec![], vec![0x14000]]
        );
    }

    /// **A staged page is a resident page's size**: three signed layers are
    /// 8,192 bytes a page, 256 a token.
    #[test]
    fn a_staged_page_is_eight_kilobytes() {
        assert_eq!(page_bytes(3), 8192);
    }
}
