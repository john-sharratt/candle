//! The scan's per-case statistics on the CPU — the reference the version-2
//! scan kernel (`bdp_v2.cu`) is held to, exactly
//! (`docs/provenance_selection_v2.md` §4.3).
//!
//! For a probe token and a layer, each case's best shape reading over its
//! tokens, and the sum and sum of squares of the readings.

use super::dot::shape;
use super::params::SigParams;
use super::probe::ProbeRows;
use super::record::SigRecord;

/// One case's statistics for one probe token at one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaseStats {
    pub max: i32,
    pub sum: i64,
    pub sumsq: u64,
}

/// Each of `n_cases` cases' statistics, `None` for a case with no token, over
/// `gallery` — each token with its case.
pub fn case_stats(
    params: &SigParams,
    row: &ProbeRows,
    l: usize,
    gallery: &[(usize, &SigRecord)],
    n_cases: usize,
) -> Vec<Option<CaseStats>> {
    let mut out: Vec<Option<CaseStats>> = vec![None; n_cases];
    for &(case, rec) in gallery {
        let x = shape(params, row, rec, l);
        let s = out[case].get_or_insert(CaseStats {
            max: i32::MIN,
            sum: 0,
            sumsq: 0,
        });
        s.max = s.max.max(x);
        s.sum += x as i64;
        s.sumsq += (x as i64 * x as i64) as u64;
    }
    out
}

/// The order-preserving word the kernel keeps a reading as.
pub fn enc(x: i32) -> u32 {
    (x as u32) ^ 0x8000_0000
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The word keeps the order**, and no reading is 0.
    #[test]
    fn the_word_keeps_the_order() {
        assert!(enc(-5) < enc(-4) && enc(-1) < enc(0) && enc(0) < enc(7));
        assert_eq!(enc(0), 0x8000_0000);
        assert_eq!(enc(-130_048), 0x7FFE_0400);
        assert_ne!(enc(-130_048), 0);
    }
}
