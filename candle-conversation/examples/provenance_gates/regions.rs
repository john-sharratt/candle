//! A file read by its best region rather than its whole content.
//!
//! A probe's best agreement with a stretch of content — each probe token's
//! best agreement with any of its tokens, averaged
//! ([`crate::cal_compare::best_agreement`]) — rises with the stretch's
//! length: more tokens are more chances at a high best. Taken over a whole
//! section it ranks files partly by their size, and the probe's tokens may
//! each find their best in a different, unrelated line. Taken over a window
//! sliding along the section, every window is the same size, and the file's
//! best window is the one region where the probe's tokens meet the content
//! together. A window's best never exceeds its section's, so the two are
//! compared by how they rank files, not by value.

use candle_conversation::provenance::WideQSig;

use crate::cal_compare::best_agreement;
use crate::region_profile::windows;

/// Tokens in a region, and the step between regions.
pub const WINDOW: usize = 64;
pub const STRIDE: usize = 32;

/// A file's best agreement with `probe`: over its best whole section, and
/// over its best region.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Reach {
    pub whole: f32,
    pub region: f32,
}

/// `probe` against `sections`, whole and by region.
pub fn reach(probe: &[WideQSig], sections: &[Vec<WideQSig>]) -> Reach {
    let mut out = Reach::default();
    for s in sections {
        out.whole = out.whole.max(best_agreement(probe, s));
        for (a, b) in windows(s.len(), WINDOW, STRIDE) {
            out.region = out.region.max(best_agreement(probe, &s[a..b]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(w: u64) -> WideQSig {
        WideQSig {
            n_heads: 1,
            words: vec![w],
        }
    }

    /// **Matches far apart count whole but not in one region**: a probe whose
    /// two tokens each match exactly, 150 tokens apart, reads 1.0 over the
    /// section but only one of them in any 64-token window.
    #[test]
    fn matches_far_apart_count_whole_not_by_region() {
        let probe = vec![sig(0), sig(u64::MAX)];
        // 200 tokens at half agreement with both; exact matches at 20, 170.
        let mut section: Vec<WideQSig> = (0..200).map(|_| sig(0xFFFF_FFFF)).collect();
        section[20] = sig(0);
        section[170] = sig(u64::MAX);
        let r = reach(&probe, &[section.clone()]);
        assert_eq!(r.whole, 1.0);
        assert_eq!(r.region, (1.0 + 0.5) / 2.0);
        // Together in one window, the region reads them both.
        section[60] = sig(u64::MAX);
        assert_eq!(reach(&probe, &[section]).region, 1.0);
        assert_eq!(reach(&probe, &[]), Reach::default());
    }
}
