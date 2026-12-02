//! The host reference for the statistics that the scan's kernels produce.
//!
//! `host_stats` computes, for one probe token and signed layer, the best reading
//! of each case, the leading and runner-up cases, and the sum and sum of squares
//! of the readings, from the CPU reference ([`case_stats`]). A window whose case
//! is out of range is not scanned. The arena's scan is therefore tested against
//! the definition, not against another kernel. Turns and probes are built from
//! seeds, so a probe drawn from a gallery token's seed finds that token.

use super::*;

#[cfg(test)]
pub(super) mod tests {

    use super::*;

    use crate::provenance::sig_v2::fixtures::{seeded_record, seeded_rows};
    use crate::provenance::sig_v2::models::qwen4exp;
    use crate::provenance::sig_v2::scan_ref::{case_stats, enc, CaseStats};
    use crate::provenance::SigRecord;

    /// A turn of `n` tokens, seeded from `from` on.
    pub(in super::super) fn turn(from: u64, n: usize) -> Vec<SigRecord> {
        (0..n as u64).map(|t| seeded_record(from + t)).collect()
    }

    /// Probe rows for the seeds `seeds`.
    pub(in super::super) fn probe(seeds: &[u64]) -> Vec<ProbeRows> {
        seeds.iter().map(|&s| seeded_rows(s)).collect()
    }

    pub(in super::super) fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Each case's statistics for probe token `q` at signed layer `l` over
    /// `segment`'s windows (`None` for a case with no token), and the cases
    /// that have one, best first, the lower case first on a tie. A window whose
    /// case is out of range is not scanned.
    fn ranked(
        q: &ProbeRows,
        l: usize,
        segment: &PagedSegment,
    ) -> (Vec<Option<CaseStats>>, Vec<usize>) {
        let decoded: Vec<(usize, Vec<SigRecord>, usize, usize)> = segment
            .windows
            .iter()
            .filter(|w| w.case < segment.n_cases)
            .map(|w| {
                (
                    w.case,
                    w.turn.with_decoded(<[SigRecord]>::to_vec),
                    w.start,
                    w.end,
                )
            })
            .collect();
        let gallery: Vec<(usize, &SigRecord)> = decoded
            .iter()
            .flat_map(|(c, toks, s, e)| toks[*s..(*e).min(toks.len())].iter().map(|r| (*c, r)))
            .collect();
        let stats = case_stats(&qwen4exp::params(), q, l, &gallery, segment.n_cases);
        let mut order: Vec<usize> = (0..segment.n_cases)
            .filter(|&c| stats[c].is_some())
            .collect();
        order.sort_by(|&a, &b| {
            let (x, y) = (stats[a].unwrap().max, stats[b].unwrap().max);
            y.cmp(&x).then(a.cmp(&b))
        });
        (stats, order)
    }

    /// The statistics probe token `q` has at signed layer `l` against
    /// `segment`'s windows, from the reference: each case's best reading as
    /// its order-preserving word, the leading and runner-up cases (best first,
    /// the lower case first on a tie), and the reading sum (two's complement)
    /// and sum of squares over every token scanned.
    pub(in super::super) fn host_stats(
        q: &ProbeRows,
        l: usize,
        segment: &PagedSegment,
        case_base: i32,
    ) -> BdpStats {
        let (stats, order) = ranked(q, l, segment);
        let at = |i: usize| {
            order.get(i).map_or((0, -1), |&c| {
                (enc(stats[c].unwrap().max), case_base + c as i32)
            })
        };
        let ((a1, c1), (a2, c2)) = (at(0), at(1));
        let sum: i64 = stats.iter().flatten().map(|s| s.sum).sum();
        let sumsq: u64 = stats.iter().flatten().map(|s| s.sumsq).sum();
        BdpStats {
            a1,
            c1,
            a2,
            c2,
            sum: sum as u64,
            sumsq,
        }
    }

    /// The votes probe token `q` casts at signed layer `l` in `segment`, best
    /// first, from the reference: its law's best `top_k` cases (global, from
    /// `case_base`), each `z × margin` over the next case's reading — over the
    /// segment's mean where there is no next case — in the kernel's float
    /// arithmetic.
    pub(in super::super) fn host_votes(
        q: &ProbeRows,
        l: usize,
        segment: &PagedSegment,
        case_base: i32,
    ) -> Vec<(i32, f32)> {
        let (stats, order) = ranked(q, l, segment);
        let n_gal: usize = segment
            .windows
            .iter()
            .filter(|w| w.case < segment.n_cases)
            .map(|w| w.end.min(w.turn.len()) - w.start)
            .sum();
        if order.is_empty() || n_gal == 0 {
            return Vec::new();
        }
        let k = segment.law.top_k;
        let sum: i64 = stats.iter().flatten().map(|s| s.sum).sum();
        let sumsq: u64 = stats.iter().flatten().map(|s| s.sumsq).sum();
        let n = n_gal as f32;
        let mean = sum as f32 / n;
        let var = (sumsq as f32 / n - mean * mean).max(1e-6);
        let floor = order.get(k).map(|&c| stats[c].unwrap().max);
        order
            .iter()
            .take(k)
            .map(|&c| {
                let a = stats[c].unwrap().max;
                let z = ((a as f32 - mean) / var.sqrt()).max(0.0);
                let margin = match floor {
                    Some(f) => (a - f) as f32,
                    None => a as f32 - mean,
                };
                (case_base + c as i32, z * margin)
            })
            .collect()
    }
}
