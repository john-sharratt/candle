//! A [`BeliefArena`] whose statistics launches are computed on the host from
//! their definitions — what the learner's tests fold against, and count the
//! launches of. Every token is kept (`Keep::All`); any other launch refuses.
//!
//! A reading is the scan's shape reading ([`shape`]) under this process's
//! parameters; a case's best is kept as its order-preserving word and the sums
//! in two's complement, as the scan keeps them.

use std::cell::Cell;

use candle::Result;
use candle_kernels::provenance::BdpStats;

use crate::provenance::gallery_arena::{BeliefArena, PagedSegment, TokenStats, TokenVotes};
use crate::provenance::sig_v2::dot::shape;
use crate::provenance::sig_v2::{active_params, SigParams};
use crate::provenance::{ProbeRows, SigRecord, SIG_LAYERS};

/// See the module documentation.
#[derive(Default)]
pub(crate) struct HostArena {
    /// Statistics launches answered.
    pub launches: Cell<usize>,
}

/// The order-preserving word of a reading.
fn word(x: i32) -> u32 {
    (x as u32) ^ 0x8000_0000
}

/// One probe token's statistics at signed layer `l` against `segment`, its
/// cases reported from `case_base`.
fn stats_of(
    params: &SigParams,
    q: &ProbeRows,
    l: usize,
    segment: &PagedSegment,
    case_base: i32,
) -> (BdpStats, u64) {
    let mut best = vec![0u32; segment.n_cases];
    let (mut sum, mut sumsq, mut n) = (0u64, 0u64, 0u64);
    for w in &segment.windows {
        if w.case >= segment.n_cases {
            continue;
        }
        let toks = w.turn.with_decoded(<[SigRecord]>::to_vec);
        for t in toks.get(w.start..w.end.min(toks.len())).unwrap_or(&[]) {
            let x = shape(params, q, t, l);
            best[w.case] = best[w.case].max(word(x));
            sum = sum.wrapping_add(x as i64 as u64);
            sumsq += (i64::from(x) * i64::from(x)) as u64;
            n += 1;
        }
    }
    let (mut a1, mut a2, mut c1, mut c2) = (0u32, 0u32, -1i32, -1i32);
    for (c, &m) in best.iter().enumerate() {
        if m > a1 {
            (a2, c2) = (a1, c1);
            (a1, c1) = (m, c as i32);
        } else if m > a2 {
            (a2, c2) = (m, c as i32);
        }
    }
    let stats = BdpStats {
        a1,
        c1: if c1 < 0 { -1 } else { case_base + c1 },
        a2,
        c2: if c2 < 0 { -1 } else { case_base + c2 },
        sum,
        sumsq,
    };
    (stats, n)
}

impl BeliefArena for HostArena {
    fn n_groups(&self) -> usize {
        SIG_LAYERS
    }

    fn scan_weighted(
        &self,
        _: &[PagedSegment],
        _: &[&[ProbeRows]],
        _: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        Err(candle::Error::Msg(
            "the host arena answers statistics only".into(),
        ))
    }

    fn scan_segment_weighted(
        &self,
        _: &[PagedSegment],
        _: &[&[ProbeRows]],
        _: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        Err(candle::Error::Msg(
            "the host arena answers statistics only".into(),
        ))
    }

    fn scan_votes(&self, _: &[PagedSegment], _: &[&[ProbeRows]]) -> Result<TokenVotes> {
        Err(candle::Error::Msg(
            "the host arena answers statistics only".into(),
        ))
    }

    fn scan_stats(&self, segments: &[PagedSegment], probes: &[&[ProbeRows]]) -> Result<TokenStats> {
        self.launches.set(self.launches.get() + 1);
        let params = active_params().expect("the learner's tests publish their parameters");
        let groups: Vec<usize> = segments
            .iter()
            .fold(segments[0].groups, |g, s| g.union(s.groups))
            .iter()
            .collect();
        let mut rows = Vec::new();
        let mut seg_tokens = vec![0u64; segments.len()];
        let mut per_probe = Vec::new();
        for probe in probes {
            per_probe.push(probe.len());
            for q in *probe {
                for &g in &groups {
                    let mut base = 0i32;
                    for (s, seg) in segments.iter().enumerate() {
                        let (row, n) = stats_of(params, q, g, seg, base);
                        rows.push(row);
                        seg_tokens[s] = n;
                        base += seg.n_cases as i32;
                    }
                }
            }
        }
        Ok(TokenStats {
            rows,
            per_probe,
            groups,
            seg_tokens,
        })
    }
}
