//! A competition's scores read as robust z-scores among the scores of their
//! own probe, put on the band, and cut to a bounded pool
//! (`docs/provenance_selection_v2.md` §4.5).
//!
//! Nothing is learned ahead of a probe: every score is read against the other
//! candidates' scores on the same probe, `(x − median) / (1.4826 · MAD)` over
//! the candidates that scored above zero. A median and a median absolute
//! deviation, not a mean and a standard deviation, so a handful of loud
//! candidates does not move the bar the rest are read against.
//!
//! **By kind.** Files of a workspace compete with its documents, and a
//! document scores on nearly every natural-language question, so each file is
//! read among the scoring files of its own kind (its extension): a document and
//! a source file then meet on equal terms with no weight set by hand. A
//! competition whose candidates have no extension — tools, dialogue, npcd's
//! groups — reads every candidate among all of them.
//!
//! **Small samples.** A kind with fewer than [`MIN_SAMPLE`] scoring candidates
//! is read against the scoring candidates of every kind together, the
//! competition it would be in with no kinds at all. A whole competition with
//! fewer than [`MIN_SAMPLE`] scoring candidates has no z: every band value is
//! 0, so too little evidence clears no gate, and its pool is the top
//! [`Pool::min`] by raw score.
//!
//! The z goes onto the band through the normal tail, `1000 × −ln P(Z ≥ z) /
//! ln 100`: 1000 is "1 in 100", a candidate at its kind's median reads about
//! 150, and a score of no evidence reads 0, below every scoring candidate.

use std::cmp::Ordering;

/// The fewest scoring candidates a reference set reads a z from: a kind
/// smaller than this is read against every kind, and a competition smaller
/// than this has no z.
pub const MIN_SAMPLE: usize = 8;

/// `1 / Φ⁻¹(3/4)`: the factor that makes a normal sample's MAD estimate its
/// standard deviation.
const MAD_TO_SD: f64 = 1.4826;

/// `√(π/2)`: the factor that makes a normal sample's mean absolute deviation
/// estimate its standard deviation — the spread read when the MAD is 0
/// because at least half the sample sits on its median.
const MEAN_AD_TO_SD: f64 = 1.253_314_137_315_500_3;

/// A competition's pool: every candidate whose z reaches [`Self::z_cut`],
/// never fewer than [`Self::min`] nor more than [`Self::max`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pool {
    /// The z a candidate's score must reach to enter the pool.
    pub z_cut: f64,
    /// The fewest candidates the pool holds: the top `min` when fewer reach
    /// the cut. A flat distribution never yields three candidates.
    pub min: usize,
    /// The most candidates the pool holds: the top `max` when more reach the
    /// cut. A spiky one never yields three thousand.
    pub max: usize,
}

impl Pool {
    /// Every competition's pool: from the median up (`z ≥ 0`), at least 30
    /// candidates and at most 300 — 84% of questions held an answer within
    /// 300 on the version-1 signatures (`docs/provenance_selection_v2.md`
    /// §4.5). The cut is lowered from here as the sweep shows where recall
    /// stops paying (§10).
    pub const START: Pool = Pool {
        z_cut: 0.0,
        min: 30,
        max: 300,
    };
}

/// Each of `raw`'s scores as a robust z on the band. `kinds[i]`, when given,
/// is score `i`'s kind; without kinds every candidate is one kind. A score at
/// or below 0 reads 0, and so does every score of a competition with fewer
/// than [`MIN_SAMPLE`] scoring candidates.
pub fn robust_band<K: AsRef<str>>(raw: &[f32], kinds: Option<&[K]>) -> Vec<f32> {
    let scoring: Vec<f64> = raw
        .iter()
        .filter(|&&x| x > 0.0)
        .map(|&x| x as f64)
        .collect();
    if scoring.len() < MIN_SAMPLE {
        return vec![0.0; raw.len()];
    }
    let all = Spread::of(scoring);
    let kind_spread = |kind: &str| -> Spread {
        let Some(kinds) = kinds else {
            return all;
        };
        let own: Vec<f64> = raw
            .iter()
            .zip(kinds)
            .filter(|(&x, k)| x > 0.0 && k.as_ref() == kind)
            .map(|(&x, _)| x as f64)
            .collect();
        if own.len() >= MIN_SAMPLE {
            Spread::of(own)
        } else {
            all
        }
    };
    let mut spreads: Vec<(&str, Spread)> = Vec::new();
    raw.iter()
        .enumerate()
        .map(|(i, &x)| {
            if x <= 0.0 {
                return 0.0;
            }
            let kind = kinds.map_or("", |k| k[i].as_ref());
            let spread = match spreads.iter().find(|(k, _)| *k == kind) {
                Some(&(_, s)) => s,
                None => {
                    let s = kind_spread(kind);
                    spreads.push((kind, s));
                    s
                }
            };
            band_of_z(spread.z(x as f64))
        })
        .collect()
}

/// Which candidates enter the pool: those whose `band` value reaches the
/// band of `pool.z_cut`, the top [`Pool::min`] by band when fewer do, the
/// top [`Pool::max`] when more do. A competition with no z (every band 0)
/// pools its top [`Pool::min`] by `raw`. A candidate that scored 0 never
/// enters. Ties go to the earlier candidate.
pub fn pool_of(band: &[f32], raw: &[f32], pool: Pool) -> Vec<bool> {
    let has_z = band.iter().any(|&b| b > 0.0);
    let key = if has_z { band } else { raw };
    let mut order: Vec<usize> = (0..key.len()).filter(|&i| raw[i] > 0.0).collect();
    order.sort_by(|&a, &b| key[b].total_cmp(&key[a]).then(a.cmp(&b)));
    let take = if has_z {
        let cut = band_of_z(pool.z_cut);
        let passing = order.iter().filter(|&&i| band[i] >= cut).count();
        passing.clamp(pool.min, pool.max)
    } else {
        pool.min
    };
    let mut kept = vec![false; key.len()];
    for &i in order.iter().take(take) {
        kept[i] = true;
    }
    kept
}

/// `band` with every candidate outside the pool read as 0: what selection is
/// offered.
pub fn pooled_band(band: &[f32], raw: &[f32], pool: Pool) -> Vec<f32> {
    band.iter()
        .zip(pool_of(band, raw, pool))
        .map(|(&b, kept)| if kept { b } else { 0.0 })
        .collect()
}

/// A reference set's median and spread.
#[derive(Clone, Copy, Debug)]
struct Spread {
    median: f64,
    /// The robust standard deviation: `1.4826 · MAD`, or the scaled mean
    /// absolute deviation when the MAD is 0. 0 when every score is equal.
    sd: f64,
}

impl Spread {
    fn of(mut xs: Vec<f64>) -> Spread {
        let median = median_of(&mut xs);
        let mut dev: Vec<f64> = xs.iter().map(|x| (x - median).abs()).collect();
        let mad = median_of(&mut dev);
        let sd = if mad > 0.0 {
            MAD_TO_SD * mad
        } else {
            MEAN_AD_TO_SD * dev.iter().sum::<f64>() / dev.len() as f64
        };
        Spread { median, sd }
    }

    /// `x`'s z among the set; 0 when the set has no spread.
    fn z(&self, x: f64) -> f64 {
        if self.sd > 0.0 {
            (x - self.median) / self.sd
        } else {
            0.0
        }
    }
}

/// The median of `xs` (the mean of the middle two for an even count),
/// sorting it in place.
fn median_of(xs: &mut [f64]) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = xs.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

/// A path's kind: its file name's extension, or the empty kind for a name
/// with none (a `Makefile`, a dotfile).
pub fn path_kind(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => ext,
        _ => "",
    }
}

/// `z` on the band: `1000 × −ln P(Z ≥ z) / ln 100`, `Z` standard normal. Never
/// below the smallest positive value, so a scoring candidate however far below
/// its kind still reads above one of no evidence.
pub fn band_of_z(z: f64) -> f32 {
    ((1000.0 * -ln_upper_tail(z) / 100f64.ln()) as f32).max(f32::MIN_POSITIVE)
}

/// `ln P(Z ≥ z)` for standard normal `Z`, accurate to a relative 1.2e-7 of the
/// tail and finite however far out `z` is: Chebyshev's `erfc` (Numerical
/// Recipes `erfcc`), taken in logs so a tail far below `f64`'s range does not
/// underflow to `ln 0`. Below the mean it is `ln(1 − P(Z ≥ |z|))`, through
/// `ln_1p` so a tail near 1 keeps its digits.
fn ln_upper_tail(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.5 * a);
    let poly = -1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    // ln erfc(|x|) = ln t − x² + poly; P(Z ≥ |z|) = erfc(|x|) / 2.
    let ln_tail_abs = t.ln() - a * a + poly - std::f64::consts::LN_2;
    if x >= 0.0 {
        ln_tail_abs
    } else {
        (-ln_tail_abs.exp()).ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_KINDS: Option<&[&str]> = None;

    /// **A kind is the file name's extension**; a name with none, or a
    /// dotfile, is the empty kind, whatever the folders are called.
    #[test]
    fn a_kind_is_the_extension() {
        assert_eq!(path_kind("candle/docs/x.md"), "md");
        assert_eq!(path_kind("candle/zend/src/lib.rs"), "rs");
        assert_eq!(path_kind("candle/Makefile"), "");
        assert_eq!(path_kind("candle/.github/x"), "");
        assert_eq!(path_kind("candle/.gitignore"), "");
        assert_eq!(path_kind("a.b/c"), "");
    }

    /// **The band reads a z as a tail**: z 0 is a 1-in-2 tail, `1000 × ln 2 /
    /// ln 100` = 150.5; z 2.326 is 1 in 100, 1000.
    #[test]
    fn the_band_reads_z_as_a_tail() {
        assert_eq!(band_of_z(0.0).round(), 151.0);
        assert!((band_of_z(2.326_348).round() - 1000.0).abs() <= 1.0);
        assert!(band_of_z(-3.0) > 0.0 && band_of_z(-3.0) < 1.0);
        // Far out the tail stays finite and keeps rising.
        assert!(band_of_z(40.0).is_finite() && band_of_z(40.0) > band_of_z(39.0));
    }

    /// **The band rises with z**, from twelve spreads below the median across
    /// the sign change and far into the tail; below that a scoring candidate
    /// still reads above 0.
    #[test]
    fn the_band_is_monotone() {
        let mut last = f32::NEG_INFINITY;
        for i in -240..=800 {
            let b = band_of_z(i as f64 / 20.0);
            assert!(b > last, "band({}) = {b} after {last}", i as f64 / 20.0);
            last = b;
        }
        assert!(band_of_z(-80.0) > 0.0);
    }

    /// **The z is the median and MAD's**: scores 1..=9 have median 5 and MAD
    /// 2, so 9 reads `(9 − 5) / (1.4826 · 2)` and 5 reads z 0.
    #[test]
    fn the_z_is_read_from_the_median_and_mad() {
        let raw: Vec<f32> = (1..=9).map(|x| x as f32).collect();
        let got = robust_band(&raw, NO_KINDS);
        assert_eq!(got[8], band_of_z(4.0 / (1.4826 * 2.0)));
        assert_eq!(got[4], band_of_z(0.0));
        assert_eq!(got[0], band_of_z(-4.0 / (1.4826 * 2.0)));
    }

    /// **A loud handful does not move the bar**: two scores of 1,000 among
    /// 1..=9 leave the median at 6 and the MAD at 3, so 9 still reads z
    /// `3 / (1.4826 · 3)`, where a mean and SD would have read it below the
    /// mean.
    #[test]
    fn a_loud_handful_does_not_move_the_bar() {
        let mut raw: Vec<f32> = (1..=9).map(|x| x as f32).collect();
        raw.extend([1000.0, 1000.0]);
        let got = robust_band(&raw, NO_KINDS);
        assert_eq!(got[8], band_of_z(3.0 / (1.4826 * 3.0)));
        assert!(got[8] > band_of_z(0.0));
    }

    /// **A MAD of 0 falls back to the mean absolute deviation**: five scores
    /// of 4 and three of 12 have MAD 0; their mean absolute deviation from
    /// the median 4 is 3, so 12 reads `8 / (1.2533 · 3)`. Every score equal
    /// reads z 0.
    #[test]
    fn a_zero_mad_falls_back_to_the_mean_deviation() {
        let raw = [4.0, 4.0, 4.0, 4.0, 4.0, 12.0, 12.0, 12.0];
        let got = robust_band(&raw, NO_KINDS);
        assert_eq!(got[5], band_of_z(8.0 / (MEAN_AD_TO_SD * 3.0)));
        assert_eq!(got[0], band_of_z(0.0));
        let flat = robust_band(&[7.0; 8], NO_KINDS);
        assert!(flat.iter().all(|&b| b == band_of_z(0.0)));
    }

    /// **A kind of at least the sample is read against itself**: eight
    /// documents at 2..=16 and eight code files at 1..=8 — the documents
    /// twice as loud, a scale floating point carries exactly — meet at the
    /// same band rank for rank, and a score of no evidence reads 0.
    #[test]
    fn a_large_kind_is_read_against_its_own() {
        let mut raw = Vec::new();
        let mut kinds = Vec::new();
        for i in 1..=MIN_SAMPLE {
            raw.push(2.0 * i as f32);
            kinds.push("md");
            raw.push(i as f32);
            kinds.push("rs");
        }
        raw.push(0.0);
        kinds.push("rs");
        let got = robust_band(&raw, Some(&kinds));
        for i in 0..MIN_SAMPLE {
            assert_eq!(got[2 * i], got[2 * i + 1], "rank {i} meets across kinds");
        }
        // 1..=8: median 4.5, MAD 2.
        assert_eq!(got[15], band_of_z(3.5 / (1.4826 * 2.0)));
        assert_eq!(*got.last().unwrap(), 0.0);
    }

    /// **A kind under the sample is read against every kind's**: a lone
    /// `Makefile` at 30 among eight documents at 1..=8 reads against all nine
    /// scores — median 5, MAD 2 — where alone it would read z 0.
    #[test]
    fn a_small_kind_is_read_against_every_kind() {
        let mut raw: Vec<f32> = (1..=8).map(|x| x as f32).collect();
        let mut kinds = vec!["md"; 8];
        raw.push(30.0);
        kinds.push("");
        let got = robust_band(&raw, Some(&kinds));
        assert_eq!(got[8], band_of_z(25.0 / (1.4826 * 2.0)));
        // The documents are a kind of eight: read against themselves.
        assert_eq!(got[7], band_of_z(3.5 / (1.4826 * 2.0)));
    }

    /// **A competition under the sample has no z**: seven scoring candidates
    /// all read 0, however far one stands out.
    #[test]
    fn a_small_competition_has_no_z() {
        let raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 900.0, 0.0];
        assert_eq!(robust_band(&raw, NO_KINDS), vec![0.0; 8]);
    }

    /// **The pool takes every candidate past the cut, bounded**: with a cut
    /// at z 0 it takes the upper half of forty scoring candidates (20 at or
    /// above the median), raised to the minimum of 30; and the top 300 of
    /// 1,000 when 500 pass.
    #[test]
    fn the_pool_is_the_cut_bounded() {
        let raw: Vec<f32> = (1..=40).map(|x| x as f32).collect();
        let band = robust_band(&raw, NO_KINDS);
        let kept = pool_of(&band, &raw, Pool::START);
        assert_eq!(kept.iter().filter(|&&k| k).count(), 30);
        assert!(kept[39] && kept[10] && !kept[9], "the top 30 by score");

        let raw: Vec<f32> = (1..=1000).map(|x| x as f32).collect();
        let band = robust_band(&raw, NO_KINDS);
        let kept = pool_of(&band, &raw, Pool::START);
        assert_eq!(kept.iter().filter(|&&k| k).count(), 300);
        assert!(kept[999] && kept[700] && !kept[699]);
    }

    /// **A cut above the minimum keeps exactly the candidates past it**: of
    /// 1..=100 with the cut at z 1 — median 50.5, MAD 25, so 87.6 — the
    /// thirteen from 88 up enter, raised to a minimum of 10 they already
    /// exceed.
    #[test]
    fn a_cut_keeps_what_reaches_it() {
        let raw: Vec<f32> = (1..=100).map(|x| x as f32).collect();
        let band = robust_band(&raw, NO_KINDS);
        let pool = Pool {
            z_cut: 1.0,
            min: 10,
            max: 300,
        };
        let kept = pool_of(&band, &raw, pool);
        let ids: Vec<usize> = (0..100).filter(|&i| kept[i]).collect();
        assert_eq!(ids, (87..100).collect::<Vec<_>>());
    }

    /// **A competition with no z pools its top minimum by raw score**, and a
    /// candidate of no evidence never enters.
    #[test]
    fn no_z_pools_the_top_by_raw() {
        let raw = [5.0, 0.0, 9.0, 1.0];
        let band = robust_band(&raw, NO_KINDS);
        let pool = Pool {
            z_cut: 0.0,
            min: 2,
            max: 300,
        };
        assert_eq!(pool_of(&band, &raw, pool), vec![true, false, true, false]);
        let pool = Pool { min: 30, ..pool };
        assert_eq!(pool_of(&band, &raw, pool), vec![true, false, true, true]);
    }

    /// **Outside the pool reads 0**: of 1..=100 cut at z 1, the thirteen
    /// kept keep their band and the rest read 0.
    #[test]
    fn outside_the_pool_reads_zero() {
        let raw: Vec<f32> = (1..=100).map(|x| x as f32).collect();
        let band = robust_band(&raw, NO_KINDS);
        let pool = Pool {
            z_cut: 1.0,
            min: 10,
            max: 300,
        };
        let got = pooled_band(&band, &raw, pool);
        assert_eq!(got[99], band[99]);
        assert_eq!(got[87], band[87]);
        assert_eq!(got[86], 0.0);
    }
}
