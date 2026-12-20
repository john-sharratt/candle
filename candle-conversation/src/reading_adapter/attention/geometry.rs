//! How a corrected row's sealed K and V sit against its fresh ones, un-rotated
//! (`docs/kv_reading_adapter.md` §5.4): a turn of the row or a stretch of it,
//! in which band of dims the displacement lies, and how much of it each
//! section shares.

use super::query::Section;
use super::rope::{Band, Rotary};
use super::rows::HeadRows;
use super::tally::Tally;

/// Tally every head's corrected rows: fresh `kf`, `vf` against sealed `ks`,
/// `vs`, all in the corrected rows' order, `sections` placing them by
/// [`Section::sealed_first`].
pub fn row_geometry(
    rotary: &Rotary,
    kf: &HeadRows,
    ks: &HeadRows,
    vf: &HeadRows,
    vs: &HeadRows,
    sections: &[Section],
) -> Tally {
    let mut t = Tally::default();
    let d = rotary.head_dim();
    let bands = rotary.bands();
    for h in 0..kf.rows.len() {
        for (side, fresh, sealed) in [("k", kf, ks), ("v", vf, vs)] {
            let (mut delta_e, mut fresh_e) = (0.0, 0.0);
            let mut delta_band = [0.0; 3];
            let mut fresh_band = [0.0; 3];
            let mut common_e = 0.0;
            for sec in sections {
                let n = sec.rows.len();
                let mut mean = vec![0.0; d];
                for r in sec.sealed_first..sec.sealed_first + n {
                    let (a, b) = (fresh.row(h, r), sealed.row(h, r));
                    let (na, nb) = (norm(a), norm(b));
                    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                    t.add(&format!("{side}.norm_ratio"), nb / na);
                    t.add(&format!("{side}.cos"), dot / (na * nb));
                    for i in 0..d {
                        let dd = b[i] - a[i];
                        delta_e += dd * dd;
                        fresh_e += a[i] * a[i];
                        delta_band[bands[i].index()] += dd * dd;
                        fresh_band[bands[i].index()] += a[i] * a[i];
                        mean[i] += dd / n as f64;
                    }
                }
                common_e += n as f64 * mean.iter().map(|x| x * x).sum::<f64>();
            }
            if delta_e > 0.0 && fresh_e > 0.0 {
                t.add(&format!("{side}.rel"), (delta_e / fresh_e).sqrt());
                t.add(&format!("{side}.common_share"), common_e / delta_e);
                if side == "k" {
                    for b in Band::ALL {
                        t.add(
                            &format!("k.dshare.{}", b.name()),
                            delta_band[b.index()] / delta_e,
                        );
                        t.add(
                            &format!("k.eshare.{}", b.name()),
                            fresh_band[b.index()] / fresh_e,
                        );
                    }
                }
            }
        }
    }
    t
}

fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A stretch is told from a turn, and a shared shift from spread**: one
    /// head of 2 flat dims, one section of two rows; the sealed rows are the
    /// fresh ones doubled, so the norm ratio is 2, the cosine 1, the relative
    /// displacement 1, and the displacement (the fresh rows themselves, (1, 0)
    /// and (0, 1)) shares its mean (½, ½) for half its energy.
    #[test]
    fn a_stretch_is_told_from_a_turn() {
        let r = Rotary::new(0, 10000.0, 2).unwrap();
        let rows = |v: Vec<f64>| HeadRows {
            head_dim: 2,
            rows: vec![v],
        };
        let f = rows(vec![1.0, 0.0, 0.0, 1.0]);
        let s = rows(vec![2.0, 0.0, 0.0, 2.0]);
        let sections = [Section {
            rows: 10..12,
            sealed_first: 0,
            needle: false,
        }];
        let t = row_geometry(&r, &f, &s, &f, &f, &sections);
        assert_eq!(t.mean("k.norm_ratio"), Some(2.0));
        assert_eq!(t.mean("k.cos"), Some(1.0));
        assert_eq!(t.mean("k.rel"), Some(1.0));
        assert_eq!(t.mean("k.common_share"), Some(0.5));
        assert_eq!(t.mean("k.dshare.flat"), Some(1.0));
        // V did not move: its ratio and cosine are 1, and no share is taken.
        assert_eq!(t.mean("v.norm_ratio"), Some(1.0));
        assert_eq!(t.mean("v.rel"), None);
    }
}
