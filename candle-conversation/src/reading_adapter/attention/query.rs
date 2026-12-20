//! One reader query against one head's rows, fresh and with the corrected
//! sections' sealed K and V in place of their own
//! (`docs/kv_reading_adapter.md` §5.4).
//!
//! The query's scores `s_j` are taken over every row up to its own position.
//! On a corrected row the sealed K moves the score by `δs_j`; per section that
//! splits into its mean `μ` and the spread `σ` about it. To first order the
//! section's log attention mass moves by `μ + ½σ²`, and its attention
//! concentrates on the rows `δs` raised most, so both are measured, as the
//! masses themselves, by RoPE band and by where a row sits in its section. The
//! output `o = Σ p_j·v_j` is compared fresh against the sealed K, the sealed
//! V, both, and the sealed V with each section's δv replaced by its mean.

use std::ops::Range;

use super::rope::{Band, Rotary};
use super::tally::Tally;

/// Offsets below this count as a section's head.
pub const HEAD_ROWS: usize = 8;

/// Rows from the start of the slot that count as its sink.
pub const SINK_ROWS: usize = 4;

/// Corrected rows a query's spike mass is taken over: the most raised.
pub const SPIKE_ROWS: usize = 8;

/// A corrected section: its rows in the slot's order, the first of them among
/// the sealed rows, and whether it is the draw's needle.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub rows: Range<usize>,
    pub sealed_first: usize,
    pub needle: bool,
}

/// One head of one KV layer: the slot's rows fresh, rotated K and plain V,
/// token-major, and the corrected sections' sealed rows the same way.
pub struct HeadInputs<'a> {
    pub rotary: &'a Rotary,
    pub scale: f64,
    pub k: &'a [f64],
    pub v: &'a [f64],
    pub k_sealed: &'a [f64],
    pub v_sealed: &'a [f64],
    pub sections: &'a [Section],
}

pub(super) fn softmax(s: &[f64]) -> Vec<f64> {
    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

pub(super) fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

pub(super) fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Tally one query `q`, rotated, at slot position `pos`.
pub fn measure_query(inp: &HeadInputs<'_>, q: &[f64], pos: usize, t: &mut Tally) {
    let d = inp.rotary.head_dim();
    let n = (pos + 1).min(inp.k.len() / d);
    let row = |rows: &[f64], j: usize| -> Vec<f64> { rows[j * d..(j + 1) * d].to_vec() };
    let fresh_s: Vec<f64> = (0..n)
        .map(|j| {
            inp.scale
                * inp
                    .rotary
                    .dot_bands(q, &inp.k[j * d..(j + 1) * d])
                    .iter()
                    .sum::<f64>()
        })
        .collect();
    let mut sealed_s = fresh_s.clone();
    // Every corrected row before the query: (slot row, sealed row, offset,
    // section, δs by band).
    let mut moved: Vec<(usize, usize, usize, usize, [f64; 3])> = Vec::new();
    for (si, sec) in inp.sections.iter().enumerate() {
        for j in sec.rows.start..sec.rows.end.min(n) {
            let sr = sec.sealed_first + (j - sec.rows.start);
            let ks = &inp.k_sealed[sr * d..(sr + 1) * d];
            let kf = &inp.k[j * d..(j + 1) * d];
            let a = inp.rotary.dot_bands(q, ks);
            let b = inp.rotary.dot_bands(q, kf);
            let bands = [
                inp.scale * (a[0] - b[0]),
                inp.scale * (a[1] - b[1]),
                inp.scale * (a[2] - b[2]),
            ];
            sealed_s[j] = fresh_s[j] + bands.iter().sum::<f64>();
            moved.push((j, sr, j - sec.rows.start, si, bands));
        }
    }
    if moved.is_empty() {
        return;
    }
    let (pf, pk) = (softmax(&fresh_s), softmax(&sealed_s));
    let mass = |p: &[f64], pick: &dyn Fn(usize) -> bool| -> f64 {
        moved
            .iter()
            .filter(|m| pick(m.3))
            .map(|m| p[m.0])
            .sum::<f64>()
    };
    let needle = |si: usize| inp.sections[si].needle;
    let all = |_: usize| true;
    let other = |si: usize| !inp.sections[si].needle;
    for (name, pick) in [
        ("placed", &all as &dyn Fn(usize) -> bool),
        ("needle", &needle),
        ("other", &other),
    ] {
        let (f, k) = (mass(&pf, pick), mass(&pk, pick));
        if f > 0.0 {
            t.add(&format!("mass.{name}.fresh"), f);
            t.add(&format!("mass.{name}.sealed_k"), k);
            t.add(&format!("logmass.{name}.delta"), k.ln() - f.ln());
        }
    }
    let sink = SINK_ROWS.min(n);
    t.add("mass.sink.fresh", pf[..sink].iter().sum());
    t.add("mass.sink.sealed_k", pk[..sink].iter().sum());

    // δs over the corrected rows, by band, by offset, and per section.
    let ds = |m: &(usize, usize, usize, usize, [f64; 3])| m.4.iter().sum::<f64>();
    let placed_f: f64 = moved.iter().map(|m| pf[m.0]).sum();
    t.add(
        "ds.mean",
        moved.iter().map(ds).sum::<f64>() / moved.len() as f64,
    );
    if placed_f > 0.0 {
        t.add(
            "ds.mean_pi",
            moved.iter().map(|m| pf[m.0] * ds(m)).sum::<f64>() / placed_f,
        );
    }
    t.add(
        "ds.max",
        moved.iter().map(ds).fold(f64::NEG_INFINITY, f64::max),
    );
    let sf_mean = moved.iter().map(|m| fresh_s[m.0]).sum::<f64>() / moved.len() as f64;
    t.add(
        "s.fresh.sd",
        (moved
            .iter()
            .map(|m| (fresh_s[m.0] - sf_mean).powi(2))
            .sum::<f64>()
            / moved.len() as f64)
            .sqrt(),
    );
    // How δs runs with the fresh score: across every corrected row, and
    // within each section about its own means — a contrast lost is a
    // negative slope.
    let fit = |pairs: &[(f64, f64)]| -> Option<(f64, f64)> {
        let n = pairs.len() as f64;
        let (mx, my) = pairs
            .iter()
            .fold((0.0, 0.0), |(a, b), (x, y)| (a + x / n, b + y / n));
        let (sxx, syy, sxy) = pairs.iter().fold((0.0, 0.0, 0.0), |(a, b, c), (x, y)| {
            (
                a + (x - mx).powi(2),
                b + (y - my).powi(2),
                c + (x - mx) * (y - my),
            )
        });
        (sxx > 0.0 && syy > 0.0).then(|| (sxy / sxx, sxy / (sxx * syy).sqrt()))
    };
    let across: Vec<(f64, f64)> = moved.iter().map(|m| (fresh_s[m.0], ds(m))).collect();
    if let Some((slope, corr)) = fit(&across) {
        t.add("ds.vs_fresh.slope", slope);
        t.add("ds.vs_fresh.corr", corr);
    }
    let mut within = Vec::new();
    for si in 0..inp.sections.len() {
        let rows: Vec<(f64, f64)> = across
            .iter()
            .zip(&moved)
            .filter(|(_, m)| m.3 == si)
            .map(|(p, _)| *p)
            .collect();
        if rows.is_empty() {
            continue;
        }
        let n = rows.len() as f64;
        let (mx, my) = rows
            .iter()
            .fold((0.0, 0.0), |(a, b), (x, y)| (a + x / n, b + y / n));
        within.extend(rows.iter().map(|(x, y)| (x - mx, y - my)));
    }
    if let Some((slope, corr)) = fit(&within) {
        t.add("ds.vs_fresh.within_slope", slope);
        t.add("ds.vs_fresh.within_corr", corr);
    }
    for b in Band::ALL {
        let xs: Vec<f64> = moved.iter().map(|m| m.4[b.index()]).collect();
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        let rms = (xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64).sqrt();
        t.add(&format!("ds.band.{}.mean", b.name()), mean);
        t.add(&format!("ds.band.{}.rms", b.name()), rms);
    }
    for (name, head) in [("head", true), ("body", false)] {
        let xs: Vec<f64> = moved
            .iter()
            .filter(|m| (m.2 < HEAD_ROWS) == head)
            .map(ds)
            .collect();
        if !xs.is_empty() {
            let mean = xs.iter().sum::<f64>() / xs.len() as f64;
            let rms = (xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64).sqrt();
            t.add(&format!("ds.{name}.mean"), mean);
            t.add(&format!("ds.{name}.rms"), rms);
        }
    }
    for si in 0..inp.sections.len() {
        let xs: Vec<f64> = moved.iter().filter(|m| m.3 == si).map(ds).collect();
        if xs.len() < 2 {
            continue;
        }
        let mu = xs.iter().sum::<f64>() / xs.len() as f64;
        let var = xs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / xs.len() as f64;
        let tag = if inp.sections[si].needle {
            "needle"
        } else {
            "other"
        };
        t.add(&format!("ds.section.{tag}.mu"), mu);
        t.add(&format!("ds.section.{tag}.sigma"), var.sqrt());
        t.add(&format!("ds.section.{tag}.half_var"), var / 2.0);
    }

    // The most raised rows' share, fresh and sealed.
    let mut by_ds: Vec<&(usize, usize, usize, usize, [f64; 3])> = moved.iter().collect();
    by_ds.sort_by(|a, b| ds(b).total_cmp(&ds(a)));
    let spike: Vec<usize> = by_ds.iter().take(SPIKE_ROWS).map(|m| m.0).collect();
    t.add("mass.spike.fresh", spike.iter().map(|&j| pf[j]).sum());
    t.add("mass.spike.sealed_k", spike.iter().map(|&j| pk[j]).sum());

    // The needle's own distribution, fresh against sealed.
    let in_needle: Vec<usize> = moved.iter().filter(|m| needle(m.3)).map(|m| m.0).collect();
    let (nf, nk): (f64, f64) = (
        in_needle.iter().map(|&j| pf[j]).sum(),
        in_needle.iter().map(|&j| pk[j]).sum(),
    );
    if nf > 0.0 && nk > 0.0 {
        let kl: f64 = in_needle
            .iter()
            .map(|&j| {
                let (a, b) = (pf[j] / nf, pk[j] / nk);
                if a > 0.0 && b > 0.0 {
                    a * (a / b).ln()
                } else {
                    0.0
                }
            })
            .sum();
        t.add("needle.kl", kl);
        let top = |p: &[f64]| {
            in_needle
                .iter()
                .copied()
                .max_by(|&a, &b| p[a].total_cmp(&p[b]))
        };
        t.add("needle.top_same", f64::from(u8::from(top(&pf) == top(&pk))));
    }

    // Outputs: fresh; sealed K; sealed V; both; sealed V at its section means.
    let sealed_v: Vec<(usize, Vec<f64>)> = moved
        .iter()
        .map(|m| (m.0, row(inp.v_sealed, m.1)))
        .collect();
    let mut common: Vec<Vec<f64>> = vec![vec![0.0; d]; inp.sections.len()];
    let mut counts = vec![0usize; inp.sections.len()];
    for (m, (_, vs)) in moved.iter().zip(&sealed_v) {
        let vf = &inp.v[m.0 * d..(m.0 + 1) * d];
        for i in 0..d {
            common[m.3][i] += vs[i] - vf[i];
        }
        counts[m.3] += 1;
    }
    for (c, &k) in common.iter_mut().zip(&counts) {
        for x in c.iter_mut() {
            *x /= k.max(1) as f64;
        }
    }
    let out = |p: &[f64], sealed: Option<bool>| -> Vec<f64> {
        let mut o = vec![0.0; d];
        for (j, &w) in p.iter().enumerate() {
            let v = &inp.v[j * d..(j + 1) * d];
            for i in 0..d {
                o[i] += w * v[i];
            }
        }
        if let Some(rows) = sealed {
            for (m, (j, vs)) in moved.iter().zip(&sealed_v) {
                let vf = &inp.v[j * d..(j + 1) * d];
                for i in 0..d {
                    let delta = if rows { vs[i] - vf[i] } else { common[m.3][i] };
                    o[i] += p[*j] * delta;
                }
            }
        }
        o
    };
    let o_f = out(&pf, None);
    let base = norm(&o_f).max(f64::MIN_POSITIVE);
    for (name, o) in [
        ("k", out(&pk, None)),
        ("v", out(&pf, Some(true))),
        ("kv", out(&pk, Some(true))),
        ("v_common", out(&pf, Some(false))),
    ] {
        t.add(&format!("out.rel.{name}"), dist(&o, &o_f) / base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One head of 2 flat dims (no rotation), 4 rows; rows 2–3 a corrected
    /// section whose sealed K raises the query's score on row 3 by exactly
    /// 1 and whose sealed V equals its fresh V.
    fn inputs() -> (Rotary, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<Section>) {
        let r = Rotary::new(0, 10000.0, 2).unwrap();
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let v = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0];
        let k_sealed = vec![1.0, 0.0, 2.0, 0.0];
        let v_sealed = vec![1.0, 1.0, 2.0, 0.0];
        let sections = vec![Section {
            rows: 2..4,
            sealed_first: 0,
            needle: true,
        }];
        (r, k, v, k_sealed, v_sealed, sections)
    }

    /// **A raised row draws mass**: the query (1, 0) scores the four rows
    /// 0, 0, 1, 1 fresh and 0, 0, 1, 2 sealed; the section's mass goes from
    /// 2e/(2+2e) to (e+e²)/(2+e+e²), δs is 0 and 1 (mean ½, max 1), and the
    /// sealed V being the fresh V moves no output but K's.
    #[test]
    fn a_raised_row_draws_mass() {
        let (r, k, v, ks, vs, sections) = inputs();
        let inp = HeadInputs {
            rotary: &r,
            scale: 1.0,
            k: &k,
            v: &v,
            k_sealed: &ks,
            v_sealed: &vs,
            sections: &sections,
        };
        let mut t = Tally::default();
        measure_query(&inp, &[1.0, 0.0], 3, &mut t);
        let e = std::f64::consts::E;
        let close = |name: &str, want: f64| {
            let got = t.mean(name).unwrap();
            assert!((got - want).abs() < 1e-12, "{name}: {got} against {want}");
        };
        close("mass.placed.fresh", 2.0 * e / (2.0 + 2.0 * e));
        close("mass.needle.sealed_k", (e + e * e) / (2.0 + e + e * e));
        close("ds.mean", 0.5);
        close("ds.max", 1.0);
        close("ds.band.flat.mean", 0.5);
        close("ds.band.fast.rms", 0.0);
        close("ds.head.mean", 0.5);
        close("ds.section.needle.mu", 0.5);
        close("ds.section.needle.sigma", 0.5);
        close("out.rel.v", 0.0);
        close("out.rel.v_common", 0.0);
        assert!(t.mean("out.rel.k").unwrap() > 0.0);
        assert_eq!(t.mean("mass.other.fresh"), None);
        // The needle's top row is row 2 or 3 fresh (a tie) and 3 sealed.
        assert!(t.mean("needle.kl").unwrap() > 0.0);
    }

    /// **A contrast lost is a slope of −1**: fresh scores 1 and 3 both
    /// sealed at 2 move by +1 and −1, across the rows and within the section.
    #[test]
    fn a_contrast_lost_is_a_negative_slope() {
        let r = Rotary::new(0, 10000.0, 2).unwrap();
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0];
        let v = vec![0.0; 8];
        let ks = vec![2.0, 0.0, 2.0, 0.0];
        let vs = vec![0.0; 4];
        let sections = vec![Section {
            rows: 2..4,
            sealed_first: 0,
            needle: false,
        }];
        let inp = HeadInputs {
            rotary: &r,
            scale: 1.0,
            k: &k,
            v: &v,
            k_sealed: &ks,
            v_sealed: &vs,
            sections: &sections,
        };
        let mut t = Tally::default();
        measure_query(&inp, &[1.0, 0.0], 3, &mut t);
        assert_eq!(t.mean("ds.vs_fresh.slope"), Some(-1.0));
        assert_eq!(t.mean("ds.vs_fresh.corr"), Some(-1.0));
        assert_eq!(t.mean("ds.vs_fresh.within_slope"), Some(-1.0));
    }

    /// **A query sees only the rows up to its position**: at position 2 the
    /// corrected section's row 3 is not scored.
    #[test]
    fn a_query_sees_only_the_rows_before_it() {
        let (r, k, v, ks, vs, sections) = inputs();
        let inp = HeadInputs {
            rotary: &r,
            scale: 1.0,
            k: &k,
            v: &v,
            k_sealed: &ks,
            v_sealed: &vs,
            sections: &sections,
        };
        let mut t = Tally::default();
        measure_query(&inp, &[1.0, 0.0], 2, &mut t);
        assert_eq!(t.mean("ds.mean"), Some(0.0));
        assert_eq!(t.mean("ds.section.needle.mu"), None);
    }
}
