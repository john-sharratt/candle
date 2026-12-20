//! What each candidate correction of placed K would give the reader
//! (`docs/kv_reading_adapter.md` §5.4): the corrected sections' sealed K
//! altered one way at a time, and the needle's attention mass and the output
//! it leaves.
//!
//! Some arms are oracles — they take part of the fresh K, which a reader does
//! not have — and bound what a fix of that part can recover: each section's
//! shared displacement, the flat dims, a section's first rows. The re-centring
//! arms need only what the reading slot holds: each sealed section's own mean
//! K moved onto the mean K of the slot's live rows.

use super::query::{dist, norm, softmax, HeadInputs, Section, HEAD_ROWS};
use super::rope::{Band, Rotary};
use super::tally::Tally;

/// One way of altering the sealed K: rotated rows in the sealed rows' order,
/// and, when the arm alters V too, its V rows in that order.
#[derive(Debug, Clone, PartialEq)]
pub struct KArm {
    pub name: &'static str,
    pub k: Vec<f64>,
    pub v: Option<Vec<f64>>,
}

/// The arms of a fitted class offset (`class_offset.rs`): the sealed rows less
/// each row's class mean — `dk`, `dv` the means a row takes, un-rotated, in
/// the sealed rows' order — K alone, then K and V.
pub fn class_arms(
    rotary: &Rotary,
    ks: &[f64],
    vs: &[f64],
    dk: &[f64],
    dv: &[f64],
    pos: &[usize],
) -> Vec<KArm> {
    let d = rotary.head_dim();
    let mut k: Vec<f64> = ks.iter().zip(dk).map(|(a, b)| a - b).collect();
    for (r, &p) in pos.iter().enumerate() {
        rotary.rotate(&mut k[r * d..(r + 1) * d], p);
    }
    let v: Vec<f64> = vs.iter().zip(dv).map(|(a, b)| a - b).collect();
    vec![
        KArm {
            name: "class_k",
            k: k.clone(),
            v: None,
        },
        KArm {
            name: "class_kv",
            k,
            v: Some(v),
        },
    ]
}

/// The arms over one head's corrected rows: `kf` and `ks` their fresh and
/// sealed K un-rotated, sealed-row order; `live` the mean un-rotated K of the
/// slot's live rows; `pos` each sealed row's position; `sections` placing
/// the rows.
pub fn build_arms(
    rotary: &Rotary,
    kf: &[f64],
    ks: &[f64],
    live: &[f64],
    pos: &[usize],
    sections: &[Section],
) -> Vec<KArm> {
    let d = rotary.head_dim();
    let flat: Vec<bool> = rotary.bands().iter().map(|&b| b == Band::Flat).collect();
    let mut arms: Vec<(&'static str, Vec<f64>)> = [
        "sealed",
        "oracle_common",
        "oracle_flat_common",
        "oracle_flat",
        "oracle_head",
        "recentre",
        "recentre_half",
        "recentre_flat",
    ]
    .iter()
    .map(|&n| (n, ks.to_vec()))
    .collect();
    for sec in sections {
        let rows = sec.sealed_first..sec.sealed_first + sec.rows.len();
        let n = rows.len().max(1) as f64;
        let mut delta = vec![0.0; d];
        let mut own = vec![0.0; d];
        for r in rows.clone() {
            for i in 0..d {
                delta[i] += (ks[r * d + i] - kf[r * d + i]) / n;
                own[i] += ks[r * d + i] / n;
            }
        }
        for r in rows.clone() {
            let offset = r - sec.sealed_first;
            for i in 0..d {
                let at = r * d + i;
                let shift = own[i] - live[i];
                for (name, k) in arms.iter_mut() {
                    match *name {
                        "oracle_common" => k[at] -= delta[i],
                        "oracle_flat_common" if flat[i] => k[at] -= delta[i],
                        "oracle_flat" if flat[i] => k[at] = kf[at],
                        "oracle_head" if offset < HEAD_ROWS => k[at] = kf[at],
                        "recentre" => k[at] -= shift,
                        "recentre_half" => k[at] -= 0.5 * shift,
                        "recentre_flat" if flat[i] => k[at] -= shift,
                        _ => {}
                    }
                }
            }
        }
    }
    arms.into_iter()
        .map(|(name, mut k)| {
            for (r, &p) in pos.iter().enumerate() {
                rotary.rotate(&mut k[r * d..(r + 1) * d], p);
            }
            KArm { name, k, v: None }
        })
        .collect()
}

/// Tally each arm for one query `q`, rotated, at slot position `pos`: the
/// needle's and the other sections' log mass against fresh, and the output's
/// error with the fresh V and with the sealed V.
pub fn measure_arms(inp: &HeadInputs<'_>, arms: &[KArm], q: &[f64], pos: usize, t: &mut Tally) {
    let d = inp.rotary.head_dim();
    let n = (pos + 1).min(inp.k.len() / d);
    let score = |k: &[f64]| -> f64 { inp.scale * inp.rotary.dot_bands(q, k).iter().sum::<f64>() };
    let fresh_s: Vec<f64> = (0..n).map(|j| score(&inp.k[j * d..(j + 1) * d])).collect();
    // Every corrected row before the query: (slot row, sealed row, needle).
    let rows: Vec<(usize, usize, bool)> = inp
        .sections
        .iter()
        .flat_map(|sec| {
            (sec.rows.start..sec.rows.end.min(n))
                .map(move |j| (j, sec.sealed_first + (j - sec.rows.start), sec.needle))
        })
        .collect();
    if rows.is_empty() {
        return;
    }
    let pf = softmax(&fresh_s);
    // The output under weights `p`, the corrected rows read with `sealed_v`'s
    // V rows when given and with the fresh V without.
    let out = |p: &[f64], sealed_v: Option<&[f64]>| -> Vec<f64> {
        let mut o = vec![0.0; d];
        for (j, &w) in p.iter().enumerate() {
            for (x, v) in o.iter_mut().zip(&inp.v[j * d..(j + 1) * d]) {
                *x += w * v;
            }
        }
        if let Some(vs) = sealed_v {
            for &(j, sr, _) in &rows {
                let fresh = &inp.v[j * d..(j + 1) * d];
                let sealed = &vs[sr * d..(sr + 1) * d];
                for ((x, s), f) in o.iter_mut().zip(sealed).zip(fresh) {
                    *x += p[j] * (s - f);
                }
            }
        }
        o
    };
    let o_f = out(&pf, None);
    let base = norm(&o_f).max(f64::MIN_POSITIVE);
    let mass = |p: &[f64], needle: bool| -> f64 {
        rows.iter()
            .filter(|r| r.2 == needle)
            .map(|r| p[r.0])
            .sum::<f64>()
    };
    let (needle_f, other_f) = (mass(&pf, true), mass(&pf, false));
    for arm in arms {
        let mut s = fresh_s.clone();
        for &(j, sr, _) in &rows {
            s[j] = score(&arm.k[sr * d..(sr + 1) * d]);
        }
        let p = softmax(&s);
        if needle_f > 0.0 {
            t.add(
                &format!("arm.{}.logmass.needle", arm.name),
                mass(&p, true).ln() - needle_f.ln(),
            );
        }
        if other_f > 0.0 {
            t.add(
                &format!("arm.{}.logmass.other", arm.name),
                mass(&p, false).ln() - other_f.ln(),
            );
        }
        t.add(
            &format!("arm.{}.out.rel.k", arm.name),
            dist(&out(&p, None), &o_f) / base,
        );
        let v = arm.v.as_deref().unwrap_or(inp.v_sealed);
        t.add(
            &format!("arm.{}.out.rel.kv", arm.name),
            dist(&out(&p, Some(v)), &o_f) / base,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each arm alters what it names**: one section of two rows over 2 flat
    /// dims, fresh (1, 0) and (3, 0), sealed (2, 1) and (4, 1) — a shared
    /// displacement of (1, 1) — with the live mean (0, 0).
    #[test]
    fn each_arm_alters_what_it_names() {
        let r = Rotary::new(0, 10000.0, 2).unwrap();
        let kf = [1.0, 0.0, 3.0, 0.0];
        let ks = [2.0, 1.0, 4.0, 1.0];
        let sections = [Section {
            rows: 5..7,
            sealed_first: 0,
            needle: true,
        }];
        let arms = build_arms(&r, &kf, &ks, &[0.0, 0.0], &[5, 6], &sections);
        let of = |name: &str| arms.iter().find(|a| a.name == name).unwrap().k.clone();
        assert_eq!(of("sealed"), ks.to_vec());
        assert_eq!(of("oracle_common"), kf.to_vec());
        assert_eq!(of("oracle_flat"), kf.to_vec());
        // Both rows are a section's head.
        assert_eq!(of("oracle_head"), kf.to_vec());
        // The section's own mean (3, 1) moved onto the live mean (0, 0).
        assert_eq!(of("recentre"), vec![-1.0, 0.0, 1.0, 0.0]);
        assert_eq!(of("recentre_half"), vec![0.5, 0.5, 2.5, 0.5]);
    }

    /// **An oracle arm that restores the fresh K restores the needle's mass**:
    /// its log mass moves by 0 and its output errs by 0.
    #[test]
    fn a_restored_k_restores_the_mass() {
        let r = Rotary::new(0, 10000.0, 2).unwrap();
        let k = [0.0, 0.0, 1.0, 0.0, 3.0, 0.0];
        let v = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let ks = [2.0, 1.0, 4.0, 1.0];
        let sections = [Section {
            rows: 1..3,
            sealed_first: 0,
            needle: true,
        }];
        let arms = build_arms(&r, &k[2..], &ks, &[0.0, 0.0], &[1, 2], &sections);
        let inp = HeadInputs {
            rotary: &r,
            scale: 1.0,
            k: &k,
            v: &v,
            k_sealed: &ks,
            v_sealed: &v[2..],
            sections: &sections,
        };
        let mut t = Tally::default();
        measure_arms(&inp, &arms, &[1.0, 0.0], 2, &mut t);
        assert_eq!(t.mean("arm.oracle_common.logmass.needle"), Some(0.0));
        assert_eq!(t.mean("arm.oracle_common.out.rel.kv"), Some(0.0));
        assert!(t.mean("arm.sealed.out.rel.k").unwrap() > 0.0);
    }
}
