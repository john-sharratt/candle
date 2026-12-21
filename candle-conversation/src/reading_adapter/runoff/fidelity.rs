//! How close each arm's first-KV-layer K comes to the reference rows
//! ([`SectionRows::fresh`]), in the dims that never rotate, by how deep a row
//! sits in its section: the share of the stored rows' error an arm leaves,
//! `Σ|arm − ref|² / Σ|stored − ref|²` — 1 for the stored rows themselves, 0
//! for the reference.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::depth::{bucket_label, depth_bucket, DEPTH_BUCKETS};
use super::draw_rows::SectionRows;

/// One bucket's sums.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sums {
    /// `Σ|arm − fresh|²`.
    pub left: f64,
    /// `Σ|stored − fresh|²`.
    pub stored: f64,
    /// `Σ|fresh|²`.
    pub fresh: f64,
    pub rows: u64,
}

impl Sums {
    fn add(&mut self, o: &Sums) {
        self.left += o.left;
        self.stored += o.stored;
        self.fresh += o.fresh;
        self.rows += o.rows;
    }

    /// The share of the stored error left: `None` where the stored rows hold
    /// none.
    pub fn left_share(&self) -> Option<f64> {
        (self.stored > 0.0).then(|| self.left / self.stored)
    }
}

/// Every arm's sums by fine depth bucket.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Fidelity {
    arms: BTreeMap<String, Vec<Sums>>,
}

impl Fidelity {
    /// Score `arm`'s rows of section `s` (per head `[row·d]`) in the flat dims.
    pub fn add(&mut self, arm: &str, s: &SectionRows, rows: &[Vec<f32>], flat: &[bool], d: usize) {
        let sums = self
            .arms
            .entry(arm.to_string())
            .or_insert_with(|| vec![Sums::default(); DEPTH_BUCKETS]);
        for (h, got) in rows.iter().enumerate() {
            for r in 0..s.rows {
                let b = &mut sums[depth_bucket(r)];
                let at = r * d..(r + 1) * d;
                let (g, st, f) = (&got[at.clone()], &s.stored[h][at.clone()], &s.fresh[h][at]);
                for i in (0..d).filter(|&i| flat[i]) {
                    let (g, st, f) = (f64::from(g[i]), f64::from(st[i]), f64::from(f[i]));
                    b.left += (g - f) * (g - f);
                    b.stored += (st - f) * (st - f);
                    b.fresh += f * f;
                }
                b.rows += 1;
            }
        }
    }

    /// Add another tally's sums to these.
    pub fn merge(&mut self, o: &Fidelity) {
        for (arm, sums) in &o.arms {
            let mine = self
                .arms
                .entry(arm.clone())
                .or_insert_with(|| vec![Sums::default(); DEPTH_BUCKETS]);
            for (a, b) in mine.iter_mut().zip(sums) {
                a.add(b);
            }
        }
    }

    /// An arm's sums over every bucket.
    pub fn total(&self, arm: &str) -> Option<Sums> {
        self.arms.get(arm).map(|sums| {
            let mut t = Sums::default();
            for s in sums {
                t.add(s);
            }
            t
        })
    }

    /// The arms scored, in name order.
    pub fn arms(&self) -> impl Iterator<Item = &str> {
        self.arms.keys().map(String::as_str)
    }

    /// A table: one line per arm, the share left overall and by bucket.
    pub fn table(&self) -> String {
        let used: Vec<usize> = (0..DEPTH_BUCKETS)
            .filter(|&b| self.arms.values().any(|s| s[b].rows > 0))
            .collect();
        let mut out = format!("{:<22} {:>7}", "arm (share of error left)", "all");
        for &b in &used {
            out.push_str(&format!(" {:>9}", bucket_label(b)));
        }
        out.push('\n');
        for (arm, sums) in &self.arms {
            let all = self.total(arm).and_then(|t| t.left_share());
            out.push_str(&format!("{arm:<22} {:>7}", share(all)));
            for &b in &used {
                out.push_str(&format!(" {:>9}", share(sums[b].left_share())));
            }
            out.push('\n');
        }
        let rows: Vec<String> = used
            .iter()
            .map(|&b| {
                let s = self.arms.values().next().map_or(Sums::default(), |s| s[b]);
                let rel = if s.fresh > 0.0 {
                    (s.stored / s.fresh).sqrt()
                } else {
                    0.0
                };
                format!(
                    "{}: {} rows, |stored−fresh|/|fresh| {rel:.3}",
                    bucket_label(b),
                    s.rows
                )
            })
            .collect();
        out.push_str(&format!("by depth · {}\n", rows.join(" · ")));
        out
    }

    pub fn to_json(&self) -> Value {
        let arms: serde_json::Map<String, Value> = self
            .arms
            .iter()
            .map(|(arm, sums)| {
                let by: Vec<Value> = sums
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.rows > 0)
                    .map(|(b, s)| {
                        json!({"depth": bucket_label(b), "rows": s.rows, "left": s.left,
                               "stored": s.stored, "fresh": s.fresh,
                               "left_share": s.left_share()})
                    })
                    .collect();
                let t = self.total(arm).unwrap_or_default();
                (
                    arm.clone(),
                    json!({"left_share": t.left_share(), "rows": t.rows, "by_depth": by}),
                )
            })
            .collect();
        Value::Object(arms)
    }
}

fn share(x: Option<f64>) -> String {
    x.map_or("-".to_string(), |x| format!("{x:.3}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One head of dim 2, dim 1 flat, three rows: stored flat 1, 1, 1 and
    /// fresh 0, 0, 0; the rotary dim differs and is never scored.
    fn section() -> SectionRows {
        SectionRows {
            start: 0,
            rows: 3,
            stored: vec![vec![5.0, 1.0, 5.0, 1.0, 5.0, 1.0]],
            fresh: vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            prev_tail: vec![vec![0.0; 2]],
            own: vec![vec![0.0; 2]],
        }
    }

    /// **An arm's share is its error over the stored rows'**, by depth: an arm
    /// with the first row fresh and the rest halfway leaves 0 at row 0 and
    /// 0.25 in bucket 2–3's row 2 (and bucket 1's row 1), 0.5/3 overall.
    #[test]
    fn an_arms_share_is_its_error_over_the_stored_rows() {
        let s = section();
        let mut f = Fidelity::default();
        let flat = [false, true];
        f.add("stored", &s, &s.stored, &flat, 2);
        f.add("half", &s, &[vec![9.0, 0.0, 9.0, 0.5, 9.0, 0.5]], &flat, 2);
        assert_eq!(f.total("stored").unwrap().left_share(), Some(1.0));
        let half = f.total("half").unwrap();
        assert_eq!((half.left, half.stored, half.rows), (0.5, 3.0, 3));
        let j = f.to_json();
        assert_eq!(j["half"]["by_depth"][0]["left_share"], json!(0.0));
        assert_eq!(j["half"]["by_depth"][2]["depth"], json!("2-3"));
        assert_eq!(j["half"]["by_depth"][2]["left_share"], json!(0.25));
        let mut g = Fidelity::default();
        g.merge(&f);
        g.merge(&f);
        assert_eq!(g.total("half").unwrap().rows, 6);
        assert!(f.table().starts_with("arm (share of error left)"));
    }
}
