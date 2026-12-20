//! Named means, summed over heads, queries and draws.

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// A mean per name: its sum and count.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tally {
    means: BTreeMap<String, (f64, u64)>,
}

impl Tally {
    /// Count `x` under `name`; a value that is not finite is left out.
    pub fn add(&mut self, name: &str, x: f64) {
        if x.is_finite() {
            let e = self.means.entry(name.to_string()).or_insert((0.0, 0));
            e.0 += x;
            e.1 += 1;
        }
    }

    /// The mean under `name`, `None` when nothing was counted.
    pub fn mean(&self, name: &str) -> Option<f64> {
        self.means
            .get(name)
            .filter(|(_, n)| *n > 0)
            .map(|(s, n)| s / *n as f64)
    }

    /// Everything `other` counted, counted here too.
    pub fn merge(&mut self, other: &Tally) {
        for (k, (s, n)) in &other.means {
            let e = self.means.entry(k.clone()).or_insert((0.0, 0));
            e.0 += s;
            e.1 += n;
        }
    }

    /// Each name's mean and count.
    pub fn to_json(&self) -> Value {
        Value::Object(
            self.means
                .iter()
                .map(|(k, (s, n))| (k.clone(), json!({"mean": s / (*n).max(1) as f64, "n": n})))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A mean is its sum over its count**, merged tallies count both, and a
    /// value that is not finite is not counted.
    #[test]
    fn a_mean_is_its_sum_over_its_count() {
        let mut a = Tally::default();
        a.add("x", 1.0);
        a.add("x", 2.0);
        a.add("x", f64::NAN);
        let mut b = Tally::default();
        b.add("x", 6.0);
        b.add("y", -1.0);
        a.merge(&b);
        assert_eq!(a.mean("x"), Some(3.0));
        assert_eq!(a.mean("y"), Some(-1.0));
        assert_eq!(a.mean("z"), None);
        assert_eq!(a.to_json()["x"]["n"], 3);
    }
}
