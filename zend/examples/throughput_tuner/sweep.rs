//! `--sweep name=v1,v2,…`: one tunable read at each of its values, up the list
//! and back down, and left at the value that scored best.
//!
//! The work under a sweep drifts on its own, so each value is read twice — once
//! on the way up, once on the way down — and scored by the mean of the two: a
//! drift that is linear over the sweep lifts the early and late values alike
//! and cancels out of their comparison. Each reading is logged whole, the
//! reprojection batching among it, so the trade between a value's latency and
//! its throughput can be read back as well as its score.

use std::collections::BTreeMap;

use anyhow::Context;
use serde_json::json;

use super::client::Zend;
use super::score::Reading;
use super::{measure, reading_json, retrying, Cli, Log};

/// `name=v1,v2,…`, parsed.
pub fn parse(spec: &str) -> anyhow::Result<(String, Vec<f64>)> {
    let (name, values) = spec.split_once('=').context("--sweep is name=v1,v2,…")?;
    let values: Vec<f64> = values
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .context("--sweep values are numbers")?;
    anyhow::ensure!(!values.is_empty(), "--sweep names no value");
    Ok((name.trim().to_string(), values))
}

/// The order the values are read in: up the list and back down, the turning
/// value read once on each side of the turn.
pub fn there_and_back(values: &[f64]) -> Vec<f64> {
    values.iter().chain(values.iter().rev()).copied().collect()
}

/// Each value's readings' mean score, and the value that scored best.
pub fn best(readings: &[(f64, f64)]) -> (BTreeMap<String, f64>, Option<f64>) {
    let mut sums: Vec<(f64, f64, usize)> = Vec::new();
    for &(value, score) in readings {
        match sums.iter_mut().find(|(v, _, _)| *v == value) {
            Some((_, s, n)) => {
                *s += score;
                *n += 1;
            }
            None => sums.push((value, score, 1)),
        }
    }
    let means: Vec<(f64, f64)> = sums.iter().map(|&(v, s, n)| (v, s / n as f64)).collect();
    let best = means
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|&(v, _)| v);
    (
        means.iter().map(|(v, m)| (v.to_string(), *m)).collect(),
        best,
    )
}

/// Run the sweep `spec` names, logging each reading and the means, and leave
/// the tunable at its best value.
pub async fn run(z: &Zend, cli: &Cli, log: &mut Log, spec: &str) -> anyhow::Result<()> {
    let (name, values) = parse(spec)?;
    let mut scored: Vec<(f64, f64)> = Vec::new();
    for value in there_and_back(&values) {
        retrying(|| z.set_resident(&name, value)).await?;
        let r: Reading = retrying(|| measure(z, cli)).await?;
        log.line(json!({"sweep": name, "value": value, "reading": reading_json(&r)}))?;
        scored.push((value, r.score));
    }
    let (means, best) = best(&scored);
    log.line(json!({"sweep_done": name, "mean_score": means, "best": best}))?;
    if let Some(best) = best {
        retrying(|| z.set_resident(&name, best)).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A sweep spec names a tunable and its values**, and anything else is
    /// refused.
    #[test]
    fn a_spec_names_a_tunable_and_its_values() {
        let (name, values) = parse("projection.cooloff_pct=0, 0.5,2").unwrap();
        assert_eq!(name, "projection.cooloff_pct");
        assert_eq!(values, vec![0.0, 0.5, 2.0]);
        assert!(parse("projection.cooloff_pct").is_err());
        assert!(parse("x=a,b").is_err());
    }

    /// **The values are read up and back down**, each twice.
    #[test]
    fn values_are_read_there_and_back() {
        assert_eq!(
            there_and_back(&[0.0, 0.5, 1.0]),
            vec![0.0, 0.5, 1.0, 1.0, 0.5, 0.0]
        );
    }

    /// **Each value is scored by its readings' mean**, which a drift down the
    /// sweep does not decide: 0.5 read 10 then 8 beats 0 read 11 then 6.
    #[test]
    fn each_value_is_scored_by_its_mean() {
        let (means, best) = best(&[(0.0, 11.0), (0.5, 10.0), (0.5, 8.0), (0.0, 6.0)]);
        assert_eq!(means["0"], 8.5);
        assert_eq!(means["0.5"], 9.0);
        assert_eq!(best, Some(0.5));
    }
}
