//! `--grid a+b=v1,v2,… --grid c=w1,w2,…`: every cell of two or more axes read,
//! and the tunables left at the cell that scored best.
//!
//! An axis sets one or more tunables to the same value (`a+b=` sets both `a`
//! and `b`), so two tunables that mean one thing together move as one. The
//! cells are read in a serpentine — the last axis runs up, then down, so
//! consecutive cells differ in one value — and then in the reverse order, so
//! each cell is read twice, once early and once late: a drift linear over the
//! run lifts both readings of every cell alike and cancels out of their
//! comparison. Each reading is logged whole, batching among it.

use anyhow::Context;
use serde_json::json;

use super::client::Zend;
use super::score::Reading;
use super::{measure, reading_json, retrying, Cli, Log};

/// One axis: the tunables it sets and the values it takes.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    pub names: Vec<String>,
    pub values: Vec<f64>,
}

/// `a+b=v1,v2,…`, parsed.
pub fn parse(spec: &str) -> anyhow::Result<Axis> {
    let (names, values) = spec.split_once('=').context("--grid is a+b=v1,v2,…")?;
    let names: Vec<String> = names
        .split('+')
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .collect();
    anyhow::ensure!(!names.is_empty(), "--grid names no tunable");
    let values: Vec<f64> = values
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .context("--grid values are numbers")?;
    anyhow::ensure!(!values.is_empty(), "--grid names no value");
    Ok(Axis { names, values })
}

/// The cells as value indices, one per axis, in serpentine order: the last
/// axis walks up its values, then down on the next value of the axis before
/// it, so each cell differs from the one before in one axis.
pub fn serpentine(lens: &[usize]) -> Vec<Vec<usize>> {
    let Some((&last, rest)) = lens.split_last() else {
        return vec![Vec::new()];
    };
    let mut cells = Vec::new();
    for (row, prefix) in serpentine(rest).into_iter().enumerate() {
        let run: Vec<usize> = if row % 2 == 0 {
            (0..last).collect()
        } else {
            (0..last).rev().collect()
        };
        for i in run {
            let mut cell = prefix.clone();
            cell.push(i);
            cells.push(cell);
        }
    }
    cells
}

/// The order the cells are read in: the serpentine, then back along it.
pub fn there_and_back(lens: &[usize]) -> Vec<Vec<usize>> {
    let way = serpentine(lens);
    way.iter().chain(way.iter().rev()).cloned().collect()
}

/// A cell, as one value index per axis, and its score.
type Scored = (Vec<usize>, f64);

/// Each cell's mean score, in first-read order, and the best cell.
pub fn best(readings: &[Scored]) -> (Vec<Scored>, Option<Vec<usize>>) {
    let mut sums: Vec<(Vec<usize>, f64, usize)> = Vec::new();
    for (cell, score) in readings {
        match sums.iter_mut().find(|(c, _, _)| c == cell) {
            Some((_, s, n)) => {
                *s += score;
                *n += 1;
            }
            None => sums.push((cell.clone(), *score, 1)),
        }
    }
    let means: Vec<Scored> = sums
        .into_iter()
        .map(|(c, s, n)| (c, s / n as f64))
        .collect();
    let best = means
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(c, _)| c.clone());
    (means, best)
}

/// A cell's values, one per axis.
fn values_of(axes: &[Axis], cell: &[usize]) -> Vec<f64> {
    axes.iter().zip(cell).map(|(a, &i)| a.values[i]).collect()
}

/// Set every tunable of every axis to the cell's value.
async fn set_cell(z: &Zend, axes: &[Axis], cell: &[usize]) -> anyhow::Result<()> {
    for (axis, &i) in axes.iter().zip(cell) {
        for name in &axis.names {
            retrying(|| z.set_resident(name, axis.values[i])).await?;
        }
    }
    Ok(())
}

/// Run the grid the specs name, logging each reading and each cell's mean,
/// and leave the tunables at the best cell.
pub async fn run(z: &Zend, cli: &Cli, log: &mut Log, specs: &[String]) -> anyhow::Result<()> {
    let axes: Vec<Axis> = specs.iter().map(|s| parse(s)).collect::<Result<_, _>>()?;
    let names: Vec<String> = axes.iter().map(|a| a.names.join("+")).collect();
    let lens: Vec<usize> = axes.iter().map(|a| a.values.len()).collect();
    let mut scored: Vec<(Vec<usize>, f64)> = Vec::new();
    for cell in there_and_back(&lens) {
        set_cell(z, &axes, &cell).await?;
        let r: Reading = retrying(|| measure(z, cli)).await?;
        log.line(json!({
            "grid": names, "values": values_of(&axes, &cell), "reading": reading_json(&r),
        }))?;
        scored.push((cell, r.score));
    }
    let (means, best) = best(&scored);
    let cells: Vec<_> = means
        .iter()
        .map(|(c, m)| json!({"values": values_of(&axes, c), "mean_score": m}))
        .collect();
    let best = best.map(|c| {
        let values = values_of(&axes, &c);
        (c, values)
    });
    log.line(json!({"grid_done": names, "cells": cells, "best": best.as_ref().map(|b| &b.1)}))?;
    if let Some((cell, _)) = best {
        set_cell(z, &axes, &cell).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An axis names one or more tunables and their values**, and anything
    /// else is refused.
    #[test]
    fn an_axis_names_tunables_and_values() {
        let axis =
            parse("projection.cooloff_low_ms+projection.cooloff_normal_ms=500, 1000").unwrap();
        assert_eq!(
            axis,
            Axis {
                names: vec![
                    "projection.cooloff_low_ms".to_string(),
                    "projection.cooloff_normal_ms".to_string()
                ],
                values: vec![500.0, 1000.0],
            }
        );
        assert!(parse("a+b").is_err());
        assert!(parse("=1,2").is_err());
        assert!(parse("a=x").is_err());
    }

    /// **The cells run serpentine**: the last axis up, then down.
    #[test]
    fn cells_run_serpentine() {
        assert_eq!(
            serpentine(&[2, 3]),
            vec![
                vec![0, 0],
                vec![0, 1],
                vec![0, 2],
                vec![1, 2],
                vec![1, 1],
                vec![1, 0]
            ]
        );
    }

    /// **Each cell is read twice**, along the serpentine and back.
    #[test]
    fn each_cell_is_read_there_and_back() {
        assert_eq!(
            there_and_back(&[2, 1]),
            vec![vec![0, 0], vec![1, 0], vec![1, 0], vec![0, 0]]
        );
    }

    /// **Each cell is scored by its readings' mean**: [1,0] read 10 then 8
    /// beats [0,0] read 11 then 6.
    #[test]
    fn each_cell_is_scored_by_its_mean() {
        let (means, best) = best(&[
            (vec![0, 0], 11.0),
            (vec![1, 0], 10.0),
            (vec![1, 0], 8.0),
            (vec![0, 0], 6.0),
        ]);
        assert_eq!(means, vec![(vec![0, 0], 8.5), (vec![1, 0], 9.0)]);
        assert_eq!(best, Some(vec![1, 0]));
    }
}
