//! Figure 9.12-8: what an answer costs against what it is worth, for the
//! memory alone (C1), the tools alone (T1) and both (CT1).
//!
//! A question's seconds and tool calls are the means of its answers', and an
//! arm's are the medians and means over its questions. The arms are asked in
//! one shuffled queue, so each is timed under the same load; the time is the
//! whole answer's, from the request to its last token.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::arms::Arm;
use crate::report::{csv, pct};
use crate::run::Line;
use crate::stats::{bootstrap_mean_interval, mean, quantile};

/// The figure's CSV.
pub const CSV: &str = "fig_9_12_8_speed.csv";

/// The arms compared, in the figure's order.
pub const COMPARED: [Arm; 3] = [Arm::C1, Arm::T1, Arm::CT1];

const RESAMPLES: usize = 10_000;
const SEED: u64 = 912;

/// One question of one arm: its mean recall, seconds and tool calls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cost {
    pub recall: f64,
    pub secs: f64,
    pub calls: f64,
}

/// One arm's row.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeedRow {
    pub arm: Arm,
    pub questions: usize,
    pub recall: f64,
    pub secs_median: f64,
    pub secs_mean: f64,
    pub calls: f64,
}

/// `arm`'s questions, each by the mean of its answers.
pub fn costs(lines: &[Line], arm: Arm) -> BTreeMap<String, Cost> {
    let mut by: BTreeMap<String, Vec<&Line>> = BTreeMap::new();
    for l in lines
        .iter()
        .filter(|l| l.error.is_none() && l.arm == arm.id())
    {
        by.entry(l.id.clone()).or_default().push(l);
    }
    by.into_iter()
        .map(|(id, ls)| {
            let of = |f: fn(&Line) -> f64| mean(&ls.iter().map(|l| f(l)).collect::<Vec<_>>());
            (
                id,
                Cost {
                    recall: of(|l| l.recall),
                    secs: of(|l| l.secs),
                    calls: of(|l| f64::from(l.tool_calls.unwrap_or(0))),
                },
            )
        })
        .collect()
}

/// The compared arms that answered, in the figure's order.
pub fn rows(lines: &[Line]) -> Vec<SpeedRow> {
    COMPARED
        .into_iter()
        .filter_map(|arm| {
            let cs: Vec<Cost> = costs(lines, arm).into_values().collect();
            if cs.is_empty() {
                return None;
            }
            let of = |f: fn(&Cost) -> f64| cs.iter().map(f).collect::<Vec<f64>>();
            let mut secs = of(|c| c.secs);
            secs.sort_by(f64::total_cmp);
            Some(SpeedRow {
                arm,
                questions: cs.len(),
                recall: mean(&of(|c| c.recall)),
                secs_median: quantile(&secs, 0.5),
                secs_mean: mean(&secs),
                calls: mean(&of(|c| c.calls)),
            })
        })
        .collect()
}

/// `arm`'s seconds less `against`'s over the questions both answered: how
/// many, the mean difference and its 95% interval over questions.
pub fn saved(lines: &[Line], arm: Arm, against: Arm) -> Option<(usize, f64, f64, f64)> {
    let theirs = costs(lines, against);
    let d: Vec<f64> = costs(lines, arm)
        .into_iter()
        .filter_map(|(id, c)| theirs.get(&id).map(|t| c.secs - t.secs))
        .collect();
    if d.is_empty() {
        return None;
    }
    let (lo, hi) = bootstrap_mean_interval(&d, RESAMPLES, SEED);
    Some((d.len(), mean(&d), lo, hi))
}

/// Write the table and its CSV.
pub fn write(lines: &[Line], md: &mut String, dir: &Path) -> anyhow::Result<()> {
    let rows = rows(lines);
    writeln!(md, "\n## Figure 9.12-8 — recall and time by arm\n")?;
    writeln!(
        md,
        "| Arm | Questions | Recall | Median seconds | Mean seconds | Mean tool calls |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|")?;
    for r in &rows {
        writeln!(
            md,
            "| {:?} | {} | {}% | {:.0} | {:.0} | {:.1} |",
            r.arm,
            r.questions,
            pct(r.recall),
            r.secs_median,
            r.secs_mean,
            r.calls
        )?;
    }
    for arm in [Arm::C1, Arm::CT1] {
        if let Some((n, d, lo, hi)) = saved(lines, arm, Arm::T1) {
            writeln!(
                md,
                "\n{arm:?} − T1: {d:+.0} seconds an answer over {n} questions, 95% interval {lo:+.0} to {hi:+.0}."
            )?;
        }
    }
    fs::write(
        dir.join(CSV),
        csv(
            &[
                "arm",
                "questions",
                "recall",
                "secs_median",
                "secs_mean",
                "tool_calls",
            ],
            rows.iter().map(|r| {
                vec![
                    format!("{:?}", r.arm),
                    r.questions.to_string(),
                    r.recall.to_string(),
                    r.secs_median.to_string(),
                    r.secs_mean.to_string(),
                    r.calls.to_string(),
                ]
            }),
        ),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::Placement;

    fn line(arm: Arm, run: u32, id: &str, recall: f64, secs: f64, calls: Option<u32>) -> Line {
        Line {
            arm: arm.id().into(),
            run,
            id: id.into(),
            category: "direct".into(),
            names_file: false,
            recall,
            missed: Vec::new(),
            grounding: None,
            ungrounded: Vec::new(),
            completion_tokens: 10,
            think: None,
            placement: Placement::default(),
            secs,
            answer: String::new(),
            reasoning: String::new(),
            error: None,
            retrieved: Vec::new(),
            retrieval_hit: None,
            tool_calls: calls,
            view: None,
            asked: None,
        }
    }

    /// **A question counts once however often it was asked**: C1's q1 at 100
    /// and 200 seconds is one question at 150, beside q2's 50 — a median and
    /// mean of 100. T1's three questions have median 300 and mean 400. The
    /// paired difference is over q1 and q2 alone: (150 − 200, 50 − 300).
    #[test]
    fn arms_are_timed_by_question() {
        let lines = [
            line(Arm::C1, 1, "q1", 1.0, 100.0, Some(0)),
            line(Arm::C1, 2, "q1", 0.0, 200.0, Some(0)),
            line(Arm::C1, 1, "q2", 0.5, 50.0, None),
            line(Arm::T1, 1, "q1", 1.0, 200.0, Some(10)),
            line(Arm::T1, 1, "q2", 1.0, 300.0, Some(4)),
            line(Arm::T1, 1, "q3", 1.0, 700.0, Some(1)),
            line(Arm::B1, 1, "q1", 1.0, 1.0, None),
        ];
        assert_eq!(
            rows(&lines),
            vec![
                SpeedRow {
                    arm: Arm::C1,
                    questions: 2,
                    recall: 0.5,
                    secs_median: 100.0,
                    secs_mean: 100.0,
                    calls: 0.0,
                },
                SpeedRow {
                    arm: Arm::T1,
                    questions: 3,
                    recall: 1.0,
                    secs_median: 300.0,
                    secs_mean: 400.0,
                    calls: 5.0,
                },
            ]
        );
        let (n, d, lo, hi) = saved(&lines, Arm::C1, Arm::T1).unwrap();
        assert_eq!((n, d, lo, hi), (2, -150.0, -250.0, -50.0));
        assert_eq!(saved(&lines, Arm::CT1, Arm::T1), None);
    }
}
