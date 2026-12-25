//! Figure 9.12-8, recall and time by arm: the memory alone, the tools alone and
//! both, each a row of two bars — its mean recall, and its median seconds an
//! answer — with its tool calls beside its name. The arms the memory answers in
//! are drawn in the post's colour, the tools alone in the comparison colour.

use crate::figures::svg::{Anchor, Linear, Svg, WIDTH};
use crate::figures::table::Table;
use crate::figures::text::{ceil_to, over, pct, pct0, ticks};

/// The figure's CSV, as `analyse` writes it.
pub const CSV: &str = crate::speed::CSV;

/// One arm's row.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeedPoint {
    pub arm: String,
    pub questions: u32,
    pub recall: f64,
    pub secs: f64,
    pub calls: f64,
}

pub fn points(t: &Table) -> anyhow::Result<Vec<SpeedPoint>> {
    t.records()
        .map(|r| {
            Ok(SpeedPoint {
                arm: r.get("arm")?.to_string(),
                questions: r.num("questions")? as u32,
                recall: r.num("recall")?,
                secs: r.num("secs_median")?,
                calls: r.num("tool_calls")?,
            })
        })
        .collect()
}

/// What an arm answers from.
pub fn label(arm: &str) -> &str {
    match arm {
        "C1" => "Memory",
        "T1" => "Tools",
        "CT1" => "Memory + tools",
        other => other,
    }
}

const RECALL: (f64, f64) = (150.0, 350.0);
const SECS: (f64, f64) = (410.0, WIDTH - 48.0);
const TOP: f64 = 74.0;
const ROW: f64 = 46.0;

pub fn svg(points: &[SpeedPoint]) -> String {
    let questions = over(points.iter().map(|p| p.questions));
    let described: Vec<String> = points
        .iter()
        .map(|p| {
            format!(
                "{} {} in {:.0} seconds with {:.1} tool calls",
                label(&p.arm),
                pct(p.recall),
                p.secs,
                p.calls
            )
        })
        .collect();
    let bottom = TOP + ROW * points.len() as f64;
    let mut svg = Svg::new(
        bottom + 34.0,
        &format!(
            "Mean recall and median seconds an answer over {questions} questions: {}.",
            described.join("; ")
        ),
        "What an answer is worth, and what it costs",
        &format!("{questions} questions · left: mean recall · right: median seconds an answer"),
    );
    let step = 100.0;
    let most = ceil_to(points.iter().map(|p| p.secs).fold(step, f64::max), step);
    let recall = Linear::new((0.0, 1.0), RECALL);
    let secs = Linear::new((0.0, most), SECS);
    let xs = |axis: &Linear, t: Vec<(f64, String)>| -> Vec<(f64, String)> {
        t.into_iter().map(|(v, s)| (axis.at(v), s)).collect()
    };
    let grid = (TOP - 6.0, bottom);
    svg.x_grid(
        &xs(&recall, ticks(0.0, 1.0, 0.5, pct0)),
        grid,
        bottom + 16.0,
    );
    svg.x_grid(
        &xs(&secs, ticks(0.0, most, step, |v| format!("{v:.0} s"))),
        grid,
        bottom + 16.0,
    );
    for (i, p) in points.iter().enumerate() {
        let cy = TOP + ROW * (i as f64 + 0.5);
        let (bar, value) = if p.arm.starts_with('C') {
            ("us", "v-us")
        } else {
            ("them", "v-them")
        };
        svg.text("cat", 16.0, cy - 2.0, Anchor::Start, label(&p.arm));
        svg.text(
            "cat-sub",
            16.0,
            cy + 12.0,
            Anchor::Start,
            &format!("{:.1} tool calls", p.calls),
        );
        for (axis, v, from, s) in [
            (&recall, p.recall, RECALL.0, pct(p.recall)),
            (&secs, p.secs, SECS.0, format!("{:.0} s", p.secs)),
        ] {
            svg.rect(bar, from, cy - 10.0, axis.at(v) - from, 20.0, None);
            svg.text(value, axis.at(v) + 5.0, cy + 4.0, Anchor::Start, &s);
        }
    }
    svg.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each arm is a row of two bars on their own axes**, the memory's arms
    /// in the post's colour: 50% is half the recall axis' 200 units, and 200
    /// of 400 seconds half the other's 182.
    #[test]
    fn a_row_holds_its_recall_and_its_seconds() {
        let t = Table::parse(
            "arm,questions,recall,secs_median,secs_mean,tool_calls\n\
             C1,128,0.5,200,210,0\nT1,128,1,400,410,11.04\n",
        )
        .unwrap();
        let ps = points(&t).unwrap();
        assert_eq!(
            ps[1],
            SpeedPoint {
                arm: "T1".into(),
                questions: 128,
                recall: 1.0,
                secs: 400.0,
                calls: 11.04
            }
        );
        let s = svg(&ps);
        assert!(
            s.contains(r#"<rect class="us" x="150" y="87" width="100" height="20""#),
            "{s}"
        );
        assert!(
            s.contains(r#"<rect class="us" x="410" y="87" width="91" height="20""#),
            "{s}"
        );
        assert!(
            s.contains(r#"<rect class="them" x="410" y="133" width="182" height="20""#),
            "{s}"
        );
        assert!(s.contains("Memory 50.0% in 200 seconds with 0.0 tool calls"));
        assert!(s.contains(">11.0 tool calls<"));
        assert_eq!(label("CT1"), "Memory + tools");
    }
}
