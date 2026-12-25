//! Whether an answer's file was in what the model saw, read from its turn's
//! projection points (`GET /v1/conversations/{id}/placements`): the readings
//! §6.5's table and Figures 9.12-5 and 9.12-6 are drawn from.
//!
//! A point governs the decode from its `start_token` until the next point. A
//! file is *placed at* token `t` when the point governing `t` placed a section
//! of it from the knowledge base, or turns of a reading of it. The turn's think block spans tokens `0..think`, so the
//! reasoning's last token is `think − 1` and the answer's first is `think`;
//! the reprojection queued on the committed `</think>` is recorded one token
//! on, so the answer's first token is read at `think + 1`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// One projection point as the placements route answers it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Point {
    pub start_token: u32,
    #[serde(default)]
    pub placed: Vec<Piece>,
    /// The knowledge base's files the point placed sections of, by path —
    /// where a placed section is named: it is no `Reading` piece.
    #[serde(default)]
    pub files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Piece {
    pub kind: String,
    #[serde(default)]
    pub path: Option<String>,
}

/// What one answer's projection points say of its answer files.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    /// The points recorded for the turn.
    pub points: usize,
    /// Re-selections inside the think block: its points, after the opening
    /// and before the reasoning's last token, that placed other files than the
    /// point before them. A point is recorded at every boundary and every
    /// layout whether or not it chose anything new, so a turn held through
    /// its reasoning records points there and re-selects at none of them.
    pub in_thinking: usize,
    /// An answer file placed by the opening projection.
    pub opening: bool,
    /// An answer file placed when the reasoning ended.
    pub think_end: bool,
    /// An answer file placed for the answer's first token.
    pub first_answer: bool,
    /// An answer file placed at any point of the turn.
    pub ever: bool,
    /// Each point's position and whether it placed an answer file, in order.
    pub series: Vec<(u32, bool)>,
    /// Every file the point governing the answer's first token placed — a
    /// section of it or a reading of it — answer file or not, in the point's
    /// order; empty on the lines recorded before it was kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_at_answer: Vec<String>,
    /// Every file any point of the turn placed, in the order first placed;
    /// empty on the lines recorded before it was kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_ever: Vec<String>,
}

/// Whether a placed piece's `path` — workspace-relative, its repository
/// first — is the repository file `file`.
pub fn is_file(path: &str, file: &str) -> bool {
    path == file || path.ends_with(&format!("/{file}"))
}

/// Whether `point` placed any of `files`: a section of it from the knowledge
/// base, or a reading of it.
pub fn places(point: &Point, files: &[String]) -> bool {
    let named = |path: &str| files.iter().any(|f| is_file(path, f));
    point.files.iter().any(|path| named(path))
        || point
            .placed
            .iter()
            .any(|p| p.kind == "Reading" && p.path.as_deref().is_some_and(&named))
}

/// Every file `point` placed, a section of it or a reading of it, in the
/// point's order and each once: its sections' files, then its readings'.
pub fn placed_files(point: &Point) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let readings = point
        .placed
        .iter()
        .filter(|p| p.kind == "Reading")
        .filter_map(|p| p.path.as_ref());
    for path in point.files.iter().chain(readings) {
        if !out.contains(path) {
            out.push(path.clone());
        }
    }
    out
}

/// The points of `points` inside a think block of `think` tokens — after the
/// opening, before the reasoning's last token — that placed other files than
/// the point before them: the re-selections the reasoning drove.
pub fn reselections(points: &[Point], think: u32) -> usize {
    let placed = |p: &Point| -> BTreeSet<String> { placed_files(p).into_iter().collect() };
    points
        .windows(2)
        .filter(|w| w[1].start_token > 0 && w[1].start_token < think)
        .filter(|w| placed(&w[0]) != placed(&w[1]))
        .count()
}

/// What an arm that projects nothing was placed beyond what it may be: with
/// `seed`, every file a point past the opening placed that no opening point
/// did — the seed files stand from the opening, and nothing joins them —
/// and without it, every file any point placed. In the order first placed.
pub fn beyond_the_seed(points: &[Point], seed: bool) -> Vec<String> {
    let opening: BTreeSet<String> = points
        .iter()
        .filter(|p| seed && p.start_token == 0)
        .flat_map(placed_files)
        .collect();
    let mut out: Vec<String> = Vec::new();
    for path in points.iter().flat_map(placed_files) {
        if !opening.contains(&path) && !out.contains(&path) {
            out.push(path);
        }
    }
    out
}

/// Whether the point of `series` governing token `t` placed an answer file.
pub fn placed_at(series: &[(u32, bool)], t: u32) -> bool {
    series
        .iter()
        .take_while(|(start, _)| *start <= t)
        .last()
        .is_some_and(|(_, placed)| *placed)
}

/// The token the answer's first token is read at, the think block `think`
/// tokens long (`None` for a turn that did not reason).
pub fn answer_token(think: Option<u32>) -> u32 {
    think.unwrap_or(0) + 1
}

/// The reading of `points` for `files`, the think block `think` tokens long
/// (`None` for a turn that did not reason).
pub fn placement(points: &[Point], files: &[String], think: Option<u32>) -> Placement {
    let series: Vec<(u32, bool)> = points
        .iter()
        .map(|p| (p.start_token, places(p, files)))
        .collect();
    let at = |t: u32| placed_at(&series, t);
    let first_answer = answer_token(think);
    let files_at_answer = points
        .iter()
        .take_while(|p| p.start_token <= first_answer)
        .last()
        .map(placed_files)
        .unwrap_or_default();
    let mut files_ever: Vec<String> = Vec::new();
    for path in points.iter().flat_map(placed_files) {
        if !files_ever.contains(&path) {
            files_ever.push(path);
        }
    }
    let think = think.unwrap_or(0);
    Placement {
        points: points.len(),
        in_thinking: reselections(points, think),
        opening: at(0),
        think_end: at(think.saturating_sub(1)),
        first_answer: at(first_answer),
        ever: series.iter().any(|(_, p)| *p),
        series,
        files_at_answer,
        files_ever,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(start: u32, paths: &[&str]) -> Point {
        Point {
            start_token: start,
            placed: paths
                .iter()
                .map(|p| Piece {
                    kind: "Reading".into(),
                    path: Some(p.to_string()),
                })
                .collect(),
            files: Vec::new(),
        }
    }

    /// **A section the knowledge base placed places its file**: the route
    /// names it among the point's `files`, with no reading piece for it.
    #[test]
    fn a_placed_section_places_its_file() {
        let files = vec!["zend/src/a.rs".to_string()];
        let point: Point = serde_json::from_value(serde_json::json!({
            "start_token": 0,
            "placed": [{"kind": "Journal", "tokens": 40}],
            "files": ["candle/zend/src/b.rs", "candle/zend/src/a.rs"],
        }))
        .unwrap();
        assert!(places(&point, &files));
        let other: Point = serde_json::from_value(serde_json::json!({
            "start_token": 0,
            "files": ["candle/zend/src/ba.rs"],
        }))
        .unwrap();
        assert!(!places(&other, &files));
    }

    #[test]
    fn a_path_is_the_file_with_or_without_its_repository() {
        assert!(is_file("candle/zend/src/a.rs", "zend/src/a.rs"));
        assert!(is_file("zend/src/a.rs", "zend/src/a.rs"));
        assert!(!is_file("candle/zend/src/ba.rs", "zend/src/a.rs"));
    }

    /// **The reasoning brings the file in**: missed at the opening, placed by
    /// the reprojection at 256 inside a 300-token think block, so held at the
    /// think block's end and at the answer's first token.
    #[test]
    fn a_file_reached_while_reasoning_is_read_at_each_mark() {
        let files = vec!["zend/src/a.rs".to_string()];
        let points = [
            point(0, &["candle/zend/src/other.rs"]),
            point(128, &[]),
            point(256, &["candle/zend/src/a.rs"]),
            point(301, &["candle/zend/src/a.rs"]),
        ];
        let p = placement(&points, &files, Some(300));
        assert_eq!(
            p,
            Placement {
                points: 4,
                in_thinking: 2,
                opening: false,
                think_end: true,
                first_answer: true,
                ever: true,
                series: vec![(0, false), (128, false), (256, true), (301, true)],
                files_at_answer: vec!["candle/zend/src/a.rs".to_string()],
                files_ever: vec![
                    "candle/zend/src/other.rs".to_string(),
                    "candle/zend/src/a.rs".to_string(),
                ],
            }
        );
    }

    /// **Every file placed is kept, answer file or not**: the point governing
    /// the answer's first token (301, past a 300-token think block) gives its
    /// sections' files then its readings', each once; the turn's whole list
    /// keeps first-placed order. A folder piece names no placed file.
    #[test]
    fn every_placed_file_is_kept() {
        let files = vec!["zend/src/a.rs".to_string()];
        let opening: Point = serde_json::from_value(serde_json::json!({
            "start_token": 0,
            "placed": [{"kind": "Folder", "path": "candle/docs"}],
            "files": ["candle/docs/tool-system.md", "candle/AGENTS.md"],
        }))
        .unwrap();
        let answer: Point = serde_json::from_value(serde_json::json!({
            "start_token": 301,
            "placed": [
                {"kind": "Reading", "path": "candle/zend/src/a.rs"},
                {"kind": "Reading", "path": "candle/AGENTS.md"},
            ],
            "files": ["candle/AGENTS.md"],
        }))
        .unwrap();
        let p = placement(&[opening, answer], &files, Some(300));
        assert_eq!(
            p.files_at_answer,
            vec![
                "candle/AGENTS.md".to_string(),
                "candle/zend/src/a.rs".to_string()
            ]
        );
        assert_eq!(
            p.files_ever,
            vec![
                "candle/docs/tool-system.md".to_string(),
                "candle/AGENTS.md".to_string(),
                "candle/zend/src/a.rs".to_string(),
            ]
        );
    }

    /// A line recorded before the file lists were kept reads them as empty,
    /// and an empty list is not written.
    #[test]
    fn an_older_placement_reads_without_its_files() {
        let old = r#"{"points":1,"in_thinking":0,"opening":true,"think_end":true,
            "first_answer":true,"ever":true,"series":[[0,true]]}"#;
        let p: Placement = serde_json::from_str(old).unwrap();
        assert!(p.files_at_answer.is_empty() && p.files_ever.is_empty());
        assert!(!serde_json::to_string(&p).unwrap().contains("files_"));
    }

    /// **Held, the opening's working set stands to the end of reasoning**,
    /// and only the `</think>` reprojection reaches the file.
    #[test]
    fn a_held_turn_places_the_file_only_after_its_reasoning() {
        let files = vec!["zend/src/a.rs".to_string()];
        let points = [point(0, &[]), point(301, &["candle/zend/src/a.rs"])];
        let p = placement(&points, &files, Some(300));
        assert_eq!(
            (p.in_thinking, p.opening, p.think_end, p.first_answer),
            (0, false, false, true)
        );
    }

    /// **Only a point that placed other files is a re-selection**: a held
    /// turn records a point at each boundary of its reasoning (100, 200) on
    /// the files it opened with, and re-selects at none; its `</think>`
    /// reprojection (301) is past the block. A turn that reprojects in full
    /// places a new file at 200 and drops one at 250: two re-selections, and
    /// the point at 100 that changed nothing is none. A file placed twice in
    /// another order is the same files.
    #[test]
    fn a_point_that_places_the_same_files_is_no_reselection() {
        let held = [
            point(0, &["r/x.rs", "r/y.rs"]),
            point(100, &["r/x.rs", "r/y.rs"]),
            point(200, &["r/y.rs", "r/x.rs"]),
            point(301, &["r/a.rs"]),
        ];
        assert_eq!(reselections(&held, 300), 0);
        assert_eq!(placement(&held, &[], Some(300)).in_thinking, 0);
        let full = [
            point(0, &["r/x.rs"]),
            point(100, &["r/x.rs"]),
            point(200, &["r/x.rs", "r/a.rs"]),
            point(250, &["r/a.rs"]),
            point(301, &["r/b.rs"]),
        ];
        assert_eq!(reselections(&full, 300), 2);
        // The opening's own points are no re-selection, whatever they place.
        let opening = [point(0, &[]), point(0, &["r/x.rs"]), point(0, &["r/y.rs"])];
        assert_eq!(reselections(&opening, 300), 0);
        assert_eq!(reselections(&[], 300), 0);
    }

    /// **An arm that projects nothing is placed nothing past its seed files.**
    /// Seeded, the files its opening points placed stand and a file a later
    /// point brings in is beyond them; unseeded, every placed file is.
    #[test]
    fn a_file_placed_past_the_opening_is_beyond_the_seed() {
        let seeded = [
            point(0, &["r/README.md"]),
            point(0, &["r/README.md", "r/AGENTS.md"]),
            point(254, &["r/README.md", "r/AGENTS.md", "r/src/fault.rs"]),
            point(400, &["r/src/fault.rs", "r/src/other.rs"]),
        ];
        assert_eq!(
            beyond_the_seed(&seeded, true),
            vec!["r/src/fault.rs".to_string(), "r/src/other.rs".to_string()]
        );
        assert_eq!(beyond_the_seed(&seeded[..2], true), Vec::<String>::new());
        assert_eq!(
            beyond_the_seed(&seeded[..2], false),
            vec!["r/README.md".to_string(), "r/AGENTS.md".to_string()]
        );
        assert_eq!(
            beyond_the_seed(&[point(0, &[])], false),
            Vec::<String>::new()
        );
    }

    /// A folder or a journal is no reading of the file, whatever it names.
    #[test]
    fn only_a_reading_places_a_file() {
        let files = vec!["zend/src/a.rs".to_string()];
        let folder = Point {
            start_token: 0,
            placed: vec![Piece {
                kind: "Folder".into(),
                path: Some("candle/zend/src/a.rs".into()),
            }],
            files: Vec::new(),
        };
        assert!(!places(&folder, &files));
        assert_eq!(placement(&[], &files, None), Placement::default());
    }
}
