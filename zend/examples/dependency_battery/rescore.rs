//! A recorded run scored again under a battery's key (`dependency_battery
//! rescore`).
//!
//! A run scores each answer as it lands and keeps the score on the answer's
//! line beside the answer's text (`run.rs`), so a line holds the judgment of
//! the key its run was made with. When a key is corrected, the runs made
//! before it are scored again from the text they kept: each line's `recall`
//! and `missed` are worked out from its `answer` and the `expect` the given
//! battery lists for its question, by the rule every run scores with
//! (`score::recall`).
//!
//! - **A line the key judges as its run did is written as it was read**, byte
//!   for byte: nothing is parsed and printed again, so a file scored under an
//!   unchanged key is the same file.
//! - **A line the key judges otherwise** has its `recall` and `missed`
//!   replaced and every other field left where and as it was. Its view
//!   (`view.rs`) is per expected item: `named` is judged again with the
//!   answer, and a view of another number of items than the key now lists
//!   describes items the key no longer has, so it is left out and the line
//!   drops from the in-view table rather than being counted under the wrong
//!   items.
//! - **A line whose question the battery does not list is refused**, with the
//!   whole file: a run is scored whole or not at all.
//!
//! What a line records of its question's answer *files* — its placements, and
//! R1's retrieval hit — was read from the daemon while the run was made and is
//! not in the line to be read again; it stands as the run recorded it.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{bail, Context};
use serde_json::Value;

use crate::asked::{key_digest, SAME_SHARE};
use crate::battery::{Battery, Question};
use crate::run::Line;
use crate::score::{names, recall};

/// What the key made of one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Judged as its run judged it: the line is written as it was read.
    Same,
    /// The answer names a larger share of the key's items.
    Rose,
    /// The answer names a smaller share of the key's items.
    Fell,
    /// The same share, of other items.
    Rekeyed,
}

/// One question's lines the key judged otherwise.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Moved {
    pub rose: usize,
    pub fell: usize,
    pub rekeyed: usize,
}

/// What a file's rescoring changed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tally {
    pub lines: usize,
    pub same: usize,
    pub rose: usize,
    pub fell: usize,
    pub rekeyed: usize,
    /// The lines whose view listed another number of items than the key and
    /// was left out.
    pub views_dropped: usize,
    /// The questions with a line judged otherwise, by id.
    pub questions: BTreeMap<String, Moved>,
}

/// One line scored under `key`.
struct Rescored {
    text: String,
    id: String,
    change: Change,
    view_dropped: bool,
}

/// `raw`, one line of an answers file, scored under `key` — each question's
/// expected items by its id.
fn rescored_line(raw: &str, key: &HashMap<&str, &Question>) -> anyhow::Result<Rescored> {
    let line: Line = serde_json::from_str(raw).context("a recorded answer")?;
    let Some(question) = key.get(line.id.as_str()) else {
        bail!("no question `{}` in the battery", line.id);
    };
    let expect = &question.expect;
    // The key a line says it was scored by (`asked.rs`) is the key it is
    // scored by here. The question's own digest is left as recorded: scoring
    // again does not make an answer one to other words.
    let key_now = key_digest(expect, &question.files);
    let key_moved = line.asked.as_ref().is_some_and(|a| a.key != key_now);
    let (share, missed) = recall(&line.answer, expect);
    let named: Vec<bool> = expect.iter().map(|e| names(&line.answer, e)).collect();
    let view_stands = line.view.iter().all(|v| v.named == named);
    let change = if share > line.recall + SAME_SHARE {
        Change::Rose
    } else if share < line.recall - SAME_SHARE {
        Change::Fell
    } else if missed != line.missed || !view_stands {
        Change::Rekeyed
    } else {
        Change::Same
    };
    if change == Change::Same && !key_moved {
        return Ok(Rescored {
            text: raw.to_string(),
            id: line.id,
            change,
            view_dropped: false,
        });
    }
    // Replaced in the line as it was written: a JSON object keeps its keys'
    // order (the workspace's `preserve_order`), so every other field stays
    // where it was.
    let mut value: Value = serde_json::from_str(raw).context("a recorded answer")?;
    let object = value
        .as_object_mut()
        .context("a recorded answer is a JSON object")?;
    if let Some(asked) = object.get_mut("asked").and_then(Value::as_object_mut) {
        asked.insert("key".to_string(), Value::from(key_now));
    }
    if change == Change::Same {
        // Judged as before, under a key whose files alone moved: only the
        // key's digest is replaced.
        return Ok(Rescored {
            text: serde_json::to_string(&value).context("writing a rescored answer")?,
            id: line.id,
            change,
            view_dropped: false,
        });
    }
    object.insert("recall".to_string(), Value::from(share));
    object.insert("missed".to_string(), Value::from(missed));
    let per_item = line
        .view
        .as_ref()
        .is_some_and(|v| v.in_files.len() == expect.len() && v.anywhere.len() == expect.len());
    let view_dropped = line.view.is_some() && !per_item;
    if view_dropped {
        object.retain(|field, _| field != "view");
    } else if let Some(view) = object.get_mut("view").and_then(Value::as_object_mut) {
        view.insert("named".to_string(), Value::from(named));
    }
    Ok(Rescored {
        text: serde_json::to_string(&value).context("writing a rescored answer")?,
        id: line.id,
        change,
        view_dropped,
    })
}

/// `text`, an answers file, scored under `battery`'s key: the file to write,
/// one line per answer, and what changed. Blank lines are not answers and are
/// not written.
pub fn rescored(text: &str, battery: &Battery) -> anyhow::Result<(String, Tally)> {
    let key: HashMap<&str, &Question> = battery
        .questions
        .iter()
        .map(|q| (q.id.as_str(), q))
        .collect();
    let mut out = String::with_capacity(text.len());
    let mut tally = Tally::default();
    for (n, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let line = rescored_line(raw, &key).with_context(|| format!("line {}", n + 1))?;
        out.push_str(&line.text);
        out.push('\n');
        tally.lines += 1;
        tally.views_dropped += line.view_dropped as usize;
        if line.change == Change::Same {
            tally.same += 1;
            continue;
        }
        let moved = tally.questions.entry(line.id).or_default();
        match line.change {
            Change::Rose => {
                tally.rose += 1;
                moved.rose += 1;
            }
            Change::Fell => {
                tally.fell += 1;
                moved.fell += 1;
            }
            Change::Rekeyed | Change::Same => {
                tally.rekeyed += 1;
                moved.rekeyed += 1;
            }
        }
    }
    Ok((out, tally))
}

/// Score the answers file `answers` under the battery at `battery` and write
/// it to `out`. Nothing is written unless every line was scored, and `out` is
/// never the file read: a run's record is not replaced by its rescoring.
pub fn run(answers: &Path, battery: &Path, out: &Path) -> anyhow::Result<Tally> {
    if let (Ok(read), Ok(written)) = (fs::canonicalize(answers), fs::canonicalize(out)) {
        if read == written {
            bail!(
                "{} is the answers file itself: a rescoring is written beside a run, not over it",
                out.display()
            );
        }
    }
    let battery = Battery::load(battery)?;
    let text =
        fs::read_to_string(answers).with_context(|| format!("reading {}", answers.display()))?;
    let (rescored, tally) =
        rescored(&text, &battery).with_context(|| format!("rescoring {}", answers.display()))?;
    fs::write(out, rescored).with_context(|| format!("writing {}", out.display()))?;
    Ok(tally)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::env::temp_dir;
    use std::process;

    use super::*;
    use crate::arms::Arm;
    use crate::asked::{standing, Standing};
    use crate::placement::Placement;
    use crate::run::{lines, scored};
    use crate::view::View;

    fn question(id: &str, expect: &[&str]) -> Question {
        Question {
            id: id.to_string(),
            category: "direct".to_string(),
            question: "Where is it?".to_string(),
            expect: expect.iter().map(|e| e.to_string()).collect(),
            files: vec!["a/scan.rs".to_string()],
            names_file: false,
            retired: None,
        }
    }

    fn battery(questions: Vec<Question>) -> Battery {
        Battery {
            categories: BTreeMap::from([("direct".to_string(), questions.len())]),
            questions,
        }
    }

    /// The line a run under `q`'s key recorded for `answer`, with the digests
    /// of what it was asked.
    fn digested(q: &Question, answer: &str) -> Line {
        scored(
            q,
            Arm::C1,
            1,
            answer,
            &HashSet::new(),
            12,
            Some(3),
            Placement::default(),
            2.5,
        )
    }

    /// The line a run under `q`'s key recorded for `answer` before a line
    /// kept the digests of what it was asked.
    fn recorded(q: &Question, answer: &str) -> Line {
        let mut line = digested(q, answer);
        line.asked = None;
        line
    }

    /// **A rescored line says it is scored by the key it was rescored
    /// under.** A line carrying its digests, its key since corrected: the
    /// key's digest becomes the new key's whether the score moved or not, the
    /// question's stays, and the line then stands against the battery. Under
    /// the key it was recorded with it is written byte for byte.
    #[test]
    fn a_rescored_line_carries_the_keys_digest() {
        let old = question("d1", &["scan.rs", "gpu.rs"]);
        let new_q = question("d1", &["scan.rs", "gpu.rs|carve.rs"]);
        let moved = written(&digested(&old, "It is in `scan.rs` and `carve.rs`."));
        let unmoved = written(&digested(&old, "It is in `scan.rs` and `gpu.rs`."));
        let text = format!("{moved}\n{unmoved}\n");
        let (same, _) = rescored(&text, &battery(vec![old.clone()])).unwrap();
        assert_eq!(same, text);
        let (out, tally) = rescored(&text, &battery(vec![new_q.clone()])).unwrap();
        assert_eq!((tally.rose, tally.same), (1, 1));
        let old_key = key_digest(&old.expect, &old.files);
        let new_key = key_digest(&new_q.expect, &new_q.files);
        assert_eq!(
            out,
            format!(
                "{}\n{}\n",
                moved
                    .replace(
                        r#""recall":0.5,"missed":["gpu.rs"]"#,
                        r#""recall":1.0,"missed":[]"#
                    )
                    .replace(&old_key, &new_key),
                unmoved.replace(&old_key, &new_key)
            )
        );
        for raw in out.lines() {
            let line: Line = serde_json::from_str(raw).unwrap();
            assert_eq!(standing(&line, &new_q), Standing::Current);
        }
    }

    fn written(line: &Line) -> String {
        serde_json::to_string(line).unwrap()
    }

    /// **A spelling the key gains raises the line**: half the old key's items
    /// named, both of the new key's, and nothing else of the line touched.
    #[test]
    fn a_line_rises_when_the_key_accepts_what_it_named() {
        let old = question("d1", &["scan.rs", "gpu.rs"]);
        let raw = written(&recorded(&old, "It is in `scan.rs` and `carve.rs`."));
        assert!(raw.contains(r#""recall":0.5,"missed":["gpu.rs"]"#), "{raw}");
        let new = battery(vec![question("d1", &["scan.rs", "gpu.rs|carve.rs"])]);
        let (out, tally) = rescored(&format!("{raw}\n"), &new).unwrap();
        assert_eq!(
            out,
            format!(
                "{}\n",
                raw.replace(
                    r#""recall":0.5,"missed":["gpu.rs"]"#,
                    r#""recall":1.0,"missed":[]"#
                )
            )
        );
        let back: Line = serde_json::from_str(out.trim_end()).unwrap();
        assert_eq!((back.recall, back.missed), (1.0, Vec::<String>::new()));
        assert_eq!(
            tally,
            Tally {
                lines: 1,
                rose: 1,
                questions: BTreeMap::from([(
                    "d1".to_string(),
                    Moved {
                        rose: 1,
                        ..Moved::default()
                    }
                )]),
                ..Tally::default()
            }
        );
    }

    /// **A spelling the key tightens lowers the line** that named only the
    /// name containing it: `chunk_alloc.rs` is not `sequence_ops/alloc.rs`.
    #[test]
    fn a_line_falls_when_the_key_no_longer_takes_a_containing_name() {
        let old = question("d1", &["scan.rs", "alloc.rs"]);
        let raw = written(&recorded(
            &old,
            "`scan.rs` calls into `alloc/chunk_alloc.rs`.",
        ));
        assert!(raw.contains(r#""recall":1.0,"missed":[]"#), "{raw}");
        let new = battery(vec![question("d1", &["scan.rs", "sequence_ops/alloc.rs"])]);
        let (out, tally) = rescored(&raw, &new).unwrap();
        assert_eq!(
            out,
            format!(
                "{}\n",
                raw.replace(
                    r#""recall":1.0,"missed":[]"#,
                    r#""recall":0.5,"missed":["sequence_ops/alloc.rs"]"#
                )
            )
        );
        let back: Line = serde_json::from_str(out.trim_end()).unwrap();
        assert_eq!(
            (back.recall, back.missed),
            (0.5, vec!["sequence_ops/alloc.rs".to_string()])
        );
        assert_eq!((tally.lines, tally.fell, tally.same), (1, 1, 0));
        assert_eq!(
            tally.questions["d1"],
            Moved {
                fell: 1,
                ..Moved::default()
            }
        );
    }

    /// **A line under the key it was scored with is unchanged**: two of
    /// three items named before and after.
    #[test]
    fn a_line_under_its_own_key_keeps_its_score() {
        let q = question("d1", &["scan.rs", "gpu.rs", "x|y"]);
        let raw = written(&recorded(&q, "scan.rs and y"));
        let (out, tally) = rescored(&raw, &battery(vec![q])).unwrap();
        assert_eq!(out, format!("{raw}\n"));
        let back: Line = serde_json::from_str(out.trim_end()).unwrap();
        assert_eq!(
            (back.recall, back.missed),
            (2.0 / 3.0, vec!["gpu.rs".to_string()])
        );
        assert_eq!(
            tally,
            Tally {
                lines: 1,
                same: 1,
                ..Tally::default()
            }
        );
    }

    /// **A line of a question the battery does not list is refused**, and
    /// the file with it: the line before it is not written either.
    #[test]
    fn a_line_of_an_unknown_question_is_refused() {
        let known = question("d1", &["scan.rs"]);
        let unknown = question("zz9", &["scan.rs"]);
        let text = format!(
            "{}\n{}\n",
            written(&recorded(&known, "scan.rs")),
            written(&recorded(&unknown, "scan.rs"))
        );
        let err = rescored(&text, &battery(vec![known])).unwrap_err();
        assert_eq!(
            format!("{err:#}"),
            "line 2: no question `zz9` in the battery"
        );
    }

    /// **A line whose key did not change is written byte for byte**, however
    /// it was written: its fields out of the order a run writes them, a
    /// number no run prints that way, a field no run writes now.
    #[test]
    fn a_line_whose_key_did_not_change_is_byte_identical() {
        let raw = r#"{"run":2, "arm":"c1","id":"d1","category":"direct","names_file":false,"recall":0.50,"missed":["gpu.rs"],"grounding":null,"ungrounded":[],"completion_tokens":7,"think":null,"placement":{"points":0,"in_thinking":0,"opening":false,"think_end":false,"first_answer":false,"ever":false,"series":[]},"secs":1.250,"answer":"It is in scan.rs.","legacy":true}"#;
        let key = battery(vec![question("d1", &["scan.rs", "gpu.rs"])]);
        let (out, tally) = rescored(raw, &key).unwrap();
        assert_eq!(out.as_bytes(), format!("{raw}\n").as_bytes());
        assert_eq!((tally.lines, tally.same), (1, 1));
        assert!(tally.questions.is_empty());
    }

    /// **A changed line keeps every other field where it was**: the fields'
    /// order as written, and a field no run writes now.
    #[test]
    fn a_changed_line_keeps_its_other_fields_in_place() {
        let raw = r#"{"run":2,"arm":"c1","id":"d1","category":"direct","names_file":false,"missed":["gpu.rs"],"recall":0.5,"grounding":null,"ungrounded":[],"completion_tokens":7,"think":null,"placement":{"points":0,"in_thinking":0,"opening":false,"think_end":false,"first_answer":false,"ever":false,"series":[]},"secs":1.25,"answer":"It is in scan.rs.","legacy":true}"#;
        let key = battery(vec![question("d1", &["scan.rs"])]);
        let (out, _) = rescored(raw, &key).unwrap();
        assert_eq!(
            out,
            format!(
                "{}\n",
                raw.replace(
                    r#""missed":["gpu.rs"],"recall":0.5"#,
                    r#""missed":[],"recall":1.0"#
                )
            )
        );
    }

    /// **A view of as many items as the key lists is judged again with the
    /// answer**: what was in view stands, what the answer named is the key's.
    #[test]
    fn a_views_named_items_follow_the_key() {
        let old = question("d1", &["scan.rs", "gpu.rs"]);
        let mut line = recorded(&old, "It is in `scan.rs` and `carve.rs`.");
        line.view = Some(View {
            in_files: vec![true, false],
            anywhere: vec![true, true],
            named: vec![true, false],
            files: Vec::new(),
        });
        let raw = written(&line);
        let view =
            r#""view":{"in_files":[true,false],"anywhere":[true,true],"named":[true,false]}"#;
        assert!(raw.ends_with(&format!("{view}}}")), "{raw}");
        let new = battery(vec![question("d1", &["scan.rs", "gpu.rs|carve.rs"])]);
        let (out, tally) = rescored(&raw, &new).unwrap();
        let back: Line = serde_json::from_str(out.trim_end()).unwrap();
        assert_eq!(
            back.view,
            Some(View {
                in_files: vec![true, false],
                anywhere: vec![true, true],
                named: vec![true, true],
                files: Vec::new(),
            })
        );
        assert_eq!((back.recall, tally.rose, tally.views_dropped), (1.0, 1, 0));
    }

    /// **A view of another number of items than the key lists is left out**:
    /// the key drops an item the answer named, the share named stays whole,
    /// and the line no longer carries a view of three items.
    #[test]
    fn a_view_of_items_the_key_dropped_is_left_out() {
        let old = question("d1", &["scan.rs", "mod.rs", "gpu.rs"]);
        let mut line = recorded(&old, "scan.rs, record/mod.rs and gpu.rs");
        line.view = Some(View {
            in_files: vec![true, true, false],
            anywhere: vec![true, true, true],
            named: vec![true, true, true],
            files: Vec::new(),
        });
        let raw = written(&line);
        let view = r#","view":{"in_files":[true,true,false],"anywhere":[true,true,true],"named":[true,true,true]}"#;
        assert!(raw.contains(view), "{raw}");
        let new = battery(vec![question("d1", &["scan.rs", "gpu.rs"])]);
        let (out, tally) = rescored(&raw, &new).unwrap();
        assert_eq!(out, format!("{}\n", raw.replace(view, "")));
        assert_eq!(
            tally,
            Tally {
                lines: 1,
                rekeyed: 1,
                views_dropped: 1,
                questions: BTreeMap::from([(
                    "d1".to_string(),
                    Moved {
                        rekeyed: 1,
                        ..Moved::default()
                    }
                )]),
                ..Tally::default()
            }
        );
    }

    /// **A file is scored line by line and written whole**: a blank line is
    /// no answer, each question is scored by its own items, and the file
    /// written is read back as `analyse` reads one.
    #[test]
    fn a_file_is_scored_line_by_line() {
        let d1 = question("d1", &["scan.rs", "gpu.rs"]);
        let d2 = question("d2", &["carve.rs"]);
        let first = written(&recorded(&d1, "scan.rs"));
        let second = written(&recorded(&d2, "carve.rs"));
        let dir = temp_dir().join(format!("battery-rescore-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (answers, key, out) = (
            dir.join("answers.jsonl"),
            dir.join("battery.yaml"),
            dir.join("rescored.jsonl"),
        );
        fs::write(&answers, format!("{first}\r\n\n{second}\n")).unwrap();
        fs::write(
            &key,
            "categories: { direct: 2 }\nquestions:\n  - { id: d1, category: direct, question: q, expect: [scan.rs], files: [a.rs], names_file: false }\n  - { id: d2, category: direct, question: q, expect: [carve.rs, gpu.rs], files: [a.rs], names_file: false }\n",
        )
        .unwrap();
        let tally = run(&answers, &key, &out).unwrap();
        let refused = run(&answers, &key, &answers).unwrap_err();
        let read_back = lines(&out).unwrap();
        let text = fs::read_to_string(&out).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            text,
            format!(
                "{}\n{}\n",
                first.replace(
                    r#""recall":0.5,"missed":["gpu.rs"]"#,
                    r#""recall":1.0,"missed":[]"#
                ),
                second.replace(
                    r#""recall":1.0,"missed":[]"#,
                    r#""recall":0.5,"missed":["gpu.rs"]"#
                )
            )
        );
        assert_eq!(
            read_back
                .iter()
                .map(|l| (l.id.as_str(), l.recall))
                .collect::<Vec<_>>(),
            vec![("d1", 1.0), ("d2", 0.5)]
        );
        assert_eq!(
            (tally.lines, tally.same, tally.rose, tally.fell),
            (2, 0, 1, 1)
        );
        assert!(
            format!("{refused:#}").ends_with(
                "is the answers file itself: a rescoring is written beside a run, not over it"
            ),
            "{refused:#}"
        );
    }

    /// **A failed line is scored as its run scored it**: no answer, so no
    /// item named, and every item of the key missed.
    #[test]
    fn a_failed_line_misses_every_item_of_the_key() {
        let old = question("d1", &["scan.rs", "gpu.rs"]);
        let mut line = recorded(&old, "");
        line.error = Some("connection refused".to_string());
        let new = battery(vec![question("d1", &["scan.rs"])]);
        let (out, tally) = rescored(&written(&line), &new).unwrap();
        let back: Line = serde_json::from_str(out.trim_end()).unwrap();
        assert_eq!(
            (back.recall, back.missed, back.error),
            (
                0.0,
                vec!["scan.rs".to_string()],
                Some("connection refused".to_string())
            )
        );
        assert_eq!((tally.rekeyed, tally.views_dropped), (1, 0));
    }
}
