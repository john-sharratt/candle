//! What a recorded answer was an answer *to*: the question as its run asked
//! it and the key its run scored it by, kept on the answer's line as two
//! digests ([`Asked`]), so a line is never read as an answer to a question the
//! battery has since reworded, or as a score under a key it has since
//! corrected.
//!
//! A results file outlives the battery it was made with: a run is taken up
//! again from it (`run::recorded`), and analysed from it, after the yaml has
//! been edited. Keyed by arm, run and id alone, a line recorded before an edit
//! would stand as the edited question's answer. Each line is instead held
//! against the battery now loaded ([`standing`]):
//!
//! - a line that carries its digests stands when both are the battery's;
//! - a line recorded before digests were kept cannot say how its question was
//!   worded, and stands when the battery's key gives its stored answer the
//!   score the line records — what `rescore` leaves every line as.
//!
//! A line that does not stand is asked again by a run and left out of an
//! analysis given the battery.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::battery::Question;
use crate::run::Line;
use crate::score::recall;

/// Two recalls of one answer closer than this are the same share of items.
pub const SAME_SHARE: f64 = 1e-9;

/// The question a line answers, as two digests of 16 hex digits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Asked {
    /// Of the question's text.
    pub question: String,
    /// Of its expected items and its answer files, each in order.
    pub key: String,
}

/// The first 16 hex digits of the SHA-256 of `parts`, each closed by a NUL so
/// no two lists of parts run together into the same bytes.
fn digest<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
    let mut h = Sha256::new();
    for part in parts {
        h.update(part.as_bytes());
        h.update([0u8]);
    }
    h.finalize()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The digest of a key: `expect`, then `files`, a NUL more between the two.
pub fn key_digest(expect: &[String], files: &[String]) -> String {
    digest(
        expect
            .iter()
            .map(String::as_str)
            .chain([""])
            .chain(files.iter().map(String::as_str)),
    )
}

/// `q` as a line records it.
pub fn asked(q: &Question) -> Asked {
    Asked {
        question: digest([q.question.as_str()]),
        key: key_digest(&q.expect, &q.files),
    }
}

/// How a recorded line stands against the battery's question of its id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standing {
    /// An answer to the question as the battery asks it, scored by its key.
    Current,
    /// An answer to the question in other words.
    Reworded,
    /// Scored by another key.
    Rekeyed,
}

/// How `line` stands against `q`, the battery's question of its id.
pub fn standing(line: &Line, q: &Question) -> Standing {
    match &line.asked {
        Some(a) => {
            let now = asked(q);
            if a.question != now.question {
                Standing::Reworded
            } else if a.key != now.key {
                Standing::Rekeyed
            } else {
                Standing::Current
            }
        }
        None => {
            let (share, missed) = recall(&line.answer, &q.expect);
            if (share - line.recall).abs() > SAME_SHARE || missed != line.missed {
                Standing::Rekeyed
            } else {
                Standing::Current
            }
        }
    }
}

/// A results file's lines as an analysis reads them, and what was left out.
#[derive(Debug, Clone, Default)]
pub struct Standings {
    /// The failed lines, and of the answered ones the latest of each arm, run
    /// and question that stands, in the file's order.
    pub lines: Vec<Line>,
    /// Answers of a question asked again later in the file.
    pub superseded: usize,
    /// Answers to a question the battery words otherwise.
    pub reworded: usize,
    /// Answers scored by another key than the battery's.
    pub rekeyed: usize,
    /// Answers of a question the battery does not ask.
    pub unlisted: usize,
}

/// `lines` as an analysis reads them. An answer a run asked again — its
/// question reworded, its key corrected, or refused when it was recorded —
/// is followed in the file by the answer that replaced it, and only the
/// latest answer of an arm, run and question stands. Given the battery's
/// `questions`, an answer that does not stand against them ([`standing`]) is
/// left out too, and one of a question they do not hold. Failed lines are
/// kept as they are: they answer nothing and count as failures.
pub fn current(lines: Vec<Line>, questions: Option<&[Question]>) -> Standings {
    let by_id: Option<HashMap<&str, &Question>> =
        questions.map(|qs| qs.iter().map(|q| (q.id.as_str(), q)).collect());
    let mut out = Standings::default();
    let mut kept: Vec<Option<Line>> = Vec::with_capacity(lines.len());
    let mut latest: HashMap<(String, u32, String), usize> = HashMap::new();
    for line in lines {
        if line.error.is_some() {
            kept.push(Some(line));
            continue;
        }
        if let Some(by_id) = &by_id {
            match by_id.get(line.id.as_str()).map(|q| standing(&line, q)) {
                Some(Standing::Current) => {}
                Some(Standing::Reworded) => {
                    out.reworded += 1;
                    continue;
                }
                Some(Standing::Rekeyed) => {
                    out.rekeyed += 1;
                    continue;
                }
                None => {
                    out.unlisted += 1;
                    continue;
                }
            }
        }
        let key = (line.arm.clone(), line.run, line.id.clone());
        if let Some(earlier) = latest.insert(key, kept.len()) {
            kept[earlier] = None;
            out.superseded += 1;
        }
        kept.push(Some(line));
    }
    out.lines = kept.into_iter().flatten().collect();
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::arms::Arm;
    use crate::placement::Placement;
    use crate::run::scored;

    fn question() -> Question {
        Question {
            id: "d1".into(),
            category: "direct".into(),
            question: "Where is it?".into(),
            expect: vec!["scan.rs".into(), "gpu.rs".into()],
            files: vec!["a/scan.rs".into()],
            names_file: false,
            retired: None,
        }
    }

    fn line(q: &Question, text: &str) -> Line {
        scored(
            q,
            Arm::C1,
            1,
            text,
            &HashSet::new(),
            1,
            None,
            Placement::default(),
            1.0,
        )
    }

    /// **The digests are of the text and of the key**, to the byte: SHA-256
    /// of `Where is it?\0`, and of `scan.rs\0gpu.rs\0\0a/scan.rs\0`.
    #[test]
    fn a_question_is_recorded_as_two_digests() {
        assert_eq!(
            asked(&question()),
            Asked {
                question: "9d9fb7cfeb892f36".into(),
                key: "1006c36ad539ba51".into(),
            }
        );
    }

    /// **An item moved from the key to the files is another key**: the two
    /// lists do not run together.
    #[test]
    fn the_key_digest_keeps_items_and_files_apart() {
        let both = key_digest(&["a".into(), "b".into()], &[]);
        let split = key_digest(&["a".into()], &["b".into()]);
        assert_ne!(both, split);
        assert_ne!(
            key_digest(&["ab".into()], &[]),
            key_digest(&["a".into(), "b".into()], &[])
        );
    }

    /// **A line stands only as an answer to the battery's question under the
    /// battery's key.** One a run records carries the question's digests: it
    /// stands, and stops standing when the text changes (reworded) or an
    /// expected item or an answer file does (rekeyed).
    #[test]
    fn a_line_with_digests_stands_by_them() {
        let q = question();
        let l = line(&q, "It is in scan.rs.");
        assert_eq!(l.asked, Some(asked(&q)));
        assert_eq!(standing(&l, &q), Standing::Current);
        let reworded = Question {
            question: "Where is the scan?".into(),
            ..q.clone()
        };
        assert_eq!(standing(&l, &reworded), Standing::Reworded);
        let rekeyed = Question {
            expect: vec!["scan.rs".into()],
            ..q.clone()
        };
        assert_eq!(standing(&l, &rekeyed), Standing::Rekeyed);
        let other_file = Question {
            files: vec!["b/scan.rs".into()],
            ..q.clone()
        };
        assert_eq!(standing(&l, &other_file), Standing::Rekeyed);
    }

    /// **An analysis reads the latest standing answer of each arm, run and
    /// question.** An answer asked again is superseded by the one after it;
    /// given the battery, an answer to other words, one under another key and
    /// one of a question it does not ask are left out; a failed line stays.
    #[test]
    fn an_analysis_reads_the_latest_standing_answers() {
        let q = question();
        let first = line(&q, "nothing");
        let again = line(&q, "It is in scan.rs.");
        let mut failed = line(&q, "");
        failed.error = Some("boom".into());
        let mut other_run = line(&q, "gpu.rs");
        other_run.run = 2;
        let read = current(
            vec![
                first.clone(),
                failed.clone(),
                again.clone(),
                other_run.clone(),
            ],
            None,
        );
        assert_eq!(read.superseded, 1);
        assert_eq!(
            read.lines
                .iter()
                .map(|l| (l.run, l.answer.as_str(), l.error.is_some()))
                .collect::<Vec<_>>(),
            vec![
                (1, "", true),
                (1, "It is in scan.rs.", false),
                (2, "gpu.rs", false)
            ]
        );

        let reworded = Question {
            question: "Where is the scan?".into(),
            ..q.clone()
        };
        let fresh = line(&reworded, "scan.rs and gpu.rs");
        let mut elsewhere = line(&q, "x");
        elsewhere.id = "zz9".into();
        let read = current(
            vec![first, failed, again, fresh, elsewhere],
            Some(&[reworded]),
        );
        assert_eq!(
            (read.reworded, read.rekeyed, read.unlisted, read.superseded),
            (2, 0, 1, 0)
        );
        assert_eq!(
            read.lines
                .iter()
                .map(|l| (l.answer.as_str(), l.error.is_some()))
                .collect::<Vec<_>>(),
            vec![("", true), ("scan.rs and gpu.rs", false)]
        );
    }

    /// **A line recorded before digests stands by its score**: while the key
    /// gives its stored answer the recall and missed items it records, and
    /// not once the key judges the answer otherwise.
    #[test]
    fn a_line_without_digests_stands_by_its_score() {
        let q = question();
        let mut old = line(&q, "It is in scan.rs.");
        old.asked = None;
        assert_eq!(
            (old.recall, old.missed.clone()),
            (0.5, vec!["gpu.rs".to_string()])
        );
        assert_eq!(standing(&old, &q), Standing::Current);
        let rekeyed = Question {
            expect: vec!["scan.rs".into()],
            ..q.clone()
        };
        assert_eq!(standing(&old, &rekeyed), Standing::Rekeyed);
        // The same share of other items is another key's score too.
        let swapped = Question {
            expect: vec!["scan.rs".into(), "cpu.rs".into()],
            ..q
        };
        assert_eq!(standing(&old, &swapped), Standing::Rekeyed);
    }
}
