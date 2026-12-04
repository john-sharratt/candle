//! Every calibration of the knowledge base read back as it was written, and
//! every unit whose calibration failed, for a review of what the drafts asked.
//!
//! A calibration is distilled provenance-only, which drops its turns' tokens;
//! the words it asked are kept in its metadata
//! (`Substrate::CALIBRATION_QUESTIONS_KEY`), and what it calibrates in its
//! subject and marker ([`super::run::calibration_meta`]). A unit whose draft
//! wrote nothing has no calibration at all, only its failure count
//! ([`super::failures`]).

use std::collections::{BTreeMap, HashMap, HashSet};

use candle_conversation::ConversationEngine;
use serde::Serialize;

use super::failures;
use super::grounding::{grounding, Grounding};
use super::run::MARKER_KEY;
use super::spec::CalibrateSpec;
use crate::files::unit_sections::{self, SectionText};
use crate::layers::keys::SUBJECT_KEY;

/// One calibration as it was sealed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CalibrationView {
    pub timeline: u64,
    /// The file it calibrates, by its workspace path.
    pub subject: String,
    /// The unit it calibrates: `{content key}#{first}-{last}`.
    pub unit: String,
    pub marker: String,
    /// Committed: an unarchived calibration is still being sealed, or a
    /// crash's.
    pub archived: bool,
    /// What it asked, in turn order.
    pub questions: Vec<String>,
    /// How many of the names it asked about its section and file hold;
    /// `None` where this process holds no sealed text of the section.
    pub grounding: Option<Grounding>,
}

/// One unit's recorded failures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FailureView {
    pub unit: String,
    /// The file the unit is a section of, by its workspace path.
    pub subject: String,
    pub marker: String,
    pub tries: u32,
    /// When its count was last written, in milliseconds since the epoch.
    pub written_ms: u64,
}

/// Every calibration and every recorded failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Review {
    pub calibrations: Vec<CalibrationView>,
    pub failures: Vec<FailureView>,
}

/// What a calibration's questions show on their face, without reading the
/// file they are about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Flag {
    /// It kept no question.
    Empty,
    /// Fewer than [`FEW`] questions.
    Few,
    /// A question asked twice, ignoring case and surrounding space.
    Repeated,
    /// A line with no `?`: a statement, a heading, a refusal.
    NotAQuestion,
    /// Wording a draft uses when it does not see its file: "does not exist",
    /// "I need to read", `file_read`, …
    Refusal,
    /// Sealed but never archived: a crash's, or still being sealed.
    Unarchived,
    /// Under half the names it asks about are anywhere in its file
    /// ([`Grounding::invented`]).
    Invented,
    /// Its names are its file's, but under half are in its own section
    /// ([`Grounding::elsewhere`]).
    Elsewhere,
}

/// Fewer questions than this is [`Flag::Few`].
pub const FEW: usize = 3;

/// Lowercased wording a draft that does not see its file writes in place of a
/// question (BlackWorld, 2026-12-03).
const REFUSALS: [&str; 10] = [
    "does not exist",
    "doesn't exist",
    "not in the knowledge base",
    "not in my knowledge base",
    "i don't have",
    "i do not have",
    "i need to",
    "file_read",
    "no questions can",
    "not shown in the provided",
];

/// What `questions`, `archived` or not, show on their face and against their
/// section's text (`grounding`, where held), in [`Flag`]'s order.
pub fn flags(questions: &[String], archived: bool, grounding: Option<Grounding>) -> Vec<Flag> {
    let mut out = Vec::new();
    if questions.is_empty() {
        out.push(Flag::Empty);
    } else if questions.len() < FEW {
        out.push(Flag::Few);
    }
    let mut seen = HashSet::new();
    if !questions
        .iter()
        .all(|q| seen.insert(q.trim().to_lowercase()))
    {
        out.push(Flag::Repeated);
    }
    if questions.iter().any(|q| !q.contains('?')) {
        out.push(Flag::NotAQuestion);
    }
    if questions.iter().any(|q| {
        let q = q.to_lowercase();
        REFUSALS.iter().any(|r| q.contains(r))
    }) {
        out.push(Flag::Refusal);
    }
    if !archived {
        out.push(Flag::Unarchived);
    }
    if grounding.is_some_and(|g| g.invented()) {
        out.push(Flag::Invented);
    }
    if grounding.is_some_and(|g| g.elsewhere()) {
        out.push(Flag::Elsewhere);
    }
    out
}

/// `c`'s flags ([`flags`]).
pub fn flags_of(c: &CalibrationView) -> Vec<Flag> {
    flags(&c.questions, c.archived, c.grounding)
}

/// A review counted: its calibrations, questions and failures, and how many
/// calibrations show each flag.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Summary {
    pub calibrations: usize,
    pub subjects: usize,
    pub questions: usize,
    /// Units with a failure recorded, and those whose tries have run out.
    pub failed_units: usize,
    pub exhausted_units: usize,
    pub flagged: BTreeMap<String, usize>,
    /// The sets grounding was checked for, and those flagged `invented` or
    /// `elsewhere`, split by whether they calibrate a file's first section —
    /// sealed behind its lead alone — or a later one, sealed behind the
    /// sections before it too.
    pub by_position: BTreeMap<String, PositionCounts>,
}

/// One section position's grounded sets ([`Summary::by_position`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PositionCounts {
    pub checked: usize,
    pub invented: usize,
    pub elsewhere: usize,
}

/// Where in its file a unit's section stands: `first` from line 1, `later`
/// otherwise.
fn position_of(unit: &str) -> &'static str {
    match unit_parts(unit) {
        Some((_, _, 1, _)) => "first",
        _ => "later",
    }
}

/// `review` counted; a unit's tries run out at `max_tries`.
pub fn summary(review: &Review, max_tries: u32) -> Summary {
    let mut flagged: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_position: BTreeMap<String, PositionCounts> = BTreeMap::new();
    for c in &review.calibrations {
        for f in flags_of(c) {
            *flagged.entry(flag_name(f)).or_default() += 1;
        }
        if let Some(g) = c.grounding {
            let at = by_position
                .entry(position_of(&c.unit).to_string())
                .or_default();
            at.checked += 1;
            at.invented += usize::from(g.invented());
            at.elsewhere += usize::from(g.elsewhere());
        }
    }
    let subjects: HashSet<&str> = review
        .calibrations
        .iter()
        .map(|c| c.subject.as_str())
        .collect();
    Summary {
        calibrations: review.calibrations.len(),
        subjects: subjects.len(),
        questions: review.calibrations.iter().map(|c| c.questions.len()).sum(),
        failed_units: review.failures.len(),
        exhausted_units: review
            .failures
            .iter()
            .filter(|f| f.tries >= max_tries)
            .count(),
        flagged,
        by_position,
    }
}

/// A flag's name as it is written: `not_a_question`.
fn flag_name(flag: Flag) -> String {
    serde_json::to_value(flag)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

/// `review`'s calibrations `offset..offset + limit` as text, one block each —
/// `## {timeline} {subject} {unit} [{flags}] names={n} section={s} file={f}`
/// (`names=?` where the section is not held), then one question a line — and,
/// on the page that reaches the end, every recorded failure.
pub fn render_text(review: &Review, offset: usize, limit: usize) -> String {
    let mut out = String::new();
    for c in review.calibrations.iter().skip(offset).take(limit) {
        let named: Vec<String> = flags_of(c).into_iter().map(flag_name).collect();
        let grounded = c.grounding.map_or("names=?".to_string(), |g| {
            format!(
                "names={} section={} file={}",
                g.names, g.in_section, g.in_file
            )
        });
        out.push_str(&format!(
            "## {} {} {} [{}] {grounded}\n",
            c.timeline,
            c.subject,
            c.unit,
            named.join(",")
        ));
        for q in &c.questions {
            out.push_str(q.trim());
            out.push('\n');
        }
        out.push('\n');
    }
    if offset.saturating_add(limit) >= review.calibrations.len() {
        out.push_str("# failures\n");
        for f in &review.failures {
            out.push_str(&format!("{} {} tries={}\n", f.subject, f.unit, f.tries));
        }
    }
    out
}

/// The workspace path a unit key names: `v8:candle/a.rs@blob#1-40` is
/// `candle/a.rs`. The key's version prefix runs to its first `:`, its blob from
/// its last `@`.
pub fn subject_of_unit(unit: &str) -> &str {
    let keyed = unit.split_once(':').map_or(unit, |(_, rest)| rest);
    keyed.rsplit_once('@').map_or(keyed, |(path, _)| path)
}

/// A unit key's file path, blob and section lines: `v8:candle/a.rs@ff#1-40` is
/// `("candle/a.rs", "ff", 1, 40)`; `None` for a key not of that shape.
pub fn unit_parts(unit: &str) -> Option<(&str, &str, u32, u32)> {
    let (content_key, lines) = unit.rsplit_once('#')?;
    let (first, last) = lines.split_once('-')?;
    let keyed = content_key.split_once(':')?.1;
    let (path, blob) = keyed.rsplit_once('@')?;
    Some((path, blob, first.parse().ok()?, last.parse().ok()?))
}

/// A failure record's `"{marker} {n}"`, split; `None` for one that is not.
pub fn parse_failure(recorded: &str) -> Option<(&str, u32)> {
    let (marker, n) = recorded.rsplit_once(' ')?;
    Some((marker, n.parse().ok()?))
}

/// Every calibration in `engine`'s substrate, by subject then timeline, and
/// every unit's recorded failures, by unit.
pub fn review(engine: &ConversationEngine) -> Review {
    let conversation = engine.conversation();
    let tokenizer = engine.tokenizer();
    let decode = |tokens: &[u32]| tokenizer.decode(tokens, false).unwrap_or_default();
    // Each file's sealed sections, decoded once for all its units.
    let mut files: HashMap<(String, String), Option<Vec<SectionText>>> = HashMap::new();
    let mut calibrations: Vec<CalibrationView> = engine
        .conversations_with_metadata_key(MARKER_KEY)
        .into_iter()
        .map(|(timeline, marker)| {
            let unit = CalibrateSpec::unit_of(&marker)
                .unwrap_or(&marker)
                .to_string();
            let questions = conversation.read().calibration_questions(timeline);
            let grounding = unit_parts(&unit).and_then(|(path, blob, first, last)| {
                let held = files
                    .entry((path.to_string(), blob.to_string()))
                    .or_insert_with(|| unit_sections::sections(&conversation, path, blob, &decode))
                    .as_ref()?;
                let section = held.iter().find(|s| s.first == first && s.last == last)?;
                let file: String = held.iter().filter_map(|s| s.text.as_deref()).collect();
                Some(grounding(&questions, section.text.as_deref()?, &file))
            });
            CalibrationView {
                timeline: timeline.raw(),
                subject: engine
                    .conversation_metadata_value(timeline, SUBJECT_KEY)
                    .unwrap_or_default(),
                unit,
                archived: engine.is_conversation_archived(timeline),
                questions,
                grounding,
                marker,
            }
        })
        .collect();
    calibrations.sort_by(|a, b| (&a.subject, a.timeline).cmp(&(&b.subject, b.timeline)));
    let failures = failures::all(&engine.conversation())
        .into_iter()
        .filter_map(|r| {
            let (marker, tries) = parse_failure(&r.recorded)?;
            Some(FailureView {
                subject: subject_of_unit(&r.unit).to_string(),
                marker: marker.to_string(),
                tries,
                written_ms: r.written_ms,
                unit: r.unit,
            })
        })
        .collect();
    Review {
        calibrations,
        failures,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A unit key names its file**: the version before the first `:`, the
    /// blob and section after the last `@`.
    #[test]
    fn a_unit_key_names_its_file() {
        assert_eq!(
            subject_of_unit("v8:candle/zend-vfs/src/read/mod.rs@c85c7523#1-18"),
            "candle/zend-vfs/src/read/mod.rs"
        );
        assert_eq!(subject_of_unit("v8:r/a@b.rs@ff#1-2"), "r/a@b.rs");
        assert_eq!(subject_of_unit("plain"), "plain");
    }

    /// **A unit key splits into its file, blob and section lines**, and one of
    /// another shape into none.
    #[test]
    fn a_unit_key_splits_into_file_blob_and_lines() {
        assert_eq!(
            unit_parts("v8:candle/zend-vfs/src/read/mod.rs@c85c7523#1-18"),
            Some(("candle/zend-vfs/src/read/mod.rs", "c85c7523", 1, 18))
        );
        assert_eq!(
            unit_parts("v8:r/a@b.rs@ff#201-400"),
            Some(("r/a@b.rs", "ff", 201, 400))
        );
        assert_eq!(unit_parts("v8:r/a.rs@ff"), None);
        assert_eq!(unit_parts("r/a.rs@ff#1-2"), None);
        assert_eq!(unit_parts("v8:r/a.rs@ff#x-2"), None);
    }

    /// **A failure record splits into its marker and its count**, and one
    /// that is not reads as none.
    #[test]
    fn a_failure_record_splits_into_marker_and_count() {
        assert_eq!(
            parse_failure("code_reading|ab12|v8:a.rs@1#1-4 3"),
            Some(("code_reading|ab12|v8:a.rs@1#1-4", 3))
        );
        assert_eq!(parse_failure("garbled"), None);
        assert_eq!(parse_failure("m x"), None);
    }

    fn qs(lines: &[&str]) -> Vec<String> {
        lines.iter().map(|s| s.to_string()).collect()
    }

    /// **A set's flags are what it shows on its face**, in order; a sound,
    /// committed set shows none.
    #[test]
    fn a_sets_flags_are_what_it_shows_on_its_face() {
        assert!(flags(
            &qs(&["What is `a`?", "Where is `b` defined?", "What calls `c`?"]),
            true,
            None
        )
        .is_empty());
        assert_eq!(flags(&[], true, None), vec![Flag::Empty]);
        assert_eq!(
            flags(&qs(&["What is `a`?", " what is `A`? "]), false, None),
            vec![Flag::Few, Flag::Repeated, Flag::Unarchived]
        );
        assert_eq!(
            flags(
                &qs(&[
                    "I need to look at the file first.",
                    "What is `a`?",
                    "Does `x` exist?"
                ]),
                true,
                None
            ),
            vec![Flag::NotAQuestion, Flag::Refusal]
        );
        assert_eq!(
            flags(
                &qs(&["Since `a.rs` does not exist, what replaces it?", "b?", "c?"]),
                true,
                None
            ),
            vec![Flag::Refusal]
        );
        let three = qs(&["a?", "b?", "c?"]);
        let held = |in_section, in_file| {
            Some(Grounding {
                names: 4,
                in_section,
                in_file,
            })
        };
        assert_eq!(flags(&three, true, held(1, 1)), vec![Flag::Invented]);
        assert_eq!(flags(&three, true, held(1, 4)), vec![Flag::Elsewhere]);
        assert!(flags(&three, true, held(2, 4)).is_empty());
    }

    /// **A summary counts every set, question and flag**, and the units whose
    /// tries have run out.
    #[test]
    fn a_summary_counts_every_set_question_and_flag() {
        let set = |subject: &str, questions: &[&str]| CalibrationView {
            timeline: 1,
            subject: subject.into(),
            unit: String::new(),
            marker: String::new(),
            archived: true,
            questions: qs(questions),
            grounding: None,
        };
        let grounded = |unit: &str, in_file| CalibrationView {
            unit: unit.into(),
            grounding: Some(Grounding {
                names: 4,
                in_section: in_file,
                in_file,
            }),
            ..set("r/c.rs", &["a?", "b?", "c?"])
        };
        let failure = |tries| FailureView {
            unit: String::new(),
            subject: String::new(),
            marker: String::new(),
            tries,
            written_ms: 0,
        };
        let review = Review {
            calibrations: vec![
                set("r/a.rs", &["a?", "b?", "c?"]),
                set("r/a.rs", &[]),
                set("r/b.rs", &["a?", "a?"]),
                grounded("v8:r/c.rs@1#1-200", 4),
                grounded("v8:r/c.rs@1#201-400", 1),
                grounded("v8:r/c.rs@1#401-500", 1),
            ],
            failures: vec![failure(1), failure(3)],
        };
        assert_eq!(
            summary(&review, 3),
            Summary {
                calibrations: 6,
                subjects: 3,
                questions: 14,
                failed_units: 2,
                exhausted_units: 1,
                flagged: BTreeMap::from([
                    ("empty".to_string(), 1),
                    ("few".to_string(), 1),
                    ("invented".to_string(), 2),
                    ("repeated".to_string(), 1),
                ]),
                by_position: BTreeMap::from([
                    (
                        "first".to_string(),
                        PositionCounts {
                            checked: 1,
                            invented: 0,
                            elsewhere: 0
                        }
                    ),
                    (
                        "later".to_string(),
                        PositionCounts {
                            checked: 2,
                            invented: 2,
                            elsewhere: 0
                        }
                    ),
                ]),
            }
        );
    }

    /// **The text is a block per calibration, its flags on its heading**, and
    /// the failures follow on the page that reaches the end.
    #[test]
    fn the_text_is_a_block_per_calibration_then_the_failures() {
        let set = |timeline, subject: &str, questions: &[&str]| CalibrationView {
            timeline,
            subject: subject.into(),
            unit: format!("v8:{subject}@1#1-9"),
            marker: String::new(),
            archived: true,
            questions: qs(questions),
            grounding: (timeline == 7).then_some(Grounding {
                names: 3,
                in_section: 3,
                in_file: 3,
            }),
        };
        let review = Review {
            calibrations: vec![
                set(
                    7,
                    "r/a.rs",
                    &["What is `a`?", "Where is `b`?", "What calls `c`?"],
                ),
                set(9, "r/b.rs", &[]),
            ],
            failures: vec![FailureView {
                unit: "v8:r/c.rs@2#1-4".into(),
                subject: "r/c.rs".into(),
                marker: "m".into(),
                tries: 3,
                written_ms: 0,
            }],
        };
        assert_eq!(
            render_text(&review, 0, 1),
            "## 7 r/a.rs v8:r/a.rs@1#1-9 [] names=3 section=3 file=3\nWhat is `a`?\nWhere is \
             `b`?\nWhat calls `c`?\n\n"
        );
        assert!(render_text(&review, 0, usize::MAX).ends_with("tries=3\n"));
        assert_eq!(
            render_text(&review, 1, 5),
            "## 9 r/b.rs v8:r/b.rs@1#1-9 [empty] names=?\n\n# failures\nr/c.rs v8:r/c.rs@2#1-4 \
             tries=3\n"
        );
    }
}
