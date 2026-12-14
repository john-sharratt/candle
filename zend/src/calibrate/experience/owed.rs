//! Which calibration runs are owed (`docs/calibration_experience.md` §2): each
//! ranked section's best questions — by the ranking's forced order — of a set
//! that is not invented, each run once under its run marker. The marker names
//! the scheme, the run's round cap, the question and the calibration it was
//! drafted in, so a recalibration or a changed cap owes the run again and
//! nothing else does.
//!
//! The memory's journals are left out: a run reads as nobody, and nobody reads
//! the journals (`retrieval_scope::reader`).

use std::collections::{HashMap, HashSet};

use candle_conversation::files::{Lead, SectionKey};
use candle_conversation::persistence::content_hash::turn_stream_id;
use candle_conversation::projection::question_order::{question_order, QuestionOrder};
use candle_conversation::projection::TimelineId;
use candle_conversation::provenance::three_phase::chosen::ChosenSection;
use candle_conversation::ConversationEngine;

use super::super::grounding::{Grounding, GROUNDING_KEY};
use super::super::review::unit_parts;
use super::super::run::MARKER_KEY;
use super::super::spec::CalibrateSpec;
use crate::layers::keys::SUBJECT_KEY;

/// Metadata key a run's conversation carries: its run marker
/// ([`run_marker`]).
pub const RUN_KEY: &str = "experience_run";

/// The scheme a run marker names: changed when what a run records changes.
pub const SCHEME: u32 = 1;

/// The questions of each section that run: its best two by the ranking
/// (`docs/calibration_experience.md` §2.1 sizes the records by two).
pub const QUESTIONS_PER_SECTION: usize = 2;

/// A run's marker: the scheme, its round cap, the question's turn and the
/// calibration's own marker.
pub fn run_marker(rounds: usize, turn: u32, calibration_marker: &str) -> String {
    format!("experience|{SCHEME}|{rounds}|{turn}|{calibration_marker}")
}

/// One run owed.
#[derive(Debug, Clone, PartialEq)]
pub struct OwedRun {
    /// The calibration the question was drafted in, and its turn there.
    pub calibration: TimelineId,
    pub turn: u32,
    pub question: String,
    /// The section the question was drafted from: its key, its file's
    /// content key and the lines it holds.
    pub section: SectionKey,
    pub content_key: String,
    pub lines: (u32, u32),
    /// The rounds it is given.
    pub rounds: usize,
    pub marker: String,
}

/// The `k` best of a calibration's `n` questions, as turns, by `order` — the
/// ranking's forced order, which names each question by its turn's stream.
/// None before the section is ranked: its runs wait for its rank.
pub fn best_turns(
    order: Option<&QuestionOrder>,
    calibration: TimelineId,
    n: u32,
    k: usize,
) -> Vec<u32> {
    let Some(order) = order else {
        return Vec::new();
    };
    let turn_of: HashMap<u64, u32> = (0..n)
        .map(|t| (turn_stream_id(calibration.raw(), t).0, t))
        .collect();
    order
        .questions
        .iter()
        .filter_map(|q| turn_of.get(&q.sid).copied())
        .take(k)
        .collect()
}

/// A run's lead, from the sections a read of its section's lines places:
/// the section itself, as the knowledge base holds it. `None` when the
/// knowledge base no longer holds it.
pub fn lead_from(placed: &[ChosenSection], section: SectionKey) -> Option<Lead> {
    placed
        .iter()
        .find(|&&(s, _, _)| s == section)
        .map(|&(section, file, kind)| Lead {
            section,
            file,
            kind,
        })
}

/// Whether a calibration of `subject` may run: not a journal, which a run
/// cannot read, and grounded, not invented.
fn runs(subject: &str, grounding: Option<Grounding>) -> bool {
    !subject.starts_with("journals/") && grounding.is_some_and(|g| !g.invented())
}

/// Up to `limit` runs `spec`'s calibrations owe, calibration by calibration.
pub fn owed_runs(engine: &ConversationEngine, spec: &CalibrateSpec, limit: usize) -> Vec<OwedRun> {
    let done: HashSet<String> = engine.conversation_metadata_values(RUN_KEY);
    let conversation = engine.conversation();
    let mut out = Vec::new();
    for (calibration, marker) in engine.conversations_with_metadata_key(MARKER_KEY) {
        if out.len() >= limit {
            break;
        }
        if !spec.owns(&marker) {
            continue;
        }
        let Some(unit) = CalibrateSpec::unit_of(&marker) else {
            continue;
        };
        let Some((_, _, first, last)) = unit_parts(unit) else {
            continue;
        };
        let content_key = unit.rsplit_once('#').map_or(unit, |(k, _)| k).to_string();
        let subject = engine
            .conversation_metadata_value(calibration, SUBJECT_KEY)
            .unwrap_or_default();
        let grounding = engine
            .conversation_metadata_value(calibration, GROUNDING_KEY)
            .and_then(|v| Grounding::of_value(&v));
        if !runs(&subject, grounding) {
            continue;
        }
        let read = conversation.read();
        let Some(section) = read.calibrates(calibration).map(SectionKey::of_scan_id) else {
            continue;
        };
        let questions = read.calibration_questions(calibration);
        let prompts = read.calibration_prompts(calibration);
        let order = question_order(&read, section.scan_id());
        for turn in best_turns(
            order.as_deref(),
            calibration,
            questions.len() as u32,
            QUESTIONS_PER_SECTION,
        ) {
            let prompt = prompts.get(turn as usize).map_or("", String::as_str);
            let rounds = spec.rounds_for(&subject, prompt);
            let run = run_marker(rounds, turn, &marker);
            if done.contains(&run) {
                continue;
            }
            out.push(OwedRun {
                calibration,
                turn,
                question: questions[turn as usize].clone(),
                section,
                content_key: content_key.clone(),
                lines: (first, last),
                rounds,
                marker: run,
            });
        }
    }
    out.truncate(limit);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::files::FileKey;
    use candle_conversation::projection::question_order::RankedQuestion;
    use candle_conversation::projection::GroupId;

    fn ranked(sid: u64) -> RankedQuestion {
        RankedQuestion {
            sid,
            own_rank: 1,
            margin: 0.0,
            best_other: None,
        }
    }

    /// **A section's best questions are the ranking's**, turns its order does
    /// not name skipped; an unranked section runs none until it is ranked.
    #[test]
    fn the_best_questions_are_the_rankings() {
        let cal = TimelineId::from_raw(77).unwrap();
        let sid = |t: u32| turn_stream_id(cal.raw(), t).0;
        let order = QuestionOrder {
            questions: vec![ranked(sid(3)), ranked(999), ranked(sid(0)), ranked(sid(2))],
        };
        assert_eq!(best_turns(Some(&order), cal, 4, 2), vec![3, 0]);
        assert_eq!(best_turns(Some(&order), cal, 4, 1), vec![3]);
        assert!(best_turns(None, cal, 4, 2).is_empty());
        assert!(best_turns(Some(&QuestionOrder { questions: vec![] }), cal, 4, 2).is_empty());
    }

    /// **The lead is the section as the knowledge base holds it**, with its
    /// file and kind; a section no longer held leads nothing.
    #[test]
    fn the_lead_is_the_section_as_held() {
        let kind = GroupId::from_raw(3).unwrap();
        let placed = vec![
            (SectionKey(10), FileKey(1), kind),
            (SectionKey(11), FileKey(1), kind),
        ];
        assert_eq!(
            lead_from(&placed, SectionKey(11)),
            Some(Lead {
                section: SectionKey(11),
                file: FileKey(1),
                kind,
            })
        );
        assert_eq!(lead_from(&placed, SectionKey(12)), None);
        assert_eq!(lead_from(&[], SectionKey(10)), None);
    }

    /// **A run's marker names its scheme, cap, question and calibration.**
    #[test]
    fn a_runs_marker_names_what_owes_it_again() {
        assert_eq!(
            run_marker(10, 2, "code_reading|ab12|v8:candle/a.rs@01#1-40"),
            "experience|1|10|2|code_reading|ab12|v8:candle/a.rs@01#1-40"
        );
    }

    /// **Only a grounded set of a file a run can read is run.**
    #[test]
    fn only_a_grounded_readable_set_runs() {
        let sound = Grounding {
            names: 4,
            in_section: 4,
            in_file: 4,
        };
        let guessed = Grounding {
            names: 4,
            in_section: 0,
            in_file: 1,
        };
        assert!(runs("candle/a.rs", Some(sound)));
        assert!(!runs("candle/a.rs", Some(guessed)));
        assert!(!runs("candle/a.rs", None));
        assert!(!runs("journals/groups/zen/a.yaml", Some(sound)));
    }
}
