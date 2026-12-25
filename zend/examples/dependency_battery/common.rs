//! The questions an analysis is over: those every compared arm answered.
//!
//! A run stopped part-way, an arm asked to fewer runs, an answer refused or
//! failed on every try — any of these leaves one arm with fewer questions than
//! another. A mean over each arm's own questions then compares arms on
//! different questions, and a table's two rows are not two readings of one
//! battery. Every arm's mean and every paired difference is instead taken
//! over the one set of questions each arm in the answers answered at least
//! once ([`common`]), the analysis reads only those questions' lines
//! ([`over`]), and it states the count and what each arm answered.

use std::collections::{BTreeMap, BTreeSet};

use crate::arms::{Arm, ARMS, PROBES};
use crate::run::Line;

/// The questions every compared arm answered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Common {
    /// Their ids.
    pub ids: BTreeSet<String>,
    /// Each arm with an answer, in the paper's order, and the questions it
    /// answered.
    pub answered: Vec<(Arm, usize)>,
}

/// The questions each arm of `lines` answered at least once, and those all of
/// them did. A failed line answers nothing.
pub fn common(lines: &[Line]) -> Common {
    let mut by_arm: BTreeMap<Arm, BTreeSet<&str>> = BTreeMap::new();
    for l in lines.iter().filter(|l| l.error.is_none()) {
        if let Some(arm) = Arm::of(&l.arm) {
            by_arm.entry(arm).or_default().insert(l.id.as_str());
        }
    }
    let mut sets = by_arm.values();
    let ids = match sets.next() {
        Some(first) => sets.fold(first.clone(), |all, s| &all & s),
        None => BTreeSet::new(),
    };
    Common {
        ids: ids.into_iter().map(str::to_string).collect(),
        answered: ARMS
            .iter()
            .chain(PROBES.iter())
            .filter_map(|a| by_arm.get(a).map(|s| (*a, s.len())))
            .collect(),
    }
}

/// The lines of `lines` that are of the questions `ids`.
pub fn over(lines: &[Line], ids: &BTreeSet<String>) -> Vec<Line> {
    lines
        .iter()
        .filter(|l| ids.contains(&l.id))
        .cloned()
        .collect()
}

/// The sentence an analysis states its questions with.
pub fn stated(c: &Common, answered_lines: usize, kept_lines: usize) -> String {
    let arms: Vec<String> = c
        .answered
        .iter()
        .map(|(a, n)| format!("{a:?} {n}"))
        .collect();
    format!(
        "Every arm's mean and every paired difference is over the {} questions every arm \
         answered (questions answered, by arm: {}); {} answers of other questions are left out.",
        c.ids.len(),
        arms.join(", "),
        answered_lines - kept_lines
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::battery::Question;
    use crate::placement::Placement;
    use crate::run::scored;

    fn line(arm: Arm, run: u32, id: &str) -> Line {
        let q = Question {
            id: id.into(),
            category: "direct".into(),
            question: "Where?".into(),
            expect: vec!["a".into()],
            files: vec!["x.rs".into()],
            names_file: false,
            retired: None,
        };
        scored(
            &q,
            arm,
            run,
            "a",
            &HashSet::new(),
            1,
            None,
            Placement::default(),
            1.0,
        )
    }

    /// **The analysis is over the questions every arm answered.** C1 answers
    /// q1, q2 and q3, R1 q1 and q2, and B1 q2, q3 and — failed — q1: only q2
    /// is every arm's, and the four answers of q1 and q3 are left out. An arm in
    /// no line is not compared, so it removes nothing.
    #[test]
    fn the_common_questions_are_those_every_arm_answered() {
        let mut failed = line(Arm::B1, 1, "q1");
        failed.error = Some("boom".into());
        let lines = vec![
            line(Arm::C1, 1, "q1"),
            line(Arm::C1, 1, "q2"),
            line(Arm::C1, 2, "q2"),
            line(Arm::C1, 1, "q3"),
            line(Arm::R1, 1, "q1"),
            line(Arm::R1, 1, "q2"),
            failed,
            line(Arm::B1, 1, "q2"),
            line(Arm::B1, 1, "q3"),
        ];
        let c = common(&lines);
        assert_eq!(c.ids, BTreeSet::from(["q2".to_string()]));
        assert_eq!(c.answered, vec![(Arm::B1, 2), (Arm::C1, 3), (Arm::R1, 2)]);
        let kept = over(&lines, &c.ids);
        assert_eq!(
            kept.iter()
                .map(|l| (l.arm.as_str(), l.run))
                .collect::<Vec<_>>(),
            vec![("c1", 1), ("c1", 2), ("r1", 1), ("b1", 1)]
        );
        assert_eq!(
            stated(&c, 8, kept.len()),
            "Every arm's mean and every paired difference is over the 1 questions every arm \
             answered (questions answered, by arm: B1 2, C1 3, R1 2); 4 answers of other \
             questions are left out."
        );
        assert_eq!(common(&[]), Common::default());
        // One arm alone is over all it answered.
        assert_eq!(common(&lines[..4]).ids.len(), 3);
    }
}
