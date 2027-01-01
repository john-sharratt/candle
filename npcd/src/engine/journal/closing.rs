//! The entry a character's journal gains when it hands a mission in — written
//! by the engine from the mission's own record, not asked of the character.
//!
//! **Each mission is a chapter**, and a character starts a new conversation with
//! each (`Minds::think`). The journal is what carries the work across, so the
//! close of a chapter is not left to whether the character thinks it worth an
//! entry, nor to how it feels about it: what it was asked, which document, how it
//! was reported and in what year it was worked are facts the mission holds, and
//! they are written as the character's own `Did:` lines. A stretch that went
//! badly — Makers once told each other for hours that there was nothing left to
//! report — is not what the next chapter opens on; the work is.

use journal_core::entry::{Claim, Entry, Kind};
use journal_core::period::Period;
use journal_core::transcript::{Filed, Part};

use crate::engine::mission::{Mission, Outcome};

/// The longest a line of the closing entry runs, in characters.
const LINE: usize = 220;

/// What the entry's summary, the one line the prompt has of it, says of the
/// mission's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Headline {
    /// That it was reported done, or not done.
    Outcome,
    /// What the character said of it too.
    Finding,
}

/// The entry closing `mission`, at world time `at_ms`, covering nothing of the
/// window past `covered_to` — the turns are the character's own entries' to
/// cover.
pub fn closing_entry(mission: &Mission, at_ms: u64, covered_to: u64, headline: Headline) -> Entry {
    let did = |text: String| Claim {
        text,
        cite: Vec::new(),
        kind: Kind::Did,
        perishable: false,
        typed: None,
        corrected: false,
        per: None,
    };
    let ask = mission
        .mission_text()
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or_default()
        .trim()
        .to_string();
    let claims = lines(mission, &ask, clip).into_iter().map(did).collect();
    let ended = match &mission.report {
        Some(r) if r.outcome == Outcome::Pass => "reported done",
        Some(_) => "reported not done",
        None => "called off",
    };
    let found = match (headline, &mission.report) {
        (Headline::Finding, Some(r)) => clip(&r.notes),
        _ => String::new(),
    };
    let of = clip(&ask);
    let of = of.trim_end_matches('.');
    let summary = match found.is_empty() {
        true => format!("Handed in {of} — {ended}."),
        false => format!("Handed in {of} — {ended}: {found}"),
    };
    Entry {
        id: 0,
        from_turn: covered_to,
        to_turn: covered_to,
        from_ms: at_ms,
        to_ms: at_ms,
        summary,
        claims,
        intend: Vec::new(),
        opened: Vec::new(),
        resolved: Vec::new(),
        period: Period::Step,
        digest: String::new(),
    }
}

/// What is kept behind `entry`, which closed `mission`, for the character's
/// `journal_read` and `journal_grep`: the entry's lines with nothing cut. It
/// covers no turns, so this is all there is to read of it.
pub fn closing_text(mission: &Mission, entry: &Entry) -> Filed {
    let whole = |s: &str| s.trim().to_string();
    Filed {
        entry: entry.id,
        parts: vec![Part {
            id: entry.to_turn,
            at_ms: entry.to_ms,
            text: lines(mission, &mission.mission_text(), whole).join("\n"),
        }],
    }
}

/// The mission's record as the character's own acts, a line each: what it was
/// asked, `ask`, the document, how it was reported, and the year it was worked
/// in. What was asked and said is put down as `say` has it.
fn lines(mission: &Mission, ask: &str, say: impl Fn(&str) -> String) -> Vec<String> {
    let mut lines = vec![format!("Handed in: {}", say(ask))];
    if let Some(work) = &mission.work {
        lines.push(format!("The document was {}.", work.writes));
    }
    lines.push(match &mission.report {
        Some(r) if r.outcome == Outcome::Pass => format!("Reported it done: {}", say(&r.notes)),
        Some(r) => format!("Reported it not done: {}", say(&r.notes)),
        None => "It was called off before it was reported.".to_string(),
    });
    if let Some(year) = mission.year {
        lines.push(format!(
            "Worked in {year}, at a time machine; back in the present since."
        ));
    }
    lines
}

/// `s` on one line, at most [`LINE`] characters, cut at a word.
fn clip(s: &str) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= LINE {
        return flat;
    }
    let cut: String = flat.chars().take(LINE).collect();
    match cut.rsplit_once(' ') {
        Some((head, _)) => format!("{head}…"),
        None => format!("{cut}…"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mission::{Origin, Todo, Work};

    fn drafted() -> Mission {
        Mission::new(
            "Write Shooter's life: 3082-06-15, \"The Last Calibration\".\n\nWho Shooter is…",
            vec![Todo::new("the one step")],
            Origin::Generated {
                generator: "life-event".into(),
                target: "life:zenling-shooter".into(),
                operation: 3,
                step: "write".into(),
            },
        )
        .with_work(Work {
            writes: "layers/life/zenling-shooter/3082-06-15 The Last Calibration.md".into(),
            reads: Vec::new(),
            min_words: 250,
            edit_optional: false,
            anew: false,
            checks: Vec::new(),
            tools: Vec::new(),
        })
    }

    /// **The close of a chapter is the mission's record, told as the
    /// character's own acts** — what it was asked, the document, how it was
    /// reported, and the year it was worked in.
    #[test]
    fn a_handed_in_mission_closes_its_chapter_in_the_journal() {
        let mut m = drafted();
        m.travelled(3082);
        m.complete(
            Outcome::Pass,
            "Wrote the calibration, in Shooter's third person.",
            None,
        );
        let e = closing_entry(&m, 5_000, 41, Headline::Outcome);
        let lines: Vec<&str> = e.claims.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            lines,
            [
                "Handed in: Write Shooter's life: 3082-06-15, \"The Last Calibration\".",
                "The document was layers/life/zenling-shooter/3082-06-15 The Last Calibration.md.",
                "Reported it done: Wrote the calibration, in Shooter's third person.",
                "Worked in 3082, at a time machine; back in the present since.",
            ]
        );
        assert!(e
            .claims
            .iter()
            .all(|c| c.kind == Kind::Did && !c.perishable));
        assert_eq!((e.from_turn, e.to_turn), (41, 41), "it covers no turns");
        assert_eq!(
            e.summary,
            "Handed in Write Shooter's life: 3082-06-15, \"The Last Calibration\" — reported done."
        );
    }

    #[test]
    fn a_mission_called_off_says_so() {
        for headline in [Headline::Outcome, Headline::Finding] {
            let e = closing_entry(&drafted(), 0, 0, headline);
            assert_eq!(
                e.claims.last().map(|c| c.text.as_str()),
                Some("It was called off before it was reported.")
            );
            assert!(e.summary.ends_with("— called off."), "{}", e.summary);
        }
    }

    /// **The line of an ended mission carries what was found**, cut at a word when it is
    /// long, **and behind it stands the whole**, with the whole of what was asked.
    #[test]
    fn a_finding_stands_in_the_line_and_whole_behind_it() {
        let close = |found: &str| {
            let mut m = drafted();
            m.complete(Outcome::Pass, found, None);
            let e = closing_entry(&m, 5_000, 41, Headline::Finding);
            (closing_text(&m, &e), e)
        };
        let (_, short) = close("The shelf holds 31.");
        assert!(
            short
                .summary
                .ends_with("— reported done: The shelf holds 31."),
            "{}",
            short.summary
        );

        let found = format!("{}\nThe ninth holds 31.", "counted ".repeat(40).trim());
        let (behind, long) = close(&found);
        let (_, said) = long.summary.split_once("— reported done: ").unwrap();
        assert!(said.ends_with("counted…"), "{said}");
        assert!(said.chars().count() <= LINE + 1);
        let [part] = behind.parts.as_slice() else {
            panic!("{behind:?}");
        };
        assert_eq!((behind.entry, part.id, part.at_ms), (long.id, 41, 5_000));
        assert!(part
            .text
            .starts_with("Handed in: Write Shooter's life: 3082-06-15"));
        assert!(part.text.contains("Who Shooter is…"), "{}", part.text);
        assert!(part.text.ends_with(&format!("Reported it done: {found}")));
    }

    #[test]
    fn a_long_line_is_cut_at_a_word() {
        let long = "word ".repeat(100);
        let c = clip(&long);
        assert!(c.ends_with("word…"), "{c}");
        assert!(c.chars().count() <= LINE + 1);
    }
}
