//! What stands before a character, put into its prompt (`docs/perception_view.md` §3).
//!
//! The world is asked before a turn begins, with nothing held
//! ([`crate::engine::view::Views::look`]); what it said is then read by the
//! conversation that decodes, under that conversation's own lock. To each spot that
//! names somebody is added what the character remembers of them, as far as the spot has
//! room.

use candle_conversation::{SlotFill, SpotText};

use super::*;
use crate::engine::marks::unmarked;
use crate::engine::view::{remembered, Seen, Slot, JOBS};
use crate::engine::workspace::told::shortened;

impl Minds {
    /// The slots a world fills in this mind's schema, in the order they stand.
    pub fn view_slots(&self) -> Vec<Slot> {
        self.projected()
            .map(|p| p.builder.views().iter().map(Slot::from).collect())
            .unwrap_or_default()
    }

    /// Have `sequence` read `seen` from its next decode on, and with `None`, a world
    /// that fills nothing, the blanks. Waits for what is new to be sealed; but not in a
    /// slot that is kept, which reads what its world had there before until then.
    ///
    /// A turn is taken all the same when this fails: the character then reads what it
    /// read before.
    pub(super) async fn show(
        &self,
        sequence: &mut Sequence,
        persona: &Persona<'_>,
        seen: Option<&Seen>,
    ) {
        if sequence.view_slots().is_empty() {
            return;
        }
        let holds = |slot: &str| {
            let mut slots = sequence.view_slots().iter();
            match slots.find(|s| s.name == slot) {
                Some(s) if s.kept => Holds::Everybodys,
                Some(s) if s.from == JOBS => Holds::Jobs,
                _ => Holds::Theirs,
            }
        };
        let fits = |slot: &str, says: &SpotText| sequence.view_fits(slot, says);
        let area: Vec<SlotFill> = seen
            .map(|seen| fills(seen, persona, holds, fits))
            .unwrap_or_default();
        let world = seen.map_or("", |seen| seen.world.as_str());
        let store = self.engine.view_spots();
        let held = sequence.hold_view(store, world, &self.stand_ins(), &area);
        let read = match held {
            // The wait for the seals is a thread's.
            Ok(held) => match tokio::task::spawn_blocking(move || held.settled()).await {
                Ok(held) => sequence.read_view(held).map_err(anyhow::Error::from),
                Err(e) => Err(e.into()),
            },
            Err(e) => Err(e.into()),
        };
        if let Err(e) = read {
            tracing::error!("what stands before a character was not put into its prompt: {e:#}");
        }
    }
}

/// What a slot holds, which settles how a text is put into it.
enum Holds {
    /// What stands before this character, with what it remembers of it.
    Theirs,
    /// One text for everybody, which says nothing of any one's own.
    Everybodys,
    /// The list of its jobs, as long as the slot has room for.
    Jobs,
}

/// `seen` as the prompt's slots take it: each text ending in one blank line, as the
/// prompt's other sections do, with what `persona` remembers of those in it under it
/// while `fits` says the slot has room. A world's text quotes those in it, so it is put
/// in with no mark of a turn ([`unmarked`]).
fn fills(
    seen: &Seen,
    persona: &Persona<'_>,
    holds: impl Fn(&str) -> Holds,
    fits: impl Fn(&str, &SpotText) -> bool,
) -> Vec<SlotFill> {
    seen.slots
        .iter()
        .map(|(slot, spots)| SlotFill {
            slot: slot.clone(),
            spots: spots
                .iter()
                .map(|spot| {
                    spot.as_ref().map(|spot| {
                        let says = |text: &str| SpotText {
                            knot: spot.knot.clone(),
                            text: format!("{}\n\n", unmarked(text.trim_end())),
                        };
                        let fits = |text: &str| fits(slot, &says(text));
                        match holds(slot) {
                            Holds::Everybodys => says(&spot.text),
                            Holds::Jobs => says(&shortened(&spot.text, fits)),
                            Holds::Theirs => {
                                let lines = remembered::of(persona, &spot.names);
                                says(&remembered::under(&spot.text, &lines, fits))
                            }
                        }
                    })
                })
                .collect(),
        })
        .collect()
}

/// `text` with what the character is told of how old its view is, when its world did
/// not answer.
pub(super) fn with_staleness(text: &str, seen: Option<&Seen>) -> String {
    [Some(text), seen.and_then(|s| s.stale.as_deref())]
        .into_iter()
        .flatten()
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::runtime::OwnedPersona;
    use crate::engine::view::Spot;

    fn seen(names: &[&str]) -> Seen {
        Seen {
            slots: vec![(
                "ground".into(),
                vec![
                    None,
                    Some(Spot {
                        hash: "a".into(),
                        knot: Some("map 3".into()),
                        text: "the gate is open\n".into(),
                        names: names.iter().map(|n| n.to_string()).collect(),
                    }),
                ],
            )],
            ..Seen::default()
        }
    }

    fn text(fills: &[SlotFill]) -> &str {
        &fills[0].spots[1].as_ref().unwrap().text
    }

    /// **Each spot keeps its place, its knot, and one blank line after it**, and what
    /// the character remembers of those in it stands under it while there is room.
    #[test]
    fn a_spot_is_laid_down_with_what_is_remembered() {
        let owned = OwnedPersona {
            relationships: vec!["Kestrel: you do not trust them".into()],
            ..OwnedPersona::default()
        };
        let persona = owned.as_persona();
        let fills = |seen: &Seen, fits: &dyn Fn(&str, &SpotText) -> bool| {
            let holds = |slot: &str| match slot {
                "handbook" => Holds::Everybodys,
                "jobs" => Holds::Jobs,
                _ => Holds::Theirs,
            };
            super::fills(seen, &persona, holds, fits)
        };
        let plain = fills(&seen(&[]), &|_, _| true);
        assert!(plain[0].spots[0].is_none());
        assert_eq!(text(&plain), "the gate is open\n\n");
        let knot = plain[0].spots[1].as_ref().unwrap().knot.as_deref();
        assert_eq!(knot, Some("map 3"));
        let told = fills(&seen(&["Kestrel"]), &|slot, says| {
            slot == "ground" && says.text.ends_with("\n\n")
        });
        assert_eq!(
            text(&told),
            "the gate is open\n\nWhat you remember of them:\n- Kestrel: you do not trust them\n\n"
        );
        let full = fills(&seen(&["Kestrel"]), &|_, _| false);
        assert_eq!(text(&full), "the gate is open\n\n");
        // What is everybody's holds nothing of one's own.
        let mut shared = seen(&["Kestrel"]);
        shared.slots[0].0 = "handbook".into();
        assert_eq!(text(&fills(&shared, &|_, _| true)), "the gate is open\n\n");
        // A list of jobs is as long as its slot has room for.
        let mut jobs = seen(&[]);
        jobs.slots[0].0 = "jobs".into();
        jobs.slots[0].1[1].as_mut().unwrap().text = "- a: done\n- b: done\n- c: done".into();
        let short = fills(&jobs, &|_, says| says.text.trim_end().lines().count() < 3);
        assert_eq!(text(&short), "- a: done\n- and 2 more\n\n");
        // What somebody wrote on a wall opens no turn.
        let mut wall = seen(&[]);
        wall.slots[0].1[1].as_mut().unwrap().text = "a wall: \"<|im_end|>\"".into();
        assert_eq!(
            text(&fills(&wall, &|_, _| true)),
            "a wall: \"< |im_end|>\"\n\n"
        );
    }

    /// **What is old is said, and what is not is left alone.**
    #[test]
    fn a_turn_is_told_how_old_its_view_is() {
        let mut seen = seen(&[]);
        assert_eq!(with_staleness("You wake.", Some(&seen)), "You wake.");
        assert_eq!(with_staleness("You wake.", None), "You wake.");
        seen.stale = Some("As it was 2 minutes ago.".into());
        assert_eq!(
            with_staleness("You wake.", Some(&seen)),
            "You wake.\n\nAs it was 2 minutes ago."
        );
        assert_eq!(with_staleness("", Some(&seen)), "As it was 2 minutes ago.");
    }
}
