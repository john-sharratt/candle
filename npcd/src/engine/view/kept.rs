//! What the world last put before one character, slot by slot.
//!
//! The world sends the text of what npcd does not have and the hash alone of what it
//! has, so what it sent is kept here until it says otherwise. Its hash says only
//! whether the text must be sent: a spot is sealed and shared by its own tokens
//! (`docs/perception_view.md` §7).

use std::collections::HashMap;
use std::time::Instant;

use super::attached::{Answer, Answered};
use super::Slot;

/// What one spot holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spot {
    /// The world's own, sent back to it.
    pub hash: String,
    pub knot: Option<String>,
    pub text: String,
    /// Who is in it, by name.
    pub names: Vec<String>,
}

/// One slot, as the world last answered it.
#[derive(Clone, Debug)]
struct KeptSlot {
    spots: Vec<Option<Spot>>,
    at: Instant,
}

/// What one character was last shown.
#[derive(Clone, Debug, Default)]
pub struct Kept {
    slots: HashMap<String, KeptSlot>,
    /// How often running the world has not answered for it, and why it did not last.
    pub unanswered: Option<(u32, String)>,
}

impl Kept {
    /// Take that the world did not answer, which `why` says.
    pub fn not_answered(&mut self, why: String) {
        let times = self.unanswered.take().map_or(0, |(times, _)| times);
        self.unanswered = Some((times.saturating_add(1), why));
    }

    /// The world's hash of what each spot of `slot` holds.
    pub fn have(&self, slot: &Slot) -> Vec<Option<&str>> {
        let spots = self.spots(slot);
        (0..slot.spots)
            .map(|i| spots.get(i)?.as_ref().map(|s| s.hash.as_str()))
            .collect()
    }

    /// What the spots of `slot` hold.
    pub fn spots(&self, slot: &Slot) -> &[Option<Spot>] {
        self.slots
            .get(&slot.name)
            .map(|k| k.spots.as_slice())
            .unwrap_or_default()
    }

    /// When the world last answered for `slot`.
    pub fn answered_at(&self, slot: &Slot) -> Option<Instant> {
        self.slots.get(&slot.name).map(|k| k.at)
    }

    /// Take what the world answered for `slots` at `now`, in place of what they held.
    /// A slot it left out has nothing in it.
    pub fn take(&mut self, slots: &[&Slot], mut answer: Answer, now: Instant) {
        for slot in slots {
            let answered = answer.remove(&slot.name).unwrap_or_default();
            if answered.len() > slot.spots {
                tracing::warn!(
                    slot = %slot.name,
                    "the world fills {} spots of {}: the rest are left out",
                    answered.len(),
                    slot.spots
                );
            }
            let had = self.spots(slot);
            let spots = answered
                .into_iter()
                .take(slot.spots)
                .map(|a| a.and_then(|a| resolved(slot, had, a)))
                .collect();
            self.slots
                .insert(slot.name.clone(), KeptSlot { spots, at: now });
        }
    }
}

/// What the world answered for one spot of `slot`, which `had` these: new text, or the
/// one it names by its hash, in whichever spot of the slot that was, under the knot and
/// with the names it sends beside the hash, or under those it had.
fn resolved(slot: &Slot, had: &[Option<Spot>], answered: Answered) -> Option<Spot> {
    let Answered {
        hash,
        knot,
        text,
        names,
    } = answered;
    // One line, whatever it was sent as.
    let knot = knot
        .map(|k| k.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|k| !k.is_empty());
    if let Some(text) = text {
        return Some(Spot {
            hash,
            knot,
            text,
            names,
        });
    }
    let same = had.iter().flatten().find(|s| s.hash == hash).cloned();
    if same.is_none() {
        // Asked again without that hash, it sends the text.
        tracing::warn!(slot = %slot.name, hash, "the world names a spot npcd does not have");
    }
    same.map(|same| Spot {
        knot: knot.or(same.knot),
        names: if names.is_empty() { same.names } else { names },
        ..same
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{from_value, json, Value};

    use super::*;

    fn slot(name: &str, spots: usize) -> Slot {
        Slot {
            name: name.into(),
            from: "http://local/perceive".into(),
            spots,
        }
    }

    fn take(kept: &mut Kept, slots: &[&Slot], answer: Value) {
        kept.take(slots, from_value(answer).unwrap(), Instant::now());
    }

    fn texts<'a>(kept: &'a Kept, slot: &Slot) -> Vec<Option<&'a str>> {
        let spots = kept.spots(slot).iter();
        spots.map(|s| s.as_ref().map(|s| s.text.as_str())).collect()
    }

    /// **What is new is taken, what is the same stays, and `null` empties a spot.**
    #[test]
    fn an_answer_changes_what_it_says_has_changed() {
        let ground = slot("ground", 4);
        let mut kept = Kept::default();
        assert_eq!(kept.have(&ground), [None; 4]);
        take(
            &mut kept,
            &[&ground],
            json!({"ground": [
                {"hash": "a", "knot": "the\n north", "text": "A"},
                {"hash": "b", "text": "B", "names": ["Ann"]},
                null, null
            ]}),
        );
        assert_eq!(kept.have(&ground), [Some("a"), Some("b"), None, None]);
        let knot = kept.spots(&ground)[0].as_ref().unwrap().knot.as_deref();
        assert_eq!(knot, Some("the north"), "a knot is one line");
        take(
            &mut kept,
            &[&ground],
            json!({"ground": [null, {"hash": "b"}, {"hash": "a"}, {"hash": "c", "text": "C"}]}),
        );
        assert_eq!(
            texts(&kept, &ground),
            [None, Some("B"), Some("A"), Some("C")],
            "one that moved is known by its hash"
        );
        let b = kept.spots(&ground)[1].as_ref().unwrap();
        assert_eq!(b.names, ["Ann"]);
    }

    /// **A knot may change while the text stays**, which is then not sent.
    #[test]
    fn a_known_text_takes_a_new_knot() {
        let programs = slot("programs", 1);
        let mut kept = Kept::default();
        let mut knots = Vec::new();
        for answer in [
            json!({"hash": "a", "knot": "hunt, runs", "text": "A"}),
            json!({"hash": "a", "knot": "hunt, ended"}),
            json!({"hash": "a"}),
        ] {
            take(&mut kept, &[&programs], json!({"programs": [answer]}));
            let spot = kept.spots(&programs)[0].clone().unwrap();
            assert_eq!(spot.text, "A");
            knots.push(spot.knot.unwrap());
        }
        assert_eq!(knots, ["hunt, runs", "hunt, ended", "hunt, ended"]);
    }

    /// **A hash npcd does not have is no spot**, so the next question leaves it out and
    /// the world sends the text.
    #[test]
    fn an_unknown_hash_is_asked_for_again() {
        let now = slot("now", 1);
        let mut kept = Kept::default();
        take(&mut kept, &[&now], json!({"now": [{"hash": "x"}]}));
        assert_eq!(kept.have(&now), [None]);
    }

    /// A slot the world leaves out is empty, and a spot past the slot's is left out.
    #[test]
    fn a_slot_holds_its_own_spots() {
        let (now, tower) = (slot("now", 1), slot("tower", 1));
        let mut kept = Kept::default();
        take(
            &mut kept,
            &[&now, &tower],
            json!({"now": [{"hash": "a", "text": "A"}, {"hash": "b", "text": "B"}]}),
        );
        assert_eq!(texts(&kept, &now), [Some("A")]);
        assert!(texts(&kept, &tower).is_empty());
        assert!(kept.answered_at(&tower).is_some(), "it was answered: empty");
    }
}
