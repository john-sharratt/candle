//! The mixer as it stands (§6.6, `docs/house_lights.md` §6.6): every knob and
//! fader where a hand or ZenJ last left it, and the buttons held down now — a
//! hand's read from the controller's own messages, observed beside rekordbox,
//! ZenJ's as the conductor sends them — and from them how much of each deck the
//! room hears.
//!
//! The FLX4 says where a control is only when it moves, so a control nobody
//! has touched since ZenJ started is not known; a fader not known is taken to
//! be up, as one left alone in a set is.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::control::{Button, Control, Knob};
use crate::midi::{Reading, Touch};

/// The mixer as the hands and ZenJ have set it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Mixer {
    /// Each knob's last position, `0..=1`.
    pub knobs: BTreeMap<Knob, f32>,
    /// The buttons held down now.
    pub held: BTreeSet<Button>,
    /// How many controls the FLX4 has reported: none while it is not heard.
    pub touches: u64,
}

impl Mixer {
    /// Take in one touch.
    pub fn touch(&mut self, t: &Touch) {
        self.touches += 1;
        match (t.control, t.reading) {
            (Control::Knob(k), Reading::At(v)) => {
                self.knobs.insert(k, v.clamp(0.0, 1.0));
            }
            (Control::Button(b), Reading::Pressed) => {
                self.held.insert(b);
            }
            (Control::Button(b), Reading::Released) => {
                self.held.remove(&b);
            }
            _ => {}
        }
    }

    /// ZenJ itself has put `k` at `to`.
    pub fn moved(&mut self, k: Knob, to: f32) {
        self.knobs.insert(k, to.clamp(0.0, 1.0));
    }

    /// Where `k` was last left, when it has been moved.
    pub fn knob(&self, k: Knob) -> Option<f32> {
        self.knobs.get(&k).copied()
    }

    /// How much of deck `d` the room hears, `0..=1`: its channel fader —
    /// taken as up while nobody has moved it — through the crossfader, decks
    /// 1 and 3 on its left, 2 and 4 on its right, each side full until the
    /// fader passes the middle towards the other.
    pub fn air(&self, d: u8) -> f32 {
        let fader = self.knob(Knob::Fader(d)).unwrap_or(1.0);
        let x = self.knob(Knob::Crossfader).unwrap_or(0.5);
        let side = match d % 2 {
            1 => (2.0 * (1.0 - x)).min(1.0),
            _ => (2.0 * x).min(1.0),
        };
        fader * side
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    fn touch(control: Control, reading: Reading) -> Touch {
        Touch {
            control,
            reading,
            at: Instant::now(),
        }
    }

    /// **The mixer is where the hands left it**: a knob at its last
    /// position, a button held while it is down.
    #[test]
    fn the_mixer_is_where_the_hands_left_it() {
        let mut m = Mixer::default();
        assert_eq!(m.knob(Knob::Fader(1)), None, "not touched yet");
        m.touch(&touch(Knob::Fader(1).into(), Reading::At(0.25)));
        m.touch(&touch(Knob::Fader(1).into(), Reading::At(0.75)));
        assert_eq!(m.knob(Knob::Fader(1)), Some(0.75));
        m.touch(&touch(Button::LoopIn(2).into(), Reading::Pressed));
        assert!(m.held.contains(&Button::LoopIn(2)));
        m.touch(&touch(Button::LoopIn(2).into(), Reading::Released));
        assert!(m.held.is_empty());
        assert_eq!(m.touches, 4);
    }

    /// **The room hears a deck through its fader and the crossfader**: a
    /// fader nobody touched is up; the crossfader in the middle is both
    /// decks full; past the middle it takes the far side away.
    #[test]
    fn the_room_hears_a_deck_through_its_faders() {
        let mut m = Mixer::default();
        assert_eq!((m.air(1), m.air(2)), (1.0, 1.0));
        m.touch(&touch(Knob::Fader(2).into(), Reading::At(0.5)));
        assert_eq!(m.air(2), 0.5);
        m.touch(&touch(Knob::Crossfader.into(), Reading::At(0.0)));
        assert_eq!((m.air(1), m.air(2)), (1.0, 0.0), "hard left");
        m.touch(&touch(Knob::Crossfader.into(), Reading::At(0.75)));
        assert_eq!(m.air(1), 0.5);
        assert_eq!(m.air(2), 0.5, "the fader's half, the crossfader's whole");
        assert_eq!(m.air(3), 0.5, "deck 3 rides the left");
    }

    /// **The mixer is read as JSON** by the tools and the decks' view, each
    /// control by its name.
    #[test]
    fn the_mixer_is_its_json() {
        let mut m = Mixer::default();
        m.touch(&touch(Knob::Fader(1).into(), Reading::At(1.0)));
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!(v["knobs"]["deck1.fader"], 1.0);
    }
}
