//! The mixer as it stands (§6.6, `docs/house_lights.md` §6.6): every knob and
//! fader where a hand or ZenJ last left it, and the buttons held down now — a
//! hand's read from the controller's own messages, observed beside rekordbox,
//! ZenJ's as the conductor sends them — and from them how much of each deck the
//! room hears.
//!
//! The FLX4 says where a control is only when it moves, so a control nobody
//! has touched since ZenJ started is not known; a fader not known is taken to
//! be up, as one left alone in a set is.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::control::{Button, Control, Knob};
use crate::deck::Snapshot;
use crate::midi::{Reading, Touch};

/// The least of a deck the room hears.
pub const HEARD: f32 = 0.05;

/// The mixer as the hands and ZenJ have set it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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

    /// `snap` as the room hears it: a master nobody hears, faded out by hand
    /// and left running, gives way to the deck heard most. rekordbox goes on
    /// calling it the master until somebody presses that button or stops it,
    /// which a person mixing need not do.
    pub fn led<'a>(&self, snap: &'a Snapshot) -> Cow<'a, Snapshot> {
        let Some(air) = snap.on_air().filter(|d| self.air(d.number) <= HEARD) else {
            return Cow::Borrowed(snap);
        };
        let loudest = snap
            .decks
            .iter()
            .filter(|d| d.playing && self.air(d.number) > HEARD)
            .max_by(|a, b| self.air(a.number).total_cmp(&self.air(b.number)));
        match loudest {
            Some(d) if d.number != air.number => Cow::Owned(Snapshot {
                master: Some(d.number),
                ..snap.clone()
            }),
            _ => Cow::Borrowed(snap),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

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

    /// **A master faded out by hand leads nothing**: the deck the room hears
    /// does, until the master is brought back or nothing is heard at all.
    #[test]
    fn the_deck_heard_leads() {
        let deck = |number, playing| Deck {
            number,
            loaded: true,
            song: None,
            track: None,
            bpm: 128.0,
            position_ms: 0.0,
            beat: Some(0.0),
            playing,
            looping: None,
            lamps: Lamps::default(),
        };
        let mut snap = Snapshot {
            decks: vec![deck(1, true), deck(2, true)],
            master: Some(1),
            blind: None,
        };
        let on = |m: &Mixer, s: &Snapshot| m.led(s).on_air().map(|d| d.number);
        let mut m = Mixer::default();
        m.moved(Knob::Fader(1), 0.2);
        assert_eq!(on(&m, &snap), Some(1), "low, and still heard");
        m.moved(Knob::Fader(1), 0.0);
        assert_eq!(on(&m, &snap), Some(2));
        m.moved(Knob::Fader(2), 0.0);
        assert_eq!(on(&m, &snap), Some(1), "nothing is heard");
        m.moved(Knob::Fader(2), 1.0);
        snap.decks[1].playing = false;
        assert_eq!(on(&m, &snap), Some(1), "a stopped deck leads nothing");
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
