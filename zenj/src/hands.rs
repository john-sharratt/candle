//! A person and ZenJ on the same mixer (§6.3). ZenJ observes everything the
//! FLX4 sends, so it knows where each physical control sits and whether a
//! person is playing. Any touch — a knob, the crossfader, a jog, a pad, the
//! browse knob — gives the whole mixer to the person at once, and ZenJ has it
//! back when they have let it alone for a while (`conductor::lent`), or at
//! once by a pad combination or a word to Zen. A volume turned is not one
//! ([`Control::is_volume`]): ZenJ mixes on from where it was left.
//!
//! **No jump on hand-back.** The FLX4's controls are not motorised: a control
//! ZenJ moved in software sits somewhere the hardware does not. Handing the
//! mixer back, the conductor walks each one it moved to where the hardware is
//! ([`Hands::walk_back`]), so the next touch is seamless.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::control::{Button, Control, Knob};
use crate::midi::{Reading, Touch};
use crate::plan::Move;

/// How far a knob goes before a hand moved it: a worn fader left alone says
/// a step of its own now and then.
const MOVED: f32 = 2.0 / 127.0;

/// Who has the decks: a person, ZenJ beside them, or ZenJ. Named apart from
/// the house's mode (`docs/house_modes.md`), of which the decks are one part.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Holder {
    /// A person: ZenJ keeps *NYE Next* stocked and touches nothing on air.
    #[default]
    Human,
    /// ZenJ also loads the next track on the idle deck and cues it.
    Assist,
    /// ZenJ mixes.
    Zenj,
}

impl Holder {
    pub fn name(self) -> &'static str {
        match self {
            Holder::Human => "human",
            Holder::Assist => "assist",
            Holder::Zenj => "zenj",
        }
    }

    pub fn parse(s: &str) -> Option<Holder> {
        match s {
            "human" => Some(Holder::Human),
            "assist" => Some(Holder::Assist),
            "zenj" => Some(Holder::Zenj),
            _ => None,
        }
    }
}

/// The pad combinations that ask for more ZenJ (§15.1): every button of a
/// combination held at once.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Combos {
    #[serde(default)]
    pub assist: Vec<Control>,
    #[serde(default)]
    pub zenj: Vec<Control>,
}

/// What the FLX4 said of a person.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Change {
    /// A hand is on this control.
    Touched(Control),
    /// A pad combination asked for the decks to change hands.
    Asked(Holder),
}

#[derive(Debug, Default)]
pub struct Hands {
    holder: Holder,
    /// Where each physical knob sits, as the FLX4 last said.
    physical: BTreeMap<Knob, f32>,
    /// Where each stood when it was last a hand's doing.
    stood: BTreeMap<Knob, f32>,
    /// Where ZenJ has put each knob it moved, while it holds it.
    held: BTreeMap<Knob, f32>,
    /// Buttons held down now.
    down: BTreeSet<Button>,
    combos: Combos,
}

impl Hands {
    pub fn new(combos: Combos) -> Hands {
        Hands {
            combos,
            ..Hands::default()
        }
    }

    pub fn holder(&self) -> Holder {
        self.holder
    }

    /// The decks are `holder`'s from now on.
    pub fn set_holder(&mut self, holder: Holder) {
        if holder == Holder::Human {
            self.held.clear();
        }
        self.holder = holder;
    }

    /// Whether ZenJ may move the mixer now: it mixes.
    pub fn may_move(&self) -> bool {
        self.holder == Holder::Zenj
    }

    /// `knob` is at `to`, by ZenJ's doing or where a person left it for ZenJ.
    pub fn moved(&mut self, knob: Knob, to: f32) {
        self.held.insert(knob, to);
    }

    /// Where `knob` was last left, while ZenJ holds it.
    pub fn held(&self, knob: Knob) -> Option<f32> {
        self.held.get(&knob).copied()
    }

    pub fn physical(&self, knob: Knob) -> Option<f32> {
        self.physical.get(&knob).copied()
    }

    /// What `t` says of a person. The first the FLX4 says of a knob is only
    /// where it is.
    pub fn touch(&mut self, t: &Touch) -> Option<Change> {
        match (t.control, t.reading) {
            (Control::Knob(k), Reading::At(at)) => {
                self.physical.insert(k, at);
                let stood = *self.stood.entry(k).or_insert(at);
                if (at - stood).abs() < MOVED {
                    return None;
                }
                self.stood.insert(k, at);
                // rekordbox has it from the hardware now.
                self.held.remove(&k);
            }
            (Control::Button(b), Reading::Pressed) => {
                self.down.insert(b);
                if let Some(holder) = self.combination(t.control) {
                    return Some(Change::Asked(holder));
                }
            }
            (Control::Button(b), Reading::Released) => {
                self.down.remove(&b);
                return None;
            }
            (Control::Unnamed(..) | Control::Volume, _) => {}
            _ => return None,
        }
        Some(Change::Touched(t.control))
    }

    /// Whom the buttons held down now ask the decks for, `pressed` the last
    /// of them.
    fn combination(&self, pressed: Control) -> Option<Holder> {
        let whole = |combo: &[Control]| {
            let held = |c: &Control| matches!(c, Control::Button(x) if self.down.contains(x));
            combo.contains(&pressed) && combo.iter().all(held)
        };
        [
            (Holder::Zenj, &self.combos.zenj),
            (Holder::Assist, &self.combos.assist),
        ]
        .into_iter()
        .find(|(_, combo)| whole(combo))
        .map(|(holder, _)| holder)
    }

    /// The moves that walk every knob ZenJ holds to where the hardware sits,
    /// over `beats`, starting at beat `at`. ZenJ holds them until the decks
    /// are the person's, each walked from where it left it.
    pub fn walk_back(&self, at: f64, beats: f64) -> Vec<(f64, Move)> {
        self.held
            .iter()
            .filter_map(|(&knob, &now)| {
                let to = self.physical(knob).unwrap_or(knob.rest());
                ((to - now).abs() > 1.0 / 127.0).then_some((at, Move::Ramp { knob, to, beats }))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::control::Band;

    fn knob(k: Knob, at: f32) -> Touch {
        Touch {
            control: k.into(),
            reading: Reading::At(at),
            at: Instant::now(),
        }
    }

    fn press(b: impl Into<Control>, down: bool) -> Touch {
        Touch {
            control: b.into(),
            reading: if down {
                Reading::Pressed
            } else {
                Reading::Released
            },
            at: Instant::now(),
        }
    }

    fn combos() -> Combos {
        Combos {
            assist: vec![Button::HotCue(1, 7).into(), Button::HotCue(1, 8).into()],
            zenj: vec![Button::HotCue(2, 7).into(), Button::HotCue(2, 8).into()],
        }
    }

    /// **Any control a hand moves or presses is a touch**, one no map names
    /// too; a button let go, a fader's own jitter and the first word of where
    /// it stands are none. Jitter adds up to nothing, a slow hand does not.
    #[test]
    fn a_hand_on_any_control_is_a_touch() {
        let mut h = Hands::new(combos());
        h.set_holder(Holder::Zenj);
        let fader: Control = Knob::Fader(2).into();
        h.moved(Knob::Fader(2), 1.0);
        assert_eq!(h.touch(&knob(Knob::Fader(2), 0.5)), None, "where it stands");
        for at in [0.505, 0.495, 0.505] {
            assert_eq!(h.touch(&knob(Knob::Fader(2), at)), None, "its jitter");
        }
        assert_eq!(h.held(Knob::Fader(2)), Some(1.0));
        assert_eq!(h.touch(&knob(Knob::Fader(2), 0.51)), None);
        assert_eq!(
            h.touch(&knob(Knob::Fader(2), 0.52)),
            Some(Change::Touched(fader)),
            "a slow hand"
        );
        assert_eq!(h.held(Knob::Fader(2)), None);
        let jog: Control = Button::Jog(1).into();
        assert_eq!(h.touch(&press(jog, true)), Some(Change::Touched(jog)));
        assert_eq!(h.touch(&press(jog, false)), None);
        assert_eq!(
            h.touch(&press(Control::Unnamed(6, 0x41), true)),
            Some(Change::Touched(Control::Unnamed(6, 0x41)))
        );
        assert!(h.may_move());
        h.set_holder(Holder::Human);
        assert!(!h.may_move());
    }

    /// **A combination asks for its holder**: held whole at once, never by
    /// part of one, whose pads are touches like any other.
    #[test]
    fn a_combination_held_whole_asks_for_its_holder() {
        let mut h = Hands::new(combos());
        let touched = |b: Button| Some(Change::Touched(b.into()));
        let (c7, c8) = (Button::HotCue(2, 7), Button::HotCue(2, 8));
        assert_eq!(h.touch(&press(c7, true)), touched(c7));
        assert_eq!(h.touch(&press(c7, false)), None);
        assert_eq!(h.touch(&press(c8, true)), touched(c8), "one was let go");
        assert_eq!(h.touch(&press(c7, true)), Some(Change::Asked(Holder::Zenj)));
        h.set_holder(Holder::Zenj);
        h.touch(&press(Button::HotCue(1, 7), true));
        assert_eq!(
            h.touch(&press(Button::HotCue(1, 8), true)),
            Some(Change::Asked(Holder::Assist))
        );
    }

    /// **The walk back takes each held knob to the hardware**, over the
    /// beats given; a knob already there, or the hardware's unseen one at
    /// its rest, is handled too.
    #[test]
    fn the_walk_back_meets_the_hardware() {
        let mut h = Hands::new(combos());
        h.touch(&knob(Knob::Fader(1), 0.2));
        h.touch(&knob(Knob::Eq(2, Band::Low), 0.5));
        h.set_holder(Holder::Zenj);
        h.moved(Knob::Fader(1), 1.0);
        h.moved(Knob::Eq(2, Band::Low), 0.5);
        h.moved(Knob::Filter(2), 0.1);
        let ramp = |knob, to| {
            let beats = 4.0;
            (64.0, Move::Ramp { knob, to, beats })
        };
        assert_eq!(
            h.walk_back(64.0, 4.0),
            [ramp(Knob::Fader(1), 0.2), ramp(Knob::Filter(2), 0.5)]
        );
        h.set_holder(Holder::Human);
        assert!(h.walk_back(68.0, 4.0).is_empty(), "the person's");
    }
}
