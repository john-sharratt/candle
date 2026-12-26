//! The way of the deck on air to the master (§7.3). A crossfader left over at
//! one side, a fader left down, silences a deck that plays: rekordbox's on-air
//! lamp says so, and the way is opened again. The FLX4's controls keep their
//! places when nobody is there, so ZenJ opens the crossfader as it takes the
//! decks, too.

use crate::control::Knob;
use crate::deck::Snapshot;
use crate::mixer::HEARD;

/// The bars a deck may play unheard before its way is opened.
pub const UNHEARD_BARS: u32 = 2;

/// What the on-air lamps have said, bar by bar.
#[derive(Debug, Default)]
pub struct Channel {
    /// Whether rekordbox has lit any deck's on-air lamp: until it has, one
    /// that is out says nothing.
    lights: bool,
    /// The deck playing unheard, and for how many bars.
    unheard: Option<(u8, u32)>,
}

impl Channel {
    /// A bar's look at `snap`: the deck on air when it has now played
    /// [`UNHEARD_BARS`] unheard, told once each time.
    pub fn bar(&mut self, snap: &Snapshot) -> Option<u8> {
        self.lights |= snap.decks.iter().any(|d| d.lamps.on_air);
        let deck = snap
            .on_air()
            .filter(|d| self.lights && !d.lamps.on_air)
            .map(|d| d.number);
        let Some(n) = deck else {
            self.unheard = None;
            return None;
        };
        let bars = match self.unheard {
            Some((was, bars)) if was == n => bars + 1,
            _ => 1,
        };
        self.unheard = Some((n, bars));
        (bars == UNHEARD_BARS).then_some(n)
    }

    /// Nothing unheard: a plan is moving the mixer itself.
    pub fn clear(&mut self) {
        self.unheard = None;
    }
}

/// Where the knobs on `deck`'s way go for it to be heard: the crossfader in
/// the middle, its filter open, its fader where it was `held`, by ZenJ or a
/// hand, or up when nobody would hear it there.
pub fn open(deck: u8, held: Option<f32>) -> [(Knob, f32); 3] {
    [
        (Knob::Crossfader, 0.5),
        (Knob::Filter(deck), 0.5),
        (
            Knob::Fader(deck),
            held.filter(|at| *at > HEARD).unwrap_or(1.0),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

    /// Deck 2 alone on air, its on-air lamp lit or out.
    fn playing(lit: bool) -> Snapshot {
        Snapshot {
            decks: vec![Deck {
                number: 2,
                loaded: true,
                song: None,
                track: None,
                bpm: 128.0,
                position_ms: 0.0,
                beat: Some(0.0),
                playing: true,
                looping: None,
                lamps: Lamps {
                    on_air: lit,
                    ..Lamps::default()
                },
            }],
            master: Some(2),
            blind: None,
        }
    }

    /// **A deck two bars unheard is told, once**: never before rekordbox has
    /// lit a lamp, not for one bar, and again after it was heard between.
    #[test]
    fn a_deck_unheard_is_told_once() {
        let mut c = Channel::default();
        assert_eq!([(); 3].map(|_| c.bar(&playing(false))), [None; 3]);
        assert_eq!(c.bar(&playing(true)), None);
        assert_eq!(
            [(); 4].map(|_| c.bar(&playing(false))),
            [None, Some(2), None, None]
        );
        assert_eq!(c.bar(&playing(true)), None);
        assert_eq!(c.bar(&playing(false)), None);
        c.clear();
        assert_eq!(c.bar(&playing(false)), None);
        assert_eq!(c.bar(&playing(false)), Some(2));
    }

    /// **The way opened**: the crossfader in the middle, the filter open, the
    /// fader where ZenJ held it, and up when it held it down or not at all.
    #[test]
    fn the_way_opened() {
        let fader = |held| open(2, held)[2];
        assert_eq!(
            open(2, Some(0.4)),
            [
                (Knob::Crossfader, 0.5),
                (Knob::Filter(2), 0.5),
                (Knob::Fader(2), 0.4),
            ]
        );
        assert_eq!(fader(Some(0.0)), (Knob::Fader(2), 1.0));
        assert_eq!(fader(Some(0.05)), (Knob::Fader(2), 1.0));
        assert_eq!(fader(None), (Knob::Fader(2), 1.0));
    }
}
