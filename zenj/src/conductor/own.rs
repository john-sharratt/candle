//! A cued deck put at its track's own tempo (§5.3): its beat sync let go, its
//! tempo fader reset, and the tempo the reader sees checked — rekordbox can
//! miss a reset pressed as it lets go of sync, and the deck would play its
//! whole track at the other's tempo. So the reset waits until sync is seen off,
//! and is pressed again until the tempo is there. A deck that plays is heard,
//! and its tempo is not made to jump.

use std::time::{Duration, Instant};

use crate::control::Button;
use crate::deck::Deck;

/// How far from its own a tempo counts as there, as a share of it: the
/// analysis and rekordbox's grid differ by less.
const NEAR: f32 = 0.01;
/// The least time between presses: what one did is read before the next.
const PRESS_GAP: Duration = Duration::from_millis(400);
/// How long it goes on before it is let go: the four bars a deck is made ready
/// in last longer.
const GIVE_UP: Duration = Duration::from_secs(6);

/// One deck on its way to its own tempo, `bpm`.
#[derive(Debug, Clone, Copy)]
pub struct Own {
    pub deck: u8,
    bpm: f32,
    start: Instant,
    pressed: Option<Instant>,
}

impl Own {
    pub fn new(deck: u8, bpm: f32, start: Instant) -> Own {
        Own {
            deck,
            bpm,
            start,
            pressed: None,
        }
    }

    /// Whether `bpm` is the track's own, or its half or double: a grid may be
    /// counted at either.
    fn there(&self, bpm: f32) -> bool {
        [0.5, 1.0, 2.0]
            .into_iter()
            .any(|x| (bpm - self.bpm * x).abs() <= self.bpm * x * NEAR)
    }

    /// The button to press at `now`, with the deck as `deck` shows it, if any;
    /// and whether this is over.
    pub fn look(&mut self, deck: &Deck, now: Instant) -> (Option<Button>, bool) {
        let there = !deck.lamps.sync && self.there(deck.bpm);
        if there {
            return (None, true);
        }
        if deck.playing || now.duration_since(self.start) >= GIVE_UP {
            tracing::warn!(
                "deck {} is at {:.2} BPM, not its own {:.2}",
                self.deck,
                deck.bpm,
                self.bpm
            );
            return (None, true);
        }
        if (self.pressed).is_some_and(|at| now.duration_since(at) < PRESS_GAP) {
            return (None, false);
        }
        self.pressed = Some(now);
        let press = match deck.lamps.sync {
            true => Button::Sync(self.deck),
            false => Button::TempoReset(self.deck),
        };
        (Some(press), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;

    fn deck(sync: bool, bpm: f32) -> Deck {
        Deck {
            number: 2,
            loaded: true,
            song: None,
            track: None,
            bpm,
            position_ms: 0.0,
            beat: Some(0.0),
            playing: false,
            looping: None,
            lamps: Lamps {
                sync,
                ..Lamps::default()
            },
        }
    }

    /// A track of 114 on a deck synced to 126.88, looked at every 100 ms,
    /// whose first `lost` resets do nothing: what is pressed, and its tempo.
    fn own(lost: usize) -> (Vec<Button>, f32) {
        let t0 = Instant::now();
        let mut o = Own::new(2, 114.0, t0);
        let (mut d, mut lost, mut pressed) = (deck(true, 126.88), lost, Vec::new());
        for i in 0..100 {
            let (press, over) = o.look(&d, t0 + Duration::from_millis(i * 100));
            match press {
                Some(Button::Sync(2)) => d.lamps.sync = false,
                Some(Button::TempoReset(2)) if lost > 0 => lost -= 1,
                Some(Button::TempoReset(2)) => d.bpm = 114.0,
                Some(other) => panic!("{other:?}"),
                None => {}
            }
            pressed.extend(press);
            if over {
                return (pressed, d.bpm);
            }
        }
        panic!("never over");
    }

    /// **A deck is put at its own tempo, whatever rekordbox misses**: sync let
    /// go, then the reset, again when the first did nothing.
    #[test]
    fn a_deck_is_put_at_its_own_tempo() {
        let (sync, reset) = (Button::Sync(2), Button::TempoReset(2));
        assert_eq!(own(0), (vec![sync, reset], 114.0));
        assert_eq!(own(2), (vec![sync, reset, reset, reset], 114.0));
    }

    /// **One there already is left alone**, one counted at double time too.
    #[test]
    fn a_deck_at_its_own_tempo_is_left_alone() {
        let t0 = Instant::now();
        for bpm in [114.0, 114.5, 228.0, 57.0] {
            let got = Own::new(2, 114.0, t0).look(&deck(false, bpm), t0);
            assert_eq!(got, (None, true), "{bpm}");
        }
    }

    /// **A deck that plays is not made to jump**, and one that never answers is
    /// let go.
    #[test]
    fn a_playing_deck_and_one_that_never_answers_are_let_go() {
        let t0 = Instant::now();
        let on = Deck {
            playing: true,
            ..deck(false, 126.88)
        };
        assert_eq!(Own::new(2, 114.0, t0).look(&on, t0), (None, true));
        let late = t0 + Duration::from_secs(6);
        let got = Own::new(2, 114.0, t0).look(&deck(false, 126.88), late);
        assert_eq!(got, (None, true));
    }
}
