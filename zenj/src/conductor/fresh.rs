//! A deck just loaded, kept still until ZenJ starts it (§6.2). rekordbox
//! keeps a deck in play whose track ran out to its end, though the deck reads
//! as stopped there: a track loaded onto it starts at once. So a deck that
//! runs by itself just after its load, another playing, is stopped again.
//!
//! With no other deck playing it is left to run: it is all there is to hear,
//! and the brain starts it (`Command::Start`).

use std::time::{Duration, Instant};

use crate::control::Button;
use crate::deck::Snapshot;

/// How long after a load a deck that runs was started by the load.
const BY_LOAD: Duration = Duration::from_secs(8);
/// How long a press takes to show on the deck: pressed again sooner, play
/// would start what it had just stopped.
const SHOWS: Duration = Duration::from_secs(1);

/// One deck since its load.
#[derive(Debug, Clone, Copy)]
pub struct Fresh {
    pub deck: u8,
    loaded: Instant,
    pressed: Option<Instant>,
}

impl Fresh {
    pub fn new(deck: u8, loaded: Instant) -> Fresh {
        Fresh {
            deck,
            loaded,
            pressed: None,
        }
    }

    /// Whether its load is long enough ago at `now` for it to be left alone.
    pub fn over(&self, now: Instant) -> bool {
        now.duration_since(self.loaded) >= BY_LOAD
    }

    /// The button that stops it at `now`, when it runs under another deck.
    pub fn look(&mut self, snap: &Snapshot, now: Instant) -> Option<Button> {
        let plays = |own: bool| {
            let mut decks = snap.decks.iter();
            decks.any(|d| d.playing && (d.number == self.deck) == own)
        };
        let waits = self.pressed.is_some_and(|t| now.duration_since(t) < SHOWS);
        if waits || !plays(true) || !plays(false) {
            return None;
        }
        self.pressed = Some(now);
        Some(Button::Play(self.deck))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

    fn decks(one: bool, two: bool) -> Snapshot {
        let deck = |number, playing| Deck {
            number,
            loaded: true,
            song: None,
            track: None,
            bpm: 120.0,
            position_ms: 0.0,
            beat: Some(0.0),
            playing,
            looping: None,
            lamps: Lamps::default(),
        };
        Snapshot {
            decks: vec![deck(1, one), deck(2, two)],
            master: None,
            blind: None,
        }
    }

    /// **A deck its load started is stopped, once**: not pressed again before
    /// the press can show, and again when it still runs after that.
    #[test]
    fn a_deck_its_load_started_is_stopped() {
        let t0 = Instant::now();
        let mut f = Fresh::new(1, t0);
        assert_eq!(f.look(&decks(false, true), t0), None);
        let stop = Some(Button::Play(1));
        assert_eq!(f.look(&decks(true, true), t0), stop);
        let soon = t0 + Duration::from_millis(500);
        assert_eq!(f.look(&decks(true, true), soon), None);
        let later = t0 + Duration::from_millis(1500);
        assert_eq!(f.look(&decks(false, true), later), None);
        assert_eq!(f.look(&decks(true, true), later), stop);
    }

    /// **The only deck that plays is left to play.**
    #[test]
    fn the_only_deck_that_plays_is_left_to_play() {
        let t0 = Instant::now();
        assert_eq!(Fresh::new(1, t0).look(&decks(true, false), t0), None);
    }

    /// **It is looked after for eight seconds**, no plan starting it sooner.
    #[test]
    fn it_is_looked_after_for_eight_seconds() {
        let t0 = Instant::now();
        let f = Fresh::new(1, t0);
        assert!(!f.over(t0 + Duration::from_millis(7999)));
        assert!(f.over(t0 + Duration::from_secs(8)));
    }
}
