//! Closed-loop loading (§6.2): the next track's row has been selected on
//! *NYE Next* by the screen (`drive::prepare`, sent by the brain), and "load
//! to deck *n*" is pressed over MIDI. "Load" takes the row selected in the
//! list wherever the browse encoder is — a click selects the row but does not
//! move the encoder, so the browser is never moved by MIDI (BlackWorld,
//! 2026-12-03: an encoder left on the source strip moved rekordbox from
//! Spotify to TIDAL on one browse-up; "load" alone put the clicked row on the
//! deck). The deck reader then says whether the deck holds the intended
//! track. Not there in time, "load" is pressed again — twice at most — and
//! then the load has failed, and the brain makes the browser ready again.
//!
//! A deck that plays is never loaded: rekordbox keeps a deck playing through
//! a load, so the new track would start at once on a deck left playing past
//! its end (BlackWorld, 2026-12-03).

use std::time::{Duration, Instant};

use crate::control::Button;
use crate::deck::Snapshot;
use crate::music::TrackId;

/// How long a load may take to show on the deck.
pub const SHOWS_WITHIN: Duration = Duration::from_secs(4);
/// Tries after the first.
pub const RETRIES: u32 = 2;

/// Where a load is.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// Press these, then watch the deck.
    Press(Vec<Button>),
    Waiting,
    Loaded,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct Load {
    pub deck: u8,
    pub track: TrackId,
    tries: u32,
    pressed_at: Option<Instant>,
}

impl Load {
    pub fn new(deck: u8, track: TrackId) -> Load {
        Load {
            deck,
            track,
            tries: 0,
            pressed_at: None,
        }
    }

    /// The next step at `now`, given what the reader shows.
    pub fn step(&mut self, now: Instant, s: &Snapshot) -> Step {
        let deck = s.deck(self.deck);
        let held = deck.and_then(|d| d.track.as_ref());
        if held == Some(&self.track) {
            return Step::Loaded;
        }
        if deck.is_some_and(|d| d.playing) {
            return Step::Failed(format!(
                "deck {} plays: a track loaded onto it would start at once",
                self.deck
            ));
        }
        match self.pressed_at {
            None => {
                self.pressed_at = Some(now);
                Step::Press(vec![Button::Load(self.deck)])
            }
            Some(at) if now.duration_since(at) < SHOWS_WITHIN => Step::Waiting,
            Some(_) if self.tries < RETRIES => {
                self.tries += 1;
                self.pressed_at = Some(now);
                Step::Press(vec![Button::Load(self.deck)])
            }
            Some(_) => {
                let held = held.map_or("nothing it can name".into(), |t| t.to_string());
                Step::Failed(format!(
                    "deck {} holds {held}, not {}, after {} tries",
                    self.deck,
                    self.track,
                    RETRIES + 1
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

    fn holding(track: Option<&str>, playing: bool) -> Snapshot {
        Snapshot {
            decks: vec![Deck {
                number: 2,
                loaded: true,
                song: None,
                track: track.map(|t| TrackId(t.into())),
                bpm: 120.0,
                position_ms: 0.0,
                beat: Some(0.0),
                playing,
                looping: None,
                lamps: Lamps::default(),
            }],
            master: None,
            blind: None,
        }
    }

    /// **A load presses "load" alone, watches, presses again twice, and
    /// gives up naming what the deck holds**; a deck that shows the track is
    /// loaded at once.
    #[test]
    fn a_load_is_confirmed_or_given_up() {
        let t0 = Instant::now();
        let mut l = Load::new(2, TrackId("want".into()));
        let s = holding(Some("other"), false);
        assert_eq!(l.step(t0, &s), Step::Press(vec![Button::Load(2)]));
        assert_eq!(l.step(t0 + Duration::from_secs(1), &s), Step::Waiting);
        for i in 1..=RETRIES {
            assert_eq!(
                l.step(t0 + SHOWS_WITHIN * i + Duration::from_millis(1), &s),
                Step::Press(vec![Button::Load(2)])
            );
        }
        assert_eq!(
            l.step(t0 + SHOWS_WITHIN * 4, &s),
            Step::Failed("deck 2 holds other, not want, after 3 tries".into())
        );
        assert_eq!(l.step(t0, &holding(Some("want"), false)), Step::Loaded);
        let mut l = Load::new(2, TrackId("want".into()));
        let unnamed = holding(None, false);
        l.step(t0, &unnamed);
        for i in 1..=RETRIES {
            l.step(t0 + SHOWS_WITHIN * i + Duration::from_millis(1), &unnamed);
        }
        assert_eq!(
            l.step(t0 + SHOWS_WITHIN * 4, &unnamed),
            Step::Failed("deck 2 holds nothing it can name, not want, after 3 tries".into())
        );
    }

    /// **A deck that plays is never loaded**, before the press or after it.
    #[test]
    fn a_playing_deck_is_never_loaded() {
        let t0 = Instant::now();
        let mut l = Load::new(2, TrackId("want".into()));
        let why = Step::Failed("deck 2 plays: a track loaded onto it would start at once".into());
        assert_eq!(l.step(t0, &holding(Some("other"), true)), why);
        let mut l = Load::new(2, TrackId("want".into()));
        assert!(matches!(
            l.step(t0, &holding(Some("other"), false)),
            Step::Press(_)
        ));
        assert_eq!(
            l.step(t0 + Duration::from_secs(1), &holding(Some("other"), true)),
            why
        );
        assert_eq!(
            l.step(t0, &holding(Some("want"), true)),
            Step::Loaded,
            "the track there already, playing, is loaded"
        );
    }
}
