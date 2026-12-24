//! Closed-loop loading (§6.2): the next track's row has been selected on
//! *NYE Next* by the load scenario (`rekordbox::scenario::load`, run by the
//! brain), and "load
//! to deck *n*" is pressed over MIDI. "Load" takes the row selected in the
//! list wherever the browse keys are, whether the browse keys selected it —
//! steered by memory, each press checked (`rekordbox::scenario::midi_hands`)
//! — or a click did. The deck reader then says whether the deck holds the intended
//! track. Not there in time, "load" is pressed again — twice at most — and
//! then the load has failed, and the brain makes the browser ready again.
//!
//! Before each press, rekordbox's memory says which row is selected
//! (`deck::browser`): "load" is pressed only while it is the song meant, so a
//! click that missed, a list scrolled or a hand on the browser is a failed
//! load, never another track on the deck.
//!
//! A track Spotify refuses leaves the deck as a press lost does, and every
//! press asks for it again though the limit it was refused for stands: before
//! "load" is pressed again rekordbox's log is asked for a refusal since the
//! first press (`rekordbox::spotify_log`), and one ends the load.
//!
//! The deck names a song it was not given too, with no tempo (BlackWorld,
//! 2026-12-24): a song is on its deck once the deck has its tempo, and one
//! named without is waited for, [`GIVEN_WITHIN`] at most, while it is fetched.
//!
//! A deck that plays is never loaded: rekordbox keeps a deck playing through
//! a load, so the new track would start at once on a deck left playing past
//! its end (BlackWorld, 2026-12-03).

use std::time::{Duration, Instant};

use crate::control::Button;
use crate::deck::browser::Browser;
use crate::deck::Snapshot;
use crate::music::TrackId;
use crate::rekordbox::spotify_log::newly;

/// How long a load may take to show on the deck.
pub const SHOWS_WITHIN: Duration = Duration::from_secs(4);
/// How long a song the deck names may take to be fetched and show its tempo.
pub const GIVEN_WITHIN: Duration = Duration::from_secs(30);
/// How often the log is asked for a refusal while a song named is fetched.
const ASK_EVERY: Duration = Duration::from_millis(500);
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
    /// Spotify did not give the song: why, as its log says.
    Withheld(String),
}

/// The song a load means: what the browser's selected row must be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meant {
    pub title: String,
    pub artists: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Load {
    pub deck: u8,
    pub track: TrackId,
    pub meant: Meant,
    tries: u32,
    pressed_at: Option<Instant>,
    /// The last track Spotify had refused when "load" was first pressed.
    before: Option<String>,
    /// When the log was last asked for a refusal.
    asked_at: Option<Instant>,
}

impl Load {
    pub fn new(deck: u8, track: TrackId, meant: Meant) -> Load {
        Load {
            deck,
            track,
            meant,
            tries: 0,
            pressed_at: None,
            before: None,
            asked_at: None,
        }
    }

    /// Why "load" must not be pressed, as rekordbox's memory shows its
    /// browser: nothing selected, or a row that is another song, or another
    /// mix of it than the one listed beside it (`deck::mixes`). A browser
    /// that cannot be read says nothing against it.
    fn refused(&self, browser: Option<&Browser>) -> Option<String> {
        let b = browser?;
        let Some(row) = b.selected_row() else {
            return Some(format!(
                "nothing is selected in rekordbox's list ({})",
                b.playlist
            ));
        };
        (!b.selects(&self.meant.title, &self.meant.artists)).then(|| {
            format!(
                "rekordbox's list has {} — {} selected, not {}",
                row.artist, row.title, self.meant.title
            )
        })
    }

    /// The next step at `now`, given what the reader shows and what the
    /// browser's memory says is selected; `refusal` gives the last track
    /// Spotify refused, asked only about a press.
    pub fn step(
        &mut self,
        now: Instant,
        s: &Snapshot,
        browser: Option<&Browser>,
        refusal: &dyn Fn() -> Option<String>,
    ) -> Step {
        let deck = s.deck(self.deck);
        let held = deck.and_then(|d| d.track.as_ref());
        let named = held == Some(&self.track);
        if named && deck.is_some_and(|d| d.bpm > 0.0) {
            return Step::Loaded;
        }
        if let (true, Some(pressed)) = (named, self.pressed_at) {
            if self.asked_at.is_none_or(|t| now - t >= ASK_EVERY) {
                self.asked_at = Some(now);
                if let Some(why) = newly(&self.before, &refusal()) {
                    return Step::Withheld(why.into());
                }
            }
            return match now - pressed < GIVEN_WITHIN {
                true => Step::Waiting,
                false => Step::Failed(format!(
                    "deck {} names {} and has no tempo for it after {} s",
                    self.deck,
                    self.meant.title,
                    GIVEN_WITHIN.as_secs()
                )),
            };
        }
        if deck.is_some_and(|d| d.playing) {
            return Step::Failed(format!(
                "deck {} plays: a track loaded onto it would start at once",
                self.deck
            ));
        }
        let pressing = match self.pressed_at {
            None => true,
            Some(at) if now.duration_since(at) < SHOWS_WITHIN => return Step::Waiting,
            Some(_) => {
                if let Some(why) = newly(&self.before, &refusal()) {
                    return Step::Withheld(why.into());
                }
                self.tries < RETRIES
            }
        };
        if pressing {
            if let Some(why) = self.refused(browser) {
                return Step::Failed(why);
            }
        }
        match self.pressed_at {
            None => {
                self.before = refusal();
                self.pressed_at = Some(now);
                Step::Press(vec![Button::Load(self.deck)])
            }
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
    use crate::deck::browser::Row;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::rekordbox::spotify_log::FAILED;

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

    fn meant() -> Meant {
        Meant {
            title: "Poison".into(),
            artists: vec!["Adam Sellouk".into()],
        }
    }

    /// Spotify refusing nothing.
    fn given() -> Option<String> {
        None
    }

    fn load() -> Load {
        Load::new(2, TrackId("want".into()), meant())
    }

    /// NYE 2027 with `row` selected: Poison, or Odyssey.
    fn browser(row: Option<usize>) -> Browser {
        let r = |title: &str, artist: &str| Row {
            title: title.into(),
            artist: artist.into(),
            path: String::new(),
        };
        Browser {
            playlist: "NYE 2027".into(),
            rows: vec![r("Poison", "Adam Sellouk"), r("Odyssey", "Alfa Romero")],
            selected: row,
        }
    }

    /// **A load presses "load" alone, watches, presses again twice, and
    /// gives up naming what the deck holds**; a deck that shows the track is
    /// loaded at once.
    #[test]
    fn a_load_is_confirmed_or_given_up() {
        let t0 = Instant::now();
        let mut l = load();
        let s = holding(Some("other"), false);
        assert_eq!(
            l.step(t0, &s, None, &given),
            Step::Press(vec![Button::Load(2)])
        );
        assert_eq!(
            l.step(t0 + Duration::from_secs(1), &s, None, &given),
            Step::Waiting
        );
        for i in 1..=RETRIES {
            let late = t0 + SHOWS_WITHIN * i + Duration::from_millis(1);
            assert_eq!(
                l.step(late, &s, None, &given),
                Step::Press(vec![Button::Load(2)])
            );
        }
        assert_eq!(
            l.step(t0 + SHOWS_WITHIN * 4, &s, None, &given),
            Step::Failed("deck 2 holds other, not want, after 3 tries".into())
        );
        assert_eq!(
            l.step(t0, &holding(Some("want"), false), None, &given),
            Step::Loaded
        );
        let mut l = load();
        let unnamed = holding(None, false);
        l.step(t0, &unnamed, None, &given);
        for i in 1..=RETRIES {
            let late = t0 + SHOWS_WITHIN * i + Duration::from_millis(1);
            l.step(late, &unnamed, None, &given);
        }
        assert_eq!(
            l.step(t0 + SHOWS_WITHIN * 4, &unnamed, None, &given),
            Step::Failed("deck 2 holds nothing it can name, not want, after 3 tries".into())
        );
    }

    /// **A track Spotify refuses is asked for once**, and one refused before
    /// the load says nothing of it.
    #[test]
    fn a_track_spotify_refuses_is_asked_for_once() {
        let t0 = Instant::now();
        let late = t0 + SHOWS_WITHIN + Duration::from_millis(1);
        let s = holding(Some("other"), false);
        let old = || Some("an old refusal".to_string());
        let new = || Some("a new refusal".to_string());
        let mut l = load();
        let press = Step::Press(vec![Button::Load(2)]);
        assert_eq!(l.step(t0, &s, None, &old), press);
        assert_eq!(l.clone().step(late, &s, None, &old), press);
        assert_eq!(l.step(late, &s, None, &new), Step::Withheld(FAILED.into()));
    }

    /// **A song the deck names without its tempo is not on it yet**: waited
    /// for while it is fetched, and withheld once Spotify's refusal is
    /// logged; named so before the load, it is asked for.
    #[test]
    fn a_song_named_without_its_tempo_is_not_loaded() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut named = holding(Some("want"), false);
        named.decks[0].bpm = 0.0;
        let new = || Some("a new refusal".to_string());
        let mut l = load();
        let press = Step::Press(vec![Button::Load(2)]);
        assert_eq!(l.step(t0, &named, None, &given), press);
        assert_eq!(l.step(t0 + s(5), &named, None, &given), Step::Waiting);
        let mut given_up = l.clone();
        assert_eq!(
            given_up.step(t0 + s(30), &named, None, &given),
            Step::Failed("deck 2 names Poison and has no tempo for it after 30 s".into())
        );
        assert_eq!(
            l.step(t0 + s(6), &named, None, &new),
            Step::Withheld(FAILED.into())
        );
        assert_eq!(
            l.step(t0 + s(7), &holding(Some("want"), false), None, &given),
            Step::Loaded
        );
    }

    /// **"Load" is pressed only while rekordbox's memory has the song meant
    /// selected**: another row selected, or none, fails the load before the
    /// press.
    #[test]
    fn load_is_pressed_only_on_the_song_meant() {
        let t0 = Instant::now();
        let s = holding(Some("other"), false);
        assert_eq!(
            load().step(t0, &s, Some(&browser(Some(0))), &given),
            Step::Press(vec![Button::Load(2)])
        );
        assert_eq!(
            load().step(t0, &s, Some(&browser(Some(1))), &given),
            Step::Failed("rekordbox's list has Alfa Romero — Odyssey selected, not Poison".into())
        );
        assert_eq!(
            load().step(t0, &s, Some(&browser(None)), &given),
            Step::Failed("nothing is selected in rekordbox's list (NYE 2027)".into())
        );
    }

    /// **A deck that plays is never loaded**, before the press or after it.
    #[test]
    fn a_playing_deck_is_never_loaded() {
        let t0 = Instant::now();
        let mut l = load();
        let why = Step::Failed("deck 2 plays: a track loaded onto it would start at once".into());
        assert_eq!(l.step(t0, &holding(Some("other"), true), None, &given), why);
        let mut l = load();
        assert!(matches!(
            l.step(t0, &holding(Some("other"), false), None, &given),
            Step::Press(_)
        ));
        assert_eq!(
            l.step(
                t0 + Duration::from_secs(1),
                &holding(Some("other"), true),
                None,
                &given
            ),
            why
        );
        assert_eq!(
            l.step(t0, &holding(Some("want"), true), None, &given),
            Step::Loaded,
            "the track there already, playing, is loaded"
        );
    }
}
