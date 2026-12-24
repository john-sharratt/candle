//! What the MIDI hands (`midi_hands`) work through: a key pressed on the
//! virtual controller, and a look at rekordbox's memory — where the browse
//! keys are, the open list, what each deck holds. Live it is rekordbox
//! (`live_keys`); in the tests, a browser that behaves as rekordbox's was
//! measured to (`fake_keys`).

use crate::control::Button;
use crate::deck::browser::Browser;
use crate::deck::display::TOP;
use crate::deck::listed::Listed;
use crate::deck::tree::{same_name, Item};
use crate::next::Source;

/// Whether the browse keys at `place` are in a source's tree.
pub fn in_tree(place: &str) -> bool {
    [Source::Spotify, Source::Tidal]
        .iter()
        .any(|s| same_name(s.name(), place))
}

/// Whether the browse keys at `place` are in a list: neither at the top nor
/// in a source's tree.
pub fn in_list(place: &str) -> bool {
    place != TOP && !in_tree(place)
}

/// rekordbox's memory at one instant, as the MIDI hands see it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Look {
    /// Where the browse keys are (`deck::display::place`): the top, a
    /// source's tree by its name, a playlist's list by its name.
    pub place: String,
    /// The open list, when asked for and it can be read: its `playlist` is
    /// `place`.
    pub list: Option<Browser>,
    /// The tree of the source the keys are in (`deck::tree`), its item
    /// named as `place`, while they are in it and it can be read.
    pub tree: Option<Item>,
    /// Each deck's song, title then artist, from deck 1.
    pub decks: Vec<Option<(String, String)>>,
    /// Whether each deck plays, from deck 1, by its player's state; none
    /// where its state could not be read.
    pub playing: Vec<Option<bool>>,
    /// Whether each deck's track is analysed, from deck 1: its tempo read
    /// as a tempo — a deck reads 0 until rekordbox has analysed what was
    /// loaded on it.
    pub analysed: Vec<bool>,
    /// Where each deck plays, in milliseconds of its track, from deck 1;
    /// none where it could not be read.
    pub position_ms: Vec<Option<i64>>,
}

impl Look {
    /// Deck `deck`'s song, title then artist.
    pub fn deck(&self, deck: u8) -> Option<&(String, String)> {
        self.decks.get(usize::from(deck).checked_sub(1)?)?.as_ref()
    }

    /// Whether deck `deck` plays; none when it is not known.
    pub fn plays(&self, deck: u8) -> Option<bool> {
        *self.playing.get(usize::from(deck).checked_sub(1)?)?
    }

    /// Where deck `deck` plays, in milliseconds; none when it is not known.
    pub fn position_ms(&self, deck: u8) -> Option<i64> {
        *self.position_ms.get(usize::from(deck).checked_sub(1)?)?
    }

    /// Whether deck `deck`'s track is analysed.
    pub fn analysed(&self, deck: u8) -> bool {
        let at = usize::from(deck).checked_sub(1);
        at.and_then(|i| self.analysed.get(i))
            .copied()
            .unwrap_or(false)
    }

    /// Deck `deck` said: its song, whether it plays, whether it is analysed
    /// and where it plays — `Daft Punk — One More Time (playing) at 1:23.4`.
    pub fn said(&self, deck: u8) -> String {
        let Some((title, artist)) = self.deck(deck) else {
            return "empty".into();
        };
        let play = match self.plays(deck) {
            Some(true) => " (playing)",
            Some(false) => "",
            None => " (play unknown)",
        };
        let analysed = match self.analysed(deck) {
            true => "",
            false => " (analysing)",
        };
        let at = self.position_ms(deck).map_or(String::new(), |ms| {
            let (sign, ms) = (if ms < 0 { "-" } else { "" }, ms.unsigned_abs());
            format!(
                " at {sign}{}:{:02}.{}",
                ms / 60_000,
                ms / 1000 % 60,
                ms / 100 % 10
            )
        });
        format!("{artist} — {title}{play}{analysed}{at}")
    }
}

/// What a key or a look says once rekordbox's process has ended under it —
/// crashed or closed — mid-routine: the routine ends there, as nothing it
/// presses or reads means anything until rekordbox is started again.
pub const STOPPED: &str = "rekordbox has stopped";

/// The virtual controller's keys and rekordbox's memory.
pub trait Keys {
    /// `b` pressed and let go; [`STOPPED`] once rekordbox has ended.
    fn press(&mut self, b: Button) -> Result<(), String>;
    /// rekordbox's memory now; the open list only when `list` asks for it,
    /// as reading it may cost a search of the heap. [`STOPPED`] once
    /// rekordbox has ended.
    fn look(&mut self, list: bool) -> Result<Look, String>;
    /// The list showing, wherever the keys are: a search's results are in no
    /// playlist, and the keys stay in the tree beside them.
    fn listed(&mut self) -> Option<Browser>;
    /// The rows of the list showing, each with its length and tempo.
    fn detailed(&mut self) -> Option<Vec<Listed>>;
    /// The last track Spotify refused, as rekordbox logged it
    /// (`rekordbox::spotify_log`); none when it has refused none lately.
    fn refused(&mut self) -> Option<String>;
    /// `ms` milliseconds let pass.
    fn wait(&mut self, ms: u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A deck is said with where it plays**: its song, playing and
    /// analysed, at its position to the tenth of a second; a deck whose
    /// position is unread says none, an empty deck says so, and a position
    /// before the track's start reads negative.
    #[test]
    fn a_deck_is_said_with_where_it_plays() {
        let l = Look {
            decks: vec![
                Some(("One More Time".into(), "Daft Punk".into())),
                Some(("Strobe".into(), "deadmau5".into())),
                None,
                Some(("Intro".into(), "The xx".into())),
            ],
            playing: vec![Some(true), None, None, Some(false)],
            analysed: vec![true, false, false, true],
            position_ms: vec![Some(83_456), None, None, Some(-1_250)],
            ..Look::default()
        };
        assert_eq!(l.said(1), "Daft Punk — One More Time (playing) at 1:23.4");
        assert_eq!(l.said(2), "deadmau5 — Strobe (play unknown) (analysing)");
        assert_eq!(l.said(3), "empty");
        assert_eq!(l.said(4), "The xx — Intro at -0:01.2");
        assert_eq!(l.said(5), "empty");
    }
}
