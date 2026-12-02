//! Closed-loop loading (§6.2), by MIDI and memory alone. The next track sits
//! alone on *NYE Next*, and the browser's tree was left on *NYE Next* when
//! the screen last made the browser ready (`brain::run`). A load gives the
//! encoder to the tree by what the browser's memory says (`deck::browse`),
//! moves the tree's selection up and back down — *NYE Next* sits in a
//! folder, so a row is always above it — so the service's playlist is
//! fetched again, gives the encoder to the list, and presses "load to deck
//! *n*" on the list's first row. The deck reader then says whether the deck
//! holds the intended track: that is the only proof taken. Not there in
//! time, the whole way is tried again — twice at most — and then the load
//! has failed, and the brain makes the browser ready on its screen.
//!
//! Nothing here looks at the screen, so a load works while rekordbox's
//! Windows session is disconnected or locked.

use std::fmt;
use std::time::{Duration, Instant};

use crate::control::Button;
use crate::deck::browse::{Browse, Pane};
use crate::deck::Snapshot;
use crate::music::TrackId;

/// Presses of browse-up that reach the first row from anywhere in a short
/// playlist.
pub const TO_TOP: usize = 24;
/// How long a load may take to show on the deck.
pub const SHOWS_WITHIN: Duration = Duration::from_secs(4);
/// Tries after the first.
pub const RETRIES: u32 = 2;
/// How long a press takes to show in the browser's memory.
pub const SETTLES: Duration = Duration::from_millis(300);
/// How long the service takes to fetch a playlist selected again.
pub const FETCHES: Duration = Duration::from_secs(2);
/// Presses one try may make before the browser is said not to follow.
pub const MOVES: u32 = 8;

/// Where a load is.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// Press these, then look again.
    Press(Vec<Button>),
    Waiting,
    Loaded,
    Failed(String),
}

/// What a try is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The encoder given to the tree.
    ToTree,
    /// The selection moved off *NYE Next* and back, then the fetch waited.
    Reopen,
    /// The encoder given to the list.
    ToList,
    /// The first row loaded; the deck watched.
    Loading,
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Phase::ToTree | Phase::Reopen => "the tree",
            Phase::ToList | Phase::Loading => "the track list",
        })
    }
}

#[derive(Debug, Clone)]
pub struct Load {
    pub deck: u8,
    pub track: TrackId,
    phase: Phase,
    tries: u32,
    /// Presses made in this try.
    moves: u32,
    /// Nothing is decided before this.
    until: Option<Instant>,
    /// When the load was pressed.
    pressed_at: Option<Instant>,
}

fn holding(s: &Snapshot, deck: u8) -> Option<&TrackId> {
    s.deck(deck).and_then(|d| d.track.as_ref())
}

impl Load {
    pub fn new(deck: u8, track: TrackId) -> Load {
        Load {
            deck,
            track,
            phase: Phase::ToTree,
            tries: 0,
            moves: 0,
            until: None,
            pressed_at: None,
        }
    }

    /// Press `buttons`, and decide nothing for `wait`.
    fn press(&mut self, now: Instant, buttons: Vec<Button>, wait: Duration) -> Step {
        self.moves += 1;
        self.until = Some(now + wait);
        Step::Press(buttons)
    }

    /// The next step at `now`, given what the deck reader shows and what the
    /// browser's memory says.
    pub fn step(&mut self, now: Instant, s: &Snapshot, b: Option<&Browse>) -> Step {
        if holding(s, self.deck) == Some(&self.track) {
            return Step::Loaded;
        }
        if let Some(t) = self.until {
            if now < t {
                return Step::Waiting;
            }
            self.until = None;
        }
        if self.phase == Phase::Loading {
            let at = self.pressed_at.unwrap_or(now);
            if now.duration_since(at) < SHOWS_WITHIN {
                return Step::Waiting;
            }
            if self.tries >= RETRIES {
                let held = holding(s, self.deck).map_or("nothing".into(), |t| t.to_string());
                return Step::Failed(format!(
                    "deck {} holds {held}, not {}, after {} tries",
                    self.deck,
                    self.track,
                    RETRIES + 1
                ));
            }
            self.tries += 1;
            self.moves = 0;
            self.pressed_at = None;
            self.phase = Phase::ToTree;
        }
        let Some(b) = b else {
            return Step::Failed("rekordbox's browser cannot be read".into());
        };
        let Some(pane) = b.pane else {
            return Step::Failed("no pane of rekordbox's browser holds the encoder".into());
        };
        if self.moves >= MOVES {
            return Step::Failed(format!(
                "the browser did not follow to {}: {pane} holds the encoder",
                self.phase
            ));
        }
        match (self.phase, pane) {
            // A back from the strip gives the encoder to the list, and one
            // from the list to the tree.
            (Phase::ToTree, Pane::List | Pane::Source) => {
                self.press(now, vec![Button::BrowseBack], SETTLES)
            }
            (Phase::ToTree, Pane::Tree) => {
                self.phase = Phase::Reopen;
                self.press(now, vec![Button::BrowseUp, Button::BrowseDown], FETCHES)
            }
            (Phase::Reopen, Pane::Tree) | (Phase::ToList, Pane::Tree) => {
                self.phase = Phase::ToList;
                self.press(now, vec![Button::BrowseForward], SETTLES)
            }
            (Phase::ToList, Pane::List) => {
                let mut p = vec![Button::BrowseUp; TO_TOP];
                p.push(Button::Load(self.deck));
                self.phase = Phase::Loading;
                self.pressed_at = Some(now);
                self.press(now, p, Duration::ZERO)
            }
            // The encoder went elsewhere than pressed for: back to the tree,
            // and the playlist selected again from there.
            (Phase::Reopen | Phase::ToList | Phase::Loading, _) => {
                self.phase = Phase::ToTree;
                self.press(now, vec![Button::BrowseBack], SETTLES)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

    fn holding(track: Option<&str>) -> Snapshot {
        Snapshot {
            decks: vec![Deck {
                number: 2,
                track: track.map(|t| TrackId(t.into())),
                bpm: 120.0,
                position_ms: 0.0,
                beat: Some(0.0),
                playing: false,
                looping: None,
                lamps: Lamps::default(),
            }],
            master: None,
            blind: None,
        }
    }

    /// rekordbox's browser as BlackWorld's probes found it move: back from
    /// the strip gives the list the encoder and from the list the tree;
    /// forward on a playlist gives it the list; up and down move the tree's
    /// selection, the playlist fetched again when the selection comes back
    /// to it; a load puts the list's first row on the deck — the stocked
    /// track once fetched, the stale one before.
    struct Browser {
        pane: Pane,
        row: i32,
        /// *NYE Next*'s row; the tree is placed when `row` is it.
        home: i32,
        fetched: bool,
        /// Whether the service ever shows the stocked track.
        shows: bool,
        loaded: Option<&'static str>,
        /// Presses that do nothing, as a browser that does not follow.
        deaf: bool,
        presses: Vec<Button>,
    }

    impl Browser {
        fn at(pane: Pane) -> Browser {
            Browser {
                pane,
                row: 5,
                home: 5,
                fetched: false,
                shows: true,
                loaded: Some("other"),
                deaf: false,
                presses: Vec::new(),
            }
        }

        fn read(&self) -> Browse {
            Browse {
                pane: Some(self.pane),
            }
        }

        fn press(&mut self, b: Button) {
            self.presses.push(b);
            if self.deaf {
                return;
            }
            let was = self.row;
            match (b, self.pane) {
                (Button::BrowseBack, Pane::Source) => self.pane = Pane::List,
                (Button::BrowseBack, Pane::List) => self.pane = Pane::Tree,
                (Button::BrowseForward, Pane::Tree) => self.pane = Pane::List,
                (Button::BrowseUp, Pane::Tree) => self.row -= 1,
                (Button::BrowseDown, Pane::Tree) => self.row += 1,
                (Button::Load(_), Pane::List) => {
                    let fresh = self.row == self.home && self.fetched && self.shows;
                    self.loaded = Some(if fresh { "want" } else { "stale" });
                }
                _ => {}
            }
            if self.row != was && self.row == self.home {
                self.fetched = true;
            }
        }
    }

    /// Run a load against `br` until it ends, a tick of 100 ms.
    fn run(l: &mut Load, br: &mut Browser) -> Step {
        let t0 = Instant::now();
        for i in 0..2000 {
            let now = t0 + Duration::from_millis(100 * i);
            match l.step(now, &holding(br.loaded), Some(&br.read())) {
                Step::Press(p) => p.into_iter().for_each(|b| br.press(b)),
                Step::Waiting => {}
                end => return end,
            }
        }
        panic!("the load never ended")
    }

    fn the_way(from: &[Button], deck: u8) -> Vec<Button> {
        let mut want = from.to_vec();
        want.extend([Button::BrowseUp, Button::BrowseDown, Button::BrowseForward]);
        want.extend([Button::BrowseUp; TO_TOP]);
        want.push(Button::Load(deck));
        want
    }

    /// **From the list, a load goes back to the tree, selects *NYE Next*
    /// again, comes forward and loads the first row**: what a load after the
    /// last one finds.
    #[test]
    fn a_load_from_the_list_reopens_the_playlist_and_loads() {
        let mut br = Browser::at(Pane::List);
        let mut l = Load::new(2, TrackId("want".into()));
        assert_eq!(run(&mut l, &mut br), Step::Loaded);
        assert_eq!(br.presses, the_way(&[Button::BrowseBack], 2));
    }

    /// **From the tree it starts there; from the source strip it comes back
    /// through the list.**
    #[test]
    fn a_load_finds_the_tree_from_every_pane() {
        let mut br = Browser::at(Pane::Tree);
        let mut l = Load::new(2, TrackId("want".into()));
        assert_eq!(run(&mut l, &mut br), Step::Loaded);
        assert_eq!(br.presses, the_way(&[], 2));
        let mut br = Browser::at(Pane::Source);
        let mut l = Load::new(2, TrackId("want".into()));
        assert_eq!(run(&mut l, &mut br), Step::Loaded);
        assert_eq!(
            br.presses,
            the_way(&[Button::BrowseBack, Button::BrowseBack], 2)
        );
    }

    /// **A load that puts the wrong track on the deck is tried again, twice,
    /// and then fails naming what the deck holds** — as when the service
    /// never shows the stocked track, or a hand has moved the tree off *NYE
    /// Next*.
    #[test]
    fn a_wrong_track_is_tried_again_then_failed() {
        for moved in [false, true] {
            let mut br = Browser::at(Pane::List);
            if moved {
                br.row = 8;
            } else {
                br.shows = false;
            }
            let mut l = Load::new(2, TrackId("want".into()));
            assert_eq!(
                run(&mut l, &mut br),
                Step::Failed("deck 2 holds stale, not want, after 3 tries".into())
            );
            let loads = br.presses.iter().filter(|b| **b == Button::Load(2));
            assert_eq!(loads.count(), 3);
        }
    }

    /// **A service slow to show the stocked track is caught by a later try**:
    /// the first load is stale, the second the track.
    #[test]
    fn a_slow_service_is_caught_by_the_next_try() {
        let mut br = Browser::at(Pane::List);
        br.shows = false;
        let mut l = Load::new(2, TrackId("want".into()));
        let t0 = Instant::now();
        let mut ended = None;
        for i in 0..2000 {
            let now = t0 + Duration::from_millis(100 * i);
            if br.loaded == Some("stale") {
                br.shows = true;
            }
            match l.step(now, &holding(br.loaded), Some(&br.read())) {
                Step::Press(p) => p.into_iter().for_each(|b| br.press(b)),
                Step::Waiting => {}
                end => {
                    ended = Some(end);
                    break;
                }
            }
        }
        assert_eq!(ended, Some(Step::Loaded));
        assert_eq!(
            br.presses.iter().filter(|b| **b == Button::Load(2)).count(),
            2
        );
    }

    /// **A browser that does not follow the presses is a failure naming
    /// where it stuck**, never a load of whatever the list holds.
    #[test]
    fn a_browser_that_does_not_follow_fails() {
        let mut br = Browser::at(Pane::List);
        br.deaf = true;
        let mut l = Load::new(2, TrackId("want".into()));
        assert_eq!(
            run(&mut l, &mut br),
            Step::Failed(
                "the browser did not follow to the tree: the track list holds the encoder".into()
            )
        );
        assert!(!br.presses.contains(&Button::Load(2)));
        assert_eq!(br.presses.len(), MOVES as usize);
    }

    /// **An encoder that leaves the tree while the playlist is fetched sends
    /// the load back to the tree**, the playlist selected again from there.
    #[test]
    fn an_encoder_taken_elsewhere_goes_back_to_the_tree() {
        let t0 = Instant::now();
        let mut l = Load::new(2, TrackId("want".into()));
        let s = holding(Some("other"));
        let at = |pane| Browse { pane: Some(pane) };
        assert_eq!(
            l.step(t0, &s, Some(&at(Pane::Tree))),
            Step::Press(vec![Button::BrowseUp, Button::BrowseDown])
        );
        assert_eq!(
            l.step(t0 + SETTLES, &s, Some(&at(Pane::List))),
            Step::Waiting
        );
        assert_eq!(
            l.step(t0 + FETCHES, &s, Some(&at(Pane::List))),
            Step::Press(vec![Button::BrowseBack])
        );
        assert_eq!(
            l.step(t0 + FETCHES + SETTLES, &s, Some(&at(Pane::Tree))),
            Step::Press(vec![Button::BrowseUp, Button::BrowseDown])
        );
    }

    /// **A browser that cannot be read, or whose panes none holds the
    /// encoder, fails the load at once; a deck already holding the track is
    /// loaded at once.**
    #[test]
    fn an_unread_browser_fails_and_a_held_track_is_loaded() {
        let t0 = Instant::now();
        let mut l = Load::new(2, TrackId("want".into()));
        assert_eq!(
            l.step(t0, &holding(Some("other")), None),
            Step::Failed("rekordbox's browser cannot be read".into())
        );
        assert_eq!(
            l.step(t0, &holding(Some("other")), Some(&Browse { pane: None })),
            Step::Failed("no pane of rekordbox's browser holds the encoder".into())
        );
        assert_eq!(l.step(t0, &holding(Some("want")), None), Step::Loaded);
    }
}
