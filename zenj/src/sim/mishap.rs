//! What goes wrong on a real night, made to happen to the simulated
//! rekordbox at a given time (`docs/zenj_simulation.md` §6): a MIDI message
//! lost, a dialog over the browser, a person's hands on the decks, the
//! service losing the stocked playlist. ZenJ recovers from some, and the
//! night is clean; the judge catches the rest.

use chrono::{DateTime, Local};

use super::rekordbox::Rekordbox;
use crate::music::{Profile, TrackId};
use crate::next::NAME;

/// One thing that goes wrong.
#[derive(Debug, Clone, PartialEq)]
pub enum Mishap {
    /// The next load pressed is lost on its way to rekordbox.
    LostLoad,
    /// The next track a load is pressed for will not load, however often.
    Unloadable,
    /// The next track stocked in *NYE Next* is never listed there by the
    /// service: it cannot be found to load.
    Unlisted,
    /// The next track to be loaded is one the service does not have: its
    /// search comes back without it, however often.
    Absent,
    /// Spotify gives no song for this many minutes.
    Withheld(u32),
    /// A dialog opens over the browser: nothing loads until one is closed.
    Dialog,
    /// The tempo fader on air knocked to `0..=1`, its sync dropped.
    KnockTempo(f32),
    /// The fader on air pulled down.
    FaderDown,
    /// The deck on air stopped.
    Stop,
    /// The deck on air put a second before its track's end.
    ToTheEnd,
    /// Sync dropped on every deck.
    SyncOff,
    /// *NYE Next* emptied by the service.
    LostPlaylist,
    /// A person starts a track on deck 3, its fader up, unsynced and a
    /// quarter beat off.
    ByHand(TrackId),
    /// Automix pressed.
    Automix,
    /// rekordbox goes, as when it crashes, and is open again this many seconds
    /// later: its decks empty, no playlist open.
    Gone(u32),
    /// The decks as a person may leave them to open on: this track waiting at
    /// its start on deck 2, every other deck empty.
    Cued(TrackId),
    /// The next load, pressed however often, puts this track on the deck in
    /// place of the one meant.
    Mislaid(TrackId),
    /// A person drags this track of their own onto this deck, whatever is on
    /// it: one ZenJ's library need not hold.
    Dragged(u8, Box<Profile>),
    /// The same, of a stream rekordbox has no analysis of to name it by.
    Unnamed(u8, Box<Profile>),
}

/// A mishap, and when it happens.
#[derive(Debug, Clone, PartialEq)]
pub struct Befalls {
    pub at: DateTime<Local>,
    pub what: Mishap,
}

/// The deck heard loudest, 1-based.
fn on_air(rb: &Rekordbox) -> Option<u8> {
    (1..=rb.decks.len() as u8)
        .filter(|&n| rb.heard(n))
        .max_by(|&a, &b| rb.level(a).total_cmp(&rb.level(b)))
}

impl Mishap {
    pub fn befall(&self, rb: &mut Rekordbox) {
        let air = on_air(rb).map(|n| usize::from(n) - 1);
        match self {
            Mishap::LostLoad => rb.lose_loads += 1,
            Mishap::Unloadable => rb.break_next = true,
            Mishap::Unlisted => rb.unlist_next = true,
            Mishap::Absent => rb.lack_next = true,
            Mishap::Withheld(minutes) => rb.withheld_ms = f64::from(*minutes) * 60_000.0,
            Mishap::Dialog => rb.dialog = true,
            Mishap::KnockTempo(at) => {
                if let Some(i) = air {
                    rb.decks[i].sync = false;
                    rb.decks[i].tempo_fader(*at);
                }
            }
            Mishap::FaderDown => {
                if let Some(i) = air {
                    rb.decks[i].fader = 0.0;
                }
            }
            Mishap::Stop => {
                if let Some(i) = air {
                    rb.decks[i].playing = false;
                }
            }
            Mishap::ToTheEnd => {
                if let Some(i) = air {
                    rb.decks[i].looping = None;
                    rb.decks[i].position_ms = rb.decks[i].duration_ms - 1_000.0;
                }
            }
            Mishap::SyncOff => rb.decks.iter_mut().for_each(|d| d.sync = false),
            Mishap::LostPlaylist => {
                rb.playlists.insert(NAME.into(), Vec::new());
            }
            Mishap::ByHand(track) => {
                if rb.load(3, track) {
                    let d = &mut rb.decks[2];
                    d.position_ms += d.grid.ms_per_beat() / 4.0;
                    d.fader = 1.0;
                    d.playing = true;
                }
            }
            Mishap::Automix => rb.automix = true,
            Mishap::Gone(seconds) => rb.go(f64::from(*seconds) * 1_000.0),
            Mishap::Cued(track) => {
                rb.go(0.0);
                rb.load(2, track);
            }
            Mishap::Mislaid(track) => rb.mislaid = Some((None, track.clone())),
            Mishap::Dragged(deck, track) | Mishap::Unnamed(deck, track) => {
                if matches!(self, Mishap::Unnamed(..)) {
                    rb.unnamed.insert(track.id.clone());
                }
                rb.library.insert(track.id.clone(), (**track).clone());
                rb.load(*deck, &track.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    #[test]
    fn mishaps_befall_the_deck_on_air() {
        let mut rb = Rekordbox::new([club("a", 120.0, "8A", 0.5), club("b", 126.0, "9A", 0.5)]);
        rb.load(2, &TrackId("a".into()));
        rb.decks[1].playing = true;
        rb.decks[1].fader = 1.0;
        rb.decks[1].sync = true;
        Mishap::KnockTempo(1.0).befall(&mut rb);
        assert_eq!((rb.decks[1].bpm, rb.decks[1].sync), (132.0, false));
        Mishap::FaderDown.befall(&mut rb);
        assert!(!rb.heard(2));
        Mishap::ByHand(TrackId("b".into())).befall(&mut rb);
        let d = &rb.decks[2];
        assert_eq!((d.playing, d.fader, d.bpm), (true, 1.0, 126.0));
        assert!((d.beat() - 0.25).abs() < 1e-9);
        Mishap::ToTheEnd.befall(&mut rb);
        let d = &rb.decks[2];
        assert_eq!(d.position_ms, d.duration_ms - 1_000.0);
        Mishap::Stop.befall(&mut rb);
        assert!(!rb.decks[2].playing, "deck 3 was on air");
        Mishap::LostLoad.befall(&mut rb);
        Mishap::Dialog.befall(&mut rb);
        Mishap::LostPlaylist.befall(&mut rb);
        Mishap::Automix.befall(&mut rb);
        Mishap::Unloadable.befall(&mut rb);
        Mishap::Unlisted.befall(&mut rb);
        Mishap::Absent.befall(&mut rb);
        assert_eq!(
            (
                rb.lose_loads,
                rb.dialog,
                rb.automix,
                rb.break_next,
                rb.unlist_next,
                rb.lack_next
            ),
            (1, true, true, true, true, true)
        );
        assert_eq!(rb.playlists[NAME], Vec::<TrackId>::new());
        Mishap::Withheld(2).befall(&mut rb);
        assert_eq!(rb.withheld_ms, 120_000.0);
        Mishap::Dragged(1, Box::new(club("c", 99.0, "8A", 0.5))).befall(&mut rb);
        assert_eq!(rb.decks[0].track, Some(TrackId("c".into())));
        assert_eq!(rb.snapshot().decks[0].track, Some(TrackId("c".into())));
        Mishap::Unnamed(1, Box::new(club("d", 99.0, "8A", 0.5))).befall(&mut rb);
        let s = rb.snapshot();
        assert_eq!((s.decks[0].loaded, &s.decks[0].track), (true, &None));
        Mishap::Gone(2).befall(&mut rb);
        assert_eq!(
            rb.snapshot().blind.as_deref(),
            Some("rekordbox is not running")
        );
        rb.advance(2_000.0);
        let s = rb.snapshot();
        assert_eq!(s.blind, None);
        assert!(s.decks.iter().all(|d| !d.loaded && !d.playing));
    }
}
