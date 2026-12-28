//! What the night looks like now, for the tools and the screens: published
//! whole by the brain each time it changes, read without a lock.

use serde::{Deserialize, Serialize};

use crate::deck::browser::Browser;
use crate::hands::Holder;
use crate::plan::Plan;

/// One deck as shown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeckView {
    pub number: u8,
    /// Whether a track is loaded; its title is empty when no library names
    /// it.
    pub loaded: bool,
    pub title: String,
    pub artist: String,
    /// The artwork's URL, as rekordbox's player shows it; empty when none.
    pub artwork: String,
    pub bpm: f32,
    pub beat: Option<f64>,
    pub bars_left: Option<f64>,
    /// Where it plays, in milliseconds of the track.
    pub position_ms: f64,
    /// The track's length, when a library knows it.
    pub length_ms: Option<u64>,
    /// Whether rekordbox's loop lamp is lit for it.
    pub loop_on: bool,
    /// The loop it plays, once heard round once.
    pub looping: Option<LoopView>,
    pub playing: bool,
    pub on_air: bool,
}

/// A loop as shown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LoopView {
    /// One time round, in milliseconds of the track.
    pub length_ms: f64,
    /// One time round in beats of the track's grid, when the track is known.
    pub beats: Option<f64>,
    /// How long it has looped.
    pub for_ms: f64,
}

/// The mix armed or under way, on the beats of the deck it leaves.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct MixView {
    pub from: u8,
    pub to: u8,
    pub start: f64,
    pub end: f64,
    pub style: &'static str,
}

impl MixView {
    pub fn of(p: &Plan) -> MixView {
        MixView {
            from: p.from_deck,
            to: p.to_deck,
            start: p.start,
            end: p.end,
            style: p.style.name(),
        }
    }
}

/// The next track as shown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NextView {
    pub title: String,
    pub artist: String,
    pub why: String,
    pub requested_by: Option<String>,
    /// How it will be mixed, once planned.
    pub style: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Live {
    pub holder: Holder,
    /// While the decks are lent to a person, the seconds until ZenJ has them
    /// back if nobody touches them.
    pub back_in_s: Option<u64>,
    /// Whether they are lent, and go back by themselves.
    pub lent: bool,
    pub decks: Vec<DeckView>,
    pub next: Option<NextView>,
    /// The mix armed or under way.
    pub mix: Option<MixView>,
    /// The requests waiting: `who: artist — title`.
    pub requests: Vec<String>,
    /// Why the next is late, while ZenJ recovers from it (§7.3).
    pub late: Option<String>,
    /// The last fault, while it stands.
    pub fault: Option<String>,
    /// Why the deck reader cannot see, when it cannot.
    pub blind: Option<String>,
    pub target_energy: f32,
    pub landing: f32,
    /// Seconds to midnight, negative after it.
    pub to_midnight_s: i64,
    /// The line for the screens, newest: a choice's reason, a dedication.
    pub banner: Option<String>,
    /// Whether music is playing.
    pub live: bool,
    /// Whether rekordbox is running, as keep's guard is told
    /// (`http::keep_status`); it reserves nothing.
    pub rekordbox: bool,
    /// rekordbox's browser as its memory shows it: the open playlist, its
    /// rows and the selected one; none while unread.
    pub browser: Option<Browser>,
}
