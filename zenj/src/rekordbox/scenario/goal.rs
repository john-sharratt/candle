//! What a scenario needs rekordbox to be: each goal a state, not a gesture —
//! "Spotify is the source", not "click the green icon" — so it can be judged
//! from memory (`eyes`) and reached by whichever hands can (`hands`).

use std::fmt;

use crate::next::Source;

/// A song as a goal names it: what a row must be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Song {
    pub title: String,
    pub artists: Vec<String>,
}

/// A state of rekordbox a scenario needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Goal {
    /// No dialog in front.
    NoDialog,
    /// The browser on the source.
    Source(Source),
    /// The source's `playlist` open, holding `song` — fetched afresh from
    /// the service until it does.
    Holds {
        source: Source,
        playlist: String,
        song: Song,
    },
    /// `song`'s row selected in the open list.
    Selected(Song),
    /// Ableton Link on.
    LinkOn,
}

impl fmt::Display for Goal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Goal::NoDialog => f.write_str("no dialog in front"),
            Goal::Source(s) => write!(f, "the browser on {s:?}"),
            Goal::Holds { playlist, song, .. } => {
                write!(f, "{playlist} open, holding {}", song.title)
            }
            Goal::Selected(s) => write!(f, "{} selected", s.title),
            Goal::LinkOn => f.write_str("Link on"),
        }
    }
}
