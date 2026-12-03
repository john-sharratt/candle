//! Whether a goal holds, as rekordbox's memory says (`deck::browser`): the
//! judge every pair of hands is checked by. A goal memory cannot judge yet
//! is `None` — unknown, so the hands' own check stands — never a guess.

use std::sync::Arc;

use arc_swap::ArcSwap;

use super::goal::{Goal, Song};
use crate::deck::browser::{Browser, Row};
use crate::library::matching::same_song;

/// What judges whether a goal holds.
pub trait Eyes {
    /// Whether `goal` holds now; none when these eyes cannot tell.
    fn met(&self, goal: &Goal) -> Option<bool>;
}

/// Eyes that see nothing: every goal unknown, the hands' checks alone.
pub struct Blind;

impl Eyes for Blind {
    fn met(&self, _: &Goal) -> Option<bool> {
        None
    }
}

/// Whether `row` is `song`.
fn is(row: &Row, song: &Song) -> bool {
    same_song(&row.title, &row.artist, &song.title, &song.artists)
}

/// Whether `goal` holds in the browser `b`, as far as it can tell.
pub fn judge(b: &Browser, goal: &Goal) -> Option<bool> {
    match goal {
        Goal::Holds { playlist, song, .. } => {
            Some(b.playlist == *playlist && b.rows.iter().any(|r| is(r, song)))
        }
        Goal::Selected(song) => Some(b.selected_row().is_some_and(|r| is(r, song))),
        Goal::NoDialog | Goal::Source(_) | Goal::LinkOn => None,
    }
}

/// rekordbox's memory, as the browser's reader last published it.
pub struct Memory {
    pub browser: Arc<ArcSwap<Option<Browser>>>,
}

impl Eyes for Memory {
    fn met(&self, goal: &Goal) -> Option<bool> {
        judge(self.browser.load().as_ref().as_ref()?, goal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(title: &str, artist: &str) -> Song {
        Song {
            title: title.into(),
            artists: vec![artist.into()],
        }
    }

    fn browser(selected: Option<usize>) -> Browser {
        let row = |t: &str, a: &str| Row {
            title: t.into(),
            artist: a.into(),
            path: String::new(),
        };
        Browser {
            playlist: "NYE Next".into(),
            rows: vec![row("The Pact", "Anyma")],
            selected,
        }
    }

    /// **The browser judges what it holds and what is selected**, and says
    /// nothing of what it does not know.
    #[test]
    fn the_browser_judges_what_it_knows() {
        let pact = song("The Pact", "Anyma");
        let holds = |p: &str, s: &Song| Goal::Holds {
            source: crate::next::Source::Spotify,
            playlist: p.into(),
            song: s.clone(),
        };
        let b = browser(Some(0));
        assert_eq!(judge(&b, &holds("NYE Next", &pact)), Some(true));
        assert_eq!(judge(&b, &holds("NYE 2027", &pact)), Some(false));
        assert_eq!(
            judge(&b, &holds("NYE Next", &song("Odyssey", "Alfa Romero"))),
            Some(false)
        );
        assert_eq!(judge(&b, &Goal::Selected(pact.clone())), Some(true));
        assert_eq!(judge(&browser(None), &Goal::Selected(pact)), Some(false));
        assert_eq!(judge(&b, &Goal::LinkOn), None);
        let unread = Memory {
            browser: Arc::new(ArcSwap::from_pointee(None)),
        };
        assert_eq!(unread.met(&Goal::NoDialog), None);
    }
}
