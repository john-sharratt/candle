//! rekordbox's screen as hands (§6.4): each goal reached by the screen's
//! commands (`screen::drive`), which read the screen after they act — a
//! dialog closed by its harmless button, a source's icon clicked, a playlist
//! opened and read again from its service until the song shows, a row
//! clicked, Link's button pressed while off.

use super::goal::Goal;
use super::hands::Hands;
use crate::rekordbox::screen::drive::ui::Ui;
use crate::rekordbox::screen::drive::{Drive, Fault};

/// The screen's commands as hands.
pub struct ScreenHands<U: Ui> {
    pub drive: Drive<U>,
}

impl<U: Ui> Hands for ScreenHands<U> {
    fn name(&self) -> &'static str {
        "the screen"
    }

    fn achieve(&mut self, goal: &Goal) -> Result<(), Fault> {
        let d = &mut self.drive;
        match goal {
            Goal::NoDialog => d.dismiss().map(|_| ()),
            Goal::Source(s) => d.source(*s).map(|_| ()),
            Goal::Holds {
                source,
                playlist,
                song,
            } => {
                let artist = song.artists.first().map(String::as_str);
                d.open_playlist(*source, playlist)?;
                if d.shows_row(&song.title, artist)? {
                    return Ok(());
                }
                // A streaming list is fetched as it is opened: read again.
                d.refresh(*source, playlist)?;
                match d.shows_row(&song.title, artist)? {
                    true => Ok(()),
                    false => Err(Fault::NotFound(format!("\"{}\" on {playlist}", song.title))),
                }
            }
            Goal::Selected(song) => d
                .select(&song.title, song.artists.first().map(String::as_str))
                .map(|_| ()),
            Goal::LinkOn => d.link_on(),
        }
    }
}
