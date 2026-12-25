//! rekordbox's own search of a service, by its screen: with the item of the tree
//! it is searched from chosen — Spotify's root, TIDAL's `Search Tracks` — the
//! field at the right of the list's title searches
//! the service itself (`Search Tracks on Spotify`), where on a playlist it
//! searches that list alone (BlackWorld, 7.2.20, 2026-12-24). The keys do not
//! reach the field, and a list of results is no playlist they could open.

use super::browser::{headers_y, plain, Browser};
use super::ui::Ui;
use super::{root, Drive, Fault, NETWORK, OPEN_MS, SETTLE_MS};
use crate::next::Source;
use crate::rekordbox::screen::dialogs::main_of;

/// The item of `source`'s tree its search is under.
fn searched_from(source: Source) -> &'static str {
    match source {
        Source::Spotify => root(source),
        Source::Tidal => "Search Tracks",
    }
}

/// How far into that item's line it is clicked: on its name, left of its
/// account's two buttons.
const ROOT_IN: i32 = 40;
/// How far left of the window's right edge the field is clicked: its middle,
/// 1500 to 1760 of 1828. Its words do not say where it is: they may be none,
/// and long ones scroll up to the arrow at its left, which opens a menu.
const FIELD_FROM_RIGHT: i32 = 200;
/// How far into a row's title it is clicked.
const ROW_IN: i32 = 20;
/// The least two rows are apart.
const ROW_MIN: i32 = 12;

/// Where the open list's rows are, to click.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub x: i32,
    /// The first row under the headers and the last one read.
    pub first: i32,
    pub last: i32,
    /// From one row to the next.
    pub pitch: i32,
}

impl<U: Ui> Drive<U> {
    /// `words` searched for on `source` itself: its search chosen, the field's
    /// words replaced. The results are its list, when they come.
    pub fn search(&mut self, source: Source, words: &str) -> Result<(), Fault> {
        let from = searched_from(source);
        let named = |b: &Browser| {
            b.open()
                .is_some_and(|(open, _)| plain(&open) == plain(from))
        };
        let mut v = match self.ready() {
            Err(Fault::Dialog { title, .. }) if title != NETWORK => {
                self.dismiss()?;
                self.ready()?
            }
            v => v?,
        };
        // One search after another finds its own still open.
        if !(named(&Browser::of(&v.read)) && self.shows(&v, source)?) {
            if !named(&Browser::of(&self.source(source)?.read)) {
                let (_, l) = self.reveal(from)?;
                self.click((l.at.x + ROOT_IN, l.at.centre().1))?;
                self.ui.wait(OPEN_MS);
            }
            v = self.ready()?;
        }
        let b = Browser::of(&v.read);
        let y = b
            .title
            .as_ref()
            .filter(|_| named(&b))
            .map(|t| t.at.centre().1)
            .ok_or_else(|| Fault::NoEffect(format!("choosing \"{from}\"")))?;
        let main = main_of(&v.windows).ok_or_else(|| Fault::NotRunning("no window".into()))?;
        let x = main.at.x + main.at.w - FIELD_FROM_RIGHT;
        self.ui.enter(x, y, words).map_err(Fault::Ui)
    }

    /// Where the open list's rows are; one row alone has no next.
    pub fn grid(&mut self) -> Result<Grid, Fault> {
        let v = self.ready()?;
        let rows = Browser::of(&v.read).rows;
        let ys: Vec<i32> = rows.iter().map(|r| r.at.centre().1).collect();
        let (Some(r), Some(&last)) = (rows.first(), ys.last()) else {
            return Err(Fault::NotFound("a row of the open list".into()));
        };
        let apart = ys.windows(2).map(|w| w[1] - w[0]);
        let pitch = apart.filter(|d| *d >= ROW_MIN).min().unwrap_or(ROW_MIN);
        // The row selected is white on blue and may not be read: the first is
        // the last a pitch still finds under the headers.
        let top = headers_y(&v.read).map_or(ys[0], |h| h + pitch / 2);
        Ok(Grid {
            x: r.at.x + ROW_IN,
            first: ys[0] - (ys[0] - top - 1).max(0) / pitch * pitch,
            last,
            pitch,
        })
    }

    /// The row at `y` of `g` clicked.
    pub fn click_row(&mut self, g: &Grid, y: i32) -> Result<(), Fault> {
        self.click((g.x, y))?;
        self.ui.wait(SETTLE_MS);
        Ok(())
    }

    /// The list turned `notches`, up when positive.
    pub fn turn(&mut self, g: &Grid, notches: i32) -> Result<(), Fault> {
        let y = (g.first + g.last) / 2;
        self.ui.wheel(g.x, y, notches).map_err(Fault::Ui)?;
        self.ui.wait(SETTLE_MS);
        Ok(())
    }
}
