//! rekordbox's own search of a service, by its screen: with a source's root
//! chosen in the tree, the field at the right of the list's title searches
//! the service itself (`Search Tracks on Spotify`), where on a playlist it
//! searches that list alone (BlackWorld, 7.2.20, 2026-12-24). The keys do not
//! reach the field, and a list of results is no playlist they could open.

use super::browser::{plain, Browser};
use super::ui::Ui;
use super::{root, Drive, Fault, OPEN_MS, SETTLE_MS};
use crate::next::Source;
use crate::rekordbox::screen::dialogs::main_of;

/// How far into a root's line it is clicked: on its name, left of its
/// account's two buttons.
const ROOT_IN: i32 = 40;
/// How far into the field's words it is clicked.
const FIELD_IN: i32 = 20;
/// How far left of the window's right edge the field is clicked when it
/// holds no words to read: clicked into and left empty, it shows none.
const FIELD_FROM_RIGHT: i32 = 180;
/// How near the title's height the field's words are.
const LEVEL: i32 = 8;
/// The letters the field's words have at least: what its icons are read as
/// has fewer.
const FIELD_LETTERS: usize = 4;
/// The least two rows are apart.
const ROW_MIN: i32 = 12;

/// Where the open list's rows are, to click.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub x: i32,
    /// The first and the last row read.
    pub first: i32,
    pub last: i32,
    /// From one row to the next.
    pub pitch: i32,
}

impl<U: Ui> Drive<U> {
    /// `words` searched for on `source` itself: its root chosen, the field's
    /// words replaced. The results are its list, when they come.
    pub fn search(&mut self, source: Source, words: &str) -> Result<(), Fault> {
        self.dismiss()?;
        let named = |b: &Browser| {
            b.title
                .as_ref()
                .is_some_and(|t| plain(&t.text) == plain(root(source)))
        };
        if !named(&Browser::of(&self.source(source)?.read)) {
            let (_, l) = self.reveal(root(source))?;
            self.click((l.at.x + ROOT_IN, l.at.centre().1))?;
            self.ui.wait(OPEN_MS);
        }
        let v = self.ready()?;
        let b = Browser::of(&v.read);
        let title = b
            .title
            .as_ref()
            .filter(|_| named(&b))
            .ok_or_else(|| Fault::NoEffect(format!("choosing {}'s root", root(source))))?;
        let field = v
            .read
            .lines
            .iter()
            .filter(|l| (l.at.y - title.at.y).abs() <= LEVEL && l.at.x > title.at.x + title.at.w)
            .filter(|l| l.text.chars().filter(|c| c.is_alphabetic()).count() >= FIELD_LETTERS)
            .map(|l| l.at.x + FIELD_IN)
            .max();
        let right = main_of(&v.windows).map_or(0, |w| w.at.x + w.at.w);
        let x = field.unwrap_or(right - FIELD_FROM_RIGHT);
        let y = title.at.centre().1;
        self.ui.enter(x, y, words).map_err(Fault::Ui)
    }

    /// Where the open list's rows are; one row alone has no next.
    pub fn grid(&mut self) -> Result<Grid, Fault> {
        let rows = Browser::of(&self.ready()?.read).rows;
        let ys: Vec<i32> = rows.iter().map(|r| r.at.centre().1).collect();
        let (Some(r), Some(&last)) = (rows.first(), ys.last()) else {
            return Err(Fault::NotFound("a row of the open list".into()));
        };
        let apart = ys.windows(2).map(|w| w[1] - w[0]);
        Ok(Grid {
            x: r.at.x + FIELD_IN,
            first: ys[0],
            last,
            pitch: apart.filter(|d| *d >= ROW_MIN).min().unwrap_or(ROW_MIN),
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
