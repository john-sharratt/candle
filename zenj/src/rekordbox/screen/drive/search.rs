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
use crate::rekordbox::screen::ocr::{Read, Word};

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
/// Words this close in height are on one row.
const SAME_ROW: i32 = 5;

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

/// The first row to click, `read` being the first read and `head` the headers'
/// middle. The row selected is white on blue and may not be read, so it is the
/// last a pitch still finds whole under the headers: a list scrolled part of a
/// row shows a sliver of one at their edge, and a click there sorts the list by
/// the column.
fn first_row(read: i32, head: Option<i32>, pitch: i32) -> i32 {
    let top = head.map_or(read, |h| h + pitch * 3 / 4);
    read - (read - top - 1).max(0) / pitch * pitch
}

/// The clicks on `#` that sort by it: once from another column, twice when the
/// first leaves it falling.
const SORTS: u32 = 3;
/// How far left of `Preview` the `#` header lies, when it is not read itself.
const NUMBER_FROM_PREVIEW: i32 = 71;
/// The pairs of rows read that say how a list is sorted.
const TELLING: usize = 3;

/// Where the `#` header is, to click.
fn number_header(read: &Read) -> Option<(i32, i32)> {
    let columns = Browser::of(read).columns;
    let of = |name| columns.iter().find(|c| c.name == name).map(|c| c.x);
    let x = of("#").or_else(|| of("Preview").map(|x| x - NUMBER_FROM_PREVIEW))?;
    Some((x + 3, headers_y(read)?))
}

/// Whether the rows' numbers say the list is sorted by something else: in its
/// own order each is one over the last, but for one misread or not read.
fn sorted_otherwise(read: &Read) -> bool {
    let b = Browser::of(read);
    let (Some((x, _)), Some(head)) = (number_header(read), headers_y(read)) else {
        return false;
    };
    let number = |w: &Word| {
        let under = (x - 25..x + 40).contains(&w.at.x) && w.at.y > head;
        w.text.trim().parse().ok().filter(|_| under)
    };
    let words = read.lines.iter().flat_map(|l| &l.words);
    let mut numbers: Vec<(i32, i64)> = words
        .filter(|w| b.rows.iter().any(|r| (r.at.y - w.at.y).abs() <= SAME_ROW))
        .filter_map(|w| Some((w.at.y, number(w)?)))
        .collect();
    numbers.sort_unstable();
    let pairs = numbers.len().saturating_sub(1);
    let next = numbers.windows(2).filter(|p| p[1].1 - p[0].1 == 1).count();
    pairs >= TELLING && next * 2 < pairs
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
                // Newly opened, rekordbox shows TIDAL's tree folded up.
                if from != root(source) {
                    self.expand(root(source), from)?;
                }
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
        Ok(Grid {
            x: r.at.x + ROW_IN,
            first: first_row(ys[0], headers_y(&v.read), pitch),
            last,
            pitch,
        })
    }

    /// The open list put back in its own order when it is sorted by another
    /// column: memory gives its rows in their own, so a row counted to on the
    /// screen would be another song's.
    pub fn in_own_order(&mut self) -> Result<(), Fault> {
        for _ in 0..SORTS {
            let v = self.ready()?;
            let Some(at) = number_header(&v.read).filter(|_| sorted_otherwise(&v.read)) else {
                return Ok(());
            };
            tracing::warn!("the open list is sorted by another column: put back in its own order");
            self.click(at)?;
            self.ui.wait(SETTLE_MS);
        }
        Err(Fault::NoEffect("sorting the list by its numbers".into()))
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

#[cfg(test)]
mod tests {
    use super::super::browser::fixture::line;
    use super::*;

    /// A list with these numbers down its rows, the `#` header unread.
    fn list(numbers: &[&str]) -> Read {
        let mut lines = vec![line(&[
            ("Preview", 494, 720, 48),
            ("Artwork", 744, 720, 46),
            ("Track", 844, 720, 32),
            ("Title", 880, 720, 24),
            ("Artist", 1004, 720, 32),
        ])];
        for (i, n) in numbers.iter().enumerate() {
            let y = 739 + 19 * i as i32;
            lines.push(line(&[(n, 417, y, 20), ("Song", 842, y, 60)]));
        }
        Read { lines }
    }

    /// **A row unread at the top is clicked, a sliver of one is not**: with
    /// the headers at 724, their lower edge is at 734.
    #[test]
    fn a_sliver_under_the_headers_is_not_clicked() {
        assert_eq!(first_row(762, Some(724), 19), 743);
        assert_eq!(first_row(753, Some(724), 19), 753);
        assert_eq!(first_row(743, Some(724), 19), 743);
        assert_eq!(first_row(743, None, 19), 743);
    }

    /// **A list sorted by its titles is told from one in its own order**, one
    /// number misread or falling numbers included; too few say nothing.
    #[test]
    fn a_list_sorted_by_title_is_told() {
        // As read on BlackWorld, 2026-12-26.
        let by_title = ["402", "153", "116", "85", "387", "144"];
        assert!(sorted_otherwise(&list(&by_title)));
        assert!(sorted_otherwise(&list(&["9", "8", "7", "6"])));
        assert!(!sorted_otherwise(&list(&["142", "143", "144", "145"])));
        let misread = ["142", "143", "l44", "145", "146", "147"];
        assert!(!sorted_otherwise(&list(&misread)));
        assert!(!sorted_otherwise(&list(&["402", "153", "116"])));
        assert_eq!(number_header(&list(&by_title)), Some((426, 725)));
    }
}
