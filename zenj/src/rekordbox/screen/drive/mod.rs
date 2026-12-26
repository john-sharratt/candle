//! rekordbox driven through its screen by higher commands (§6.4), for the
//! setup and the recovery MIDI and memory cannot do: a source chosen, a
//! playlist opened, a list refreshed, a track's row selected, Link switched
//! on, a dialog read and closed. Each command reads the screen after it acts
//! and is satisfied only by what it sees; an action that did not take is
//! tried once more; what cannot be done is a [`Fault`] that names what was
//! missing — never a click on a guess. A dialog is closed by its cross, by
//! Escape or by a button that cancels or confirms, one whose harmless-looking
//! way out is a wrong answer is answered, and `Exit` is never pressed.
//!
//! | Module | Concern |
//! |---|---|
//! | [`browser`] | the tree, the open list's title and its rows, from one reading |
//! | [`search`] | a service searched by its own field, and the results' rows clicked |
//! | [`strip`] | the source icons' column, from the picture |
//! | [`lit`] | whether a label is drawn lit |
//! | [`menu`] | the menu bar, and a row added to a playlist by it |
//! | [`ui`] | the screen the commands read and work |
//! | [`yielding`] | a screen no longer worked once a person has the decks |
//!
//! They are one pair of hands of rekordbox's scenarios
//! (`rekordbox::scenario::screen_hands`).

pub mod browser;
pub mod lit;
pub mod menu;
pub mod search;
pub mod strip;
pub mod ui;
pub mod yielding;

#[cfg(test)]
pub mod fake;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use serde::Serialize;

use self::browser::{plain, Browser, Row};
use self::lit::lit;
use self::strip::strip;
use self::ui::{Ui, View};
use super::dialogs::{dialogs, main_of, Shown};
use super::input::Key;
use super::ocr::{Line, Read};
use super::pixels::Rect;
use crate::next::Source;

/// How long rekordbox is given to act on a click, in milliseconds.
const SETTLE_MS: u64 = 400;
/// How long a playlist is given to open.
const OPEN_MS: u64 = 900;
/// How long rekordbox is given to start, and how often it is looked at then.
const START_MS: u64 = 40_000;
const START_LOOK_MS: u64 = 1_000;
/// How many times the tree is scrolled looking for a name.
const SCROLLS: u32 = 10;
/// Notches turned each scroll.
const NOTCHES: i32 = 3;
/// The words of a dialog's buttons that close it without harm.
const SAFE: [&str; 7] = ["OK", "Close", "Cancel", "Later", "Not now", "Skip", "No"];
/// Dialogs whose harmless-looking way out is a wrong answer, by words of
/// theirs, and the button that answers them: `No` to the STEMS data switches
/// stems off, which a person at the decks may want, and leaving the analysis
/// settings leaves a stream unanalysed.
const ANSWERS: [(&str, &str); 2] = [
    ("No data for STEMS Engine", "Yes"),
    ("Analysis Setting", "OK"),
];
/// What a line of a dialog that shows rekordbox at work begins with: it goes
/// when it is done, so it is waited out, since its button cancels the work.
/// One with its progress on it (`67%`) is at work whatever it says.
const BUSY: [&str; 3] = ["Downloading", "Preparing", "Loading"];
/// How long one is waited out, between looks and in all: within what a
/// caller waits for an answer. What is left goes on by itself.
const BUSY_LOOK_MS: u64 = 1000;
const BUSY_MS: u64 = 15_000;
/// The button that quits rekordbox, never pressed; a dialog with it and no
/// safe one is not closed either, since its cross may quit too.
const QUITS: &str = "Exit";
/// The dialog that says a service answered nothing: its network, or its limit.
pub const NETWORK: &str = "Network Error";
/// The most dialogs closed at once: rekordbox opens with four.
const DIALOGS: usize = 8;
/// How far apart in height two words may be and lie on one line.
const ROW_HEIGHT: i32 = 6;
/// How far down the window, as a share of its height, the tree is turned at.
const TREE_DOWN: f32 = 0.8;
/// The share of the window's height the top bar lies in.
const TOP_BAR: f32 = 0.12;

/// Why a command could not be done.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum Fault {
    /// rekordbox is not running, or shows no window.
    NotRunning(String),
    /// rekordbox is still starting: its main window titled thus.
    Starting(String),
    /// A dialog is in front: its title and what it says.
    Dialog { title: String, text: Vec<String> },
    /// What was looked for and not found.
    NotFound(String),
    /// rekordbox is not signed in to the service.
    SignedOut(String),
    /// What was done and did not take, twice.
    NoEffect(String),
    /// What is not done, and why: a deck on air is never loaded, a track its
    /// service refuses is not asked for again.
    Refused(String),
    /// What was done and is not ready in time: a track loaded and not
    /// analysed.
    Unready(String),
    /// The screen could not be read or worked.
    Ui(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fault::NotRunning(why) => write!(f, "rekordbox is not running: {why}"),
            Fault::Starting(title) => write!(f, "rekordbox is still starting ({title})"),
            Fault::Dialog { title, text } => {
                write!(
                    f,
                    "rekordbox shows a dialog \"{title}\": {}",
                    text.join(" / ")
                )
            }
            Fault::NotFound(what) => write!(f, "{what} is not on rekordbox's screen"),
            Fault::SignedOut(service) => write!(f, "rekordbox is not signed in to {service}"),
            Fault::NoEffect(what) => write!(f, "{what} did not take, twice"),
            Fault::Refused(why) => write!(f, "refused: {why}"),
            Fault::Unready(what) => write!(f, "not ready: {what}"),
            Fault::Ui(why) => write!(f, "rekordbox's screen could not be worked: {why}"),
        }
    }
}

/// The name a source's root reads as in the tree.
pub fn root(source: Source) -> &'static str {
    match source {
        Source::Spotify => "Spotify",
        Source::Tidal => "Tidal",
    }
}

/// The folders from a tree source's root down to its playlists. Spotify's
/// browser is no tree: its playlists lie under its Your Library tab.
fn folders(source: Source) -> &'static [&'static str] {
    match source {
        Source::Spotify => &[],
        Source::Tidal => &["Tidal", "My Collection", "Playlists"],
    }
}

/// Spotify's tabs, left to right, across the top of its browser in place of
/// a root (BlackWorld, 2026-12-03).
const TABS: [&str; 3] = ["Your Library", "Made to DJ", "Recents"];
/// The tab Spotify's playlists lie under.
const LIBRARY: usize = 0;
/// A tab to leave the library by, so it is fetched afresh coming back.
const AWAY: usize = 1;
/// How far into a tab's label it is clicked.
const TAB_IN: i32 = 20;

/// Where Spotify's tab `tab` is to click, when its tabs show: at least two of
/// them read at one height — the selected one is drawn white on blue and a
/// reading may have no word of it — and the one wanted placed by their
/// pitch when it is not read itself.
fn spotify_tab(b: &Browser, tab: usize) -> Option<(i32, i32)> {
    let read: Vec<(usize, &Line)> = TABS
        .iter()
        .enumerate()
        .filter_map(|(i, t)| Some((i, b.item(t)?)))
        .collect();
    let [(i, a), (j, c), ..] = read.as_slice() else {
        return None;
    };
    if (a.at.y - c.at.y).abs() > ROW_HEIGHT {
        return None;
    }
    let pitch = (c.at.x - a.at.x) / (*j as i32 - *i as i32);
    let left = a.at.x + (tab as i32 - *i as i32) * pitch;
    Some((left + TAB_IN, a.at.y + a.at.h / 2))
}

/// The lines read inside `r`, top to bottom.
fn text_in(view: &View, r: Rect) -> Vec<String> {
    view.read
        .lines
        .iter()
        .filter(|l| {
            l.at.x >= r.x
                && l.at.y >= r.y
                && l.at.x + l.at.w <= r.x + r.w
                && l.at.y + l.at.h <= r.y + r.h
        })
        .map(|l| l.text.clone())
        .collect()
}

/// Dialog `d` of `v` as a fault: its title and its words.
fn said(v: &View, d: &Shown) -> Fault {
    Fault::Dialog {
        title: d.title.clone(),
        text: text_in(v, d.at),
    }
}

/// Where dialog `d` of `v` has a button of one of `words`. A button is a line
/// of its own, its words those asked for exactly: "No" is not found inside
/// another word. An O is read as a nought at times (`0K`, BlackWorld,
/// 2026-12-23), so the two are one.
fn button(v: &View, d: &Shown, words: &[&str]) -> Option<(i32, i32)> {
    let word = |s: &str| plain(s).replace('0', "o");
    v.read
        .lines
        .iter()
        .filter(|l| inside(d.at, l.at))
        .find(|l| words.iter().any(|w| word(w) == word(&l.text)))
        .map(|l| l.at.centre())
}

/// Whether dialog `d` of `v` has `words` in its title or on it.
fn holds(v: &View, d: &Shown, words: &str) -> bool {
    std::iter::once(&d.title)
        .chain(&text_in(v, d.at))
        .any(|t| plain(t).contains(&plain(words)))
}

/// Whether dialog `d` of `v` shows rekordbox at work: a line that begins with
/// one of [`BUSY`] or is a percentage alone. One further into a line says
/// something else: rekordbox's preferences have "Reset the MUTE/SOLO state
/// while loading" on them.
fn works(v: &View, d: &Shown) -> bool {
    let busy = |t: &String| BUSY.iter().any(|w| plain(t).starts_with(&plain(w)));
    let progress = |t: &String| {
        let n = t.trim().strip_suffix('%').map(str::trim);
        n.is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
    };
    busy(&d.title) || text_in(v, d.at).iter().any(|t| busy(t) || progress(t))
}

/// The button that answers dialog `d` of `v`, if it is one of [`ANSWERS`].
fn answer(v: &View, d: &Shown) -> Option<&'static str> {
    ANSWERS
        .iter()
        .find(|(words, _)| holds(v, d, words))
        .map(|(_, with)| *with)
}

/// Whether `r` begins inside `of`.
fn inside(of: Rect, r: Rect) -> bool {
    r.x >= of.x && r.y >= of.y && r.x < of.x + of.w && r.y < of.y + of.h
}

/// The middle of a line, to click.
fn centre(l: &Line) -> (i32, i32) {
    l.at.centre()
}

/// The commands, on screen `U`, with what has been learned of its layout.
pub struct Drive<U: Ui> {
    pub ui: U,
    /// Where each source's icon was found, so it is clicked first next time.
    icons: Icons,
}

/// Where each source's icon was found, for every piece of work after.
pub type Icons = Arc<Mutex<HashMap<Source, (i32, i32)>>>;

/// How far an icon may stand from where it was found and be the same one.
const ICON_NEAR: i32 = 4;

/// Why the screen could not be looked at, as a fault.
fn unseen(e: String) -> Fault {
    match e.contains("not running") || e.contains("no window") {
        true => Fault::NotRunning(e),
        false => Fault::Ui(e),
    }
}

impl<U: Ui> Drive<U> {
    pub fn new(ui: U) -> Drive<U> {
        Drive::knowing(ui, Icons::default())
    }

    /// The commands on `ui`, the sources' icons where `icons` has them.
    pub fn knowing(ui: U, icons: Icons) -> Drive<U> {
        Drive { ui, icons }
    }

    fn known(&self) -> MutexGuard<'_, HashMap<Source, (i32, i32)>> {
        self.icons.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn view(&mut self) -> Result<View, Fault> {
        self.ui.look().map_err(unseen)
    }

    /// The screen's windows, no word read (`Ui::glance`).
    fn glance(&mut self) -> Result<View, Fault> {
        self.ui.glance().map_err(unseen)
    }

    fn click(&mut self, (x, y): (i32, i32)) -> Result<(), Fault> {
        self.ui.click(x, y).map_err(Fault::Ui)
    }

    /// The screen, with rekordbox started and no dialog in front.
    pub fn ready(&mut self) -> Result<View, Fault> {
        let v = self.view()?;
        let main = main_of(&v.windows).ok_or_else(|| Fault::NotRunning("no window".into()))?;
        if main.title != "rekordbox" {
            return Err(Fault::Starting(main.title.clone()));
        }
        if let Some(d) = dialogs(&v.windows).first() {
            return Err(Fault::Dialog {
                title: d.title.clone(),
                text: text_in(&v, d.at),
            });
        }
        Ok(v)
    }

    /// rekordbox started: waited for while it has no window yet, or only its
    /// welcome. What stands in front of it then is the next look's to say.
    pub fn started(&mut self) -> Result<(), Fault> {
        for _ in 0..START_MS / START_LOOK_MS {
            match self.ready() {
                Err(Fault::Starting(_) | Fault::NotRunning(_) | Fault::Ui(_)) => {
                    self.ui.wait(START_LOOK_MS);
                }
                _ => return Ok(()),
            }
        }
        match self.ready() {
            Ok(_) | Err(Fault::Dialog { .. }) => Ok(()),
            Err(f) => Err(f),
        }
    }

    /// Whether dialog `d` has gone, once rekordbox has had time to act.
    fn gone(&mut self, d: &Shown) -> Result<bool, Fault> {
        self.ui.wait(SETTLE_MS);
        let v = self.view()?;
        Ok(!dialogs(&v.windows).into_iter().any(|x| x == d))
    }

    /// `work` done, and once more when a dialog came up in it: rekordbox
    /// reading a service again shows one of its own accord, which is waited
    /// out ([`Drive::dismiss`]). One that says the service gives nothing is a
    /// refusal, and nothing is asked again.
    pub fn past_dialogs<T>(
        &mut self,
        mut work: impl FnMut(&mut Self) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        match work(self) {
            Err(Fault::Dialog { title, .. }) if title == NETWORK => {
                self.dismiss()?;
                Err(Fault::Refused(NETWORK.into()))
            }
            Err(Fault::Dialog { .. }) => {
                self.dismiss()?;
                work(self)
            }
            came => came,
        }
    }

    /// Every dialog in front closed; their titles. A modal one holds the
    /// others up — their crosses do nothing, and Escape meant for one of them
    /// is the modal one's — so those of [`ANSWERS`] are answered before any
    /// other is touched, and of the rest each is tried until one goes. None
    /// that goes is a fault, the frontmost's.
    pub fn dismiss(&mut self) -> Result<Vec<String>, Fault> {
        let mut closed = Vec::new();
        for _ in 0..DIALOGS {
            let v = self.idle()?;
            let up: Vec<Shown> = dialogs(&v.windows).into_iter().cloned().collect();
            if up.is_empty() {
                return Ok(closed);
            }
            if let Some((d, with)) = up.iter().find_map(|d| Some((d, answer(&v, d)?))) {
                self.answer_with(&v, d, with)?;
                closed.push(d.title.clone());
                continue;
            }
            let mut stays = None;
            let mut went = None;
            for d in &up {
                match self.shut(&v, d) {
                    Ok(()) => {
                        went = Some(d.title.clone());
                        break;
                    }
                    Err(f) => stays = stays.or(Some(f)),
                }
            }
            match (went, stays) {
                (Some(title), _) => closed.push(title),
                (None, Some(f)) => return Err(f),
                (None, None) => break,
            }
        }
        Err(Fault::NoEffect("closing rekordbox's dialogs".into()))
    }

    /// The screen with no dialog showing rekordbox at work ([`BUSY`]), each
    /// waited out; one still up after [`BUSY_MS`] is said.
    fn idle(&mut self) -> Result<View, Fault> {
        let mut waited = 0;
        loop {
            let v = self.view()?;
            let at_work = dialogs(&v.windows)
                .into_iter()
                .find(|d| works(&v, d))
                .map(|d| text_in(&v, d.at).join(" / "));
            let Some(what) = at_work else {
                return Ok(v);
            };
            if waited >= BUSY_MS {
                return Err(Fault::Unready(format!("rekordbox is at work: {what}")));
            }
            self.ui.wait(BUSY_LOOK_MS);
            waited += BUSY_LOOK_MS;
        }
    }

    /// Dialog `d` of `v` answered by its button `with`: it has gone, or no
    /// longer asks — rekordbox may put what follows in the same window.
    fn answer_with(&mut self, v: &View, d: &Shown, with: &str) -> Result<(), Fault> {
        self.click(button(v, d, &[with]).ok_or_else(|| said(v, d))?)?;
        self.ui.wait(SETTLE_MS);
        let after = self.view()?;
        let asks = dialogs(&after.windows)
            .into_iter()
            .any(|x| x == d && answer(&after, x).is_some());
        match asks {
            false => Ok(()),
            true => Err(said(v, d)),
        }
    }

    /// Dialog `d` of `v` closed: by its cross when it has one, else by a
    /// button that closes without harm, else by Escape. One that none of them
    /// closes, or whose cross may quit rekordbox, is a fault.
    fn shut(&mut self, v: &View, d: &Shown) -> Result<(), Fault> {
        let safe = button(v, d, &SAFE);
        if safe.is_none() && button(v, d, &[QUITS]).is_some() {
            return Err(said(v, d));
        }
        if d.cross {
            self.ui.close(d).map_err(Fault::Ui)?;
            if self.gone(d)? {
                return Ok(());
            }
        }
        if let Some(at) = safe {
            self.click(at)?;
            if self.gone(d)? {
                return Ok(());
            }
        }
        self.ui.escape(d).map_err(Fault::Ui)?;
        match self.gone(d)? {
            true => Ok(()),
            false => Err(said(v, d)),
        }
    }

    /// Whether `view` shows `source`'s tree; signed out is a fault. The
    /// `Log in` beside a signed-out root is small and boxed, and a whole look
    /// can miss it, so the strip between the root and the list is read again
    /// on its own when the look did not show it.
    fn shows(&mut self, view: &View, source: Source) -> Result<bool, Fault> {
        let b = Browser::of(&view.read);
        if source == Source::Spotify && spotify_tab(&b, LIBRARY).is_some() {
            return Ok(true);
        }
        let Some(r) = b.item(root(source)).cloned() else {
            return Ok(false);
        };
        let beside = |read: &Read| {
            read.lines
                .iter()
                .any(|l| (l.at.y - r.at.y).abs() <= 6 && plain(&l.text).contains("login"))
        };
        let strip = Rect::new(
            r.at.x + r.at.w,
            r.at.y - 8,
            b.list_left - (r.at.x + r.at.w),
            r.at.h + 16,
        );
        let signed_out =
            beside(&view.read) || beside(&self.ui.read_closely(view, strip).map_err(Fault::Ui)?);
        match signed_out {
            true => Err(Fault::SignedOut(root(source).into())),
            false => Ok(true),
        }
    }

    /// `view`, or the tree scrolled to its top, when it shows `source`. A
    /// source's tree is kept scrolled where it was left, so its root may be
    /// out of sight; Spotify's tabs never scroll.
    fn showing(&mut self, view: View, source: Source) -> Result<Option<View>, Fault> {
        if self.shows(&view, source)? {
            return Ok(Some(view));
        }
        if folders(source).is_empty() {
            return Ok(None);
        }
        let top = self.scrolled_up(view)?;
        Ok(self.shows(&top, source)?.then_some(top))
    }

    /// The tree scrolled up until it holds still: at its top.
    fn scrolled_up(&mut self, mut v: View) -> Result<View, Fault> {
        for _ in 0..SCROLLS {
            let before = Browser::of(&v.read).tree;
            self.turn_tree(&v, NOTCHES * 3)?;
            v = self.ready()?;
            if Browser::of(&v.read).tree == before {
                return Ok(v);
            }
        }
        Ok(v)
    }

    /// The tree of `v` turned `notches`, up when positive, well down the
    /// window: a folder chosen shows no list and no headers, so nothing read
    /// says where the tree begins, and higher up lie the decks.
    fn turn_tree(&mut self, v: &View, notches: i32) -> Result<(), Fault> {
        let main = main_of(&v.windows).ok_or_else(|| Fault::NotRunning("no window".into()))?;
        let y = main.at.y + (main.at.h as f32 * TREE_DOWN) as i32;
        let x = Browser::of(&v.read).list_left.max(200) / 2;
        self.ui.wheel(x, y, notches).map_err(Fault::Ui)?;
        self.ui.wait(SETTLE_MS / 2);
        Ok(())
    }

    /// The browser on `source`: its icon clicked — where it was found before,
    /// else each of the strip's in turn until the tree is the source's.
    pub fn source(&mut self, source: Source) -> Result<View, Fault> {
        let v = self.ready()?;
        let shot = v.shot.clone();
        let mut before = Browser::of(&v.read).tree;
        if let Some(v) = self.showing(v, source)? {
            return Ok(v);
        }
        // Where it was found before, while an icon still stands there.
        let icons = strip(&shot);
        let near = |a: i32, b: i32| (a - b).abs() <= ICON_NEAR;
        let found = self.known().get(&source).copied();
        let mut tries: Vec<(i32, i32)> = found
            .and_then(|(x, y)| {
                let mut stand = icons.iter().copied();
                stand.find(|i| near(i.0, x) && near(i.1, y))
            })
            .into_iter()
            .collect();
        tries.extend(icons);
        for at in tries {
            // An icon whose click did not take — the tree unchanged — gets a
            // second; one that showed another source is passed.
            for _ in 0..2 {
                self.click(at)?;
                self.ui.wait(SETTLE_MS);
                // Another source's icon may show a notice, as iTunes' does.
                let v = match self.ready() {
                    Err(Fault::Dialog { .. }) => {
                        self.dismiss()?;
                        self.ready()?
                    }
                    v => v?,
                };
                let after = Browser::of(&v.read).tree;
                if let Some(v) = self.showing(v, source)? {
                    self.known().insert(source, at);
                    return Ok(v);
                }
                let took = after != before;
                before = after;
                if took {
                    break;
                }
            }
        }
        Err(Fault::NotFound(format!(
            "the {} source's icon",
            root(source)
        )))
    }

    /// The tree line `name`, scrolled to if it is below or above what shows.
    fn reveal(&mut self, name: &str) -> Result<(View, Line), Fault> {
        let mut v = self.ready()?;
        for turn in 0..SCROLLS * 2 {
            if let Some(l) = Browser::of(&v.read).item(name).cloned() {
                return Ok((v, l));
            }
            // Down first; past that, back up from the top.
            let notches = match turn < SCROLLS {
                true => -NOTCHES,
                false => NOTCHES,
            };
            self.turn_tree(&v, notches)?;
            v = self.ready()?;
        }
        Err(Fault::NotFound(format!("\"{name}\" in the browser's tree")))
    }

    /// `child` shown under `parent`: the parent selected and opened by the
    /// right arrow, once more if the first did not take — at the place it was
    /// found, since a selected row is drawn white on blue and reads poorly.
    fn expand(&mut self, parent: &str, child: &str) -> Result<(), Fault> {
        let (v, p) = self.reveal(parent)?;
        if Browser::of(&v.read).item(child).is_some() {
            return Ok(());
        }
        let (x, y) = centre(&p);
        for _ in 0..2 {
            self.click((x, y))?;
            self.ui.key(x, y, Key::Right).map_err(Fault::Ui)?;
            self.ui.wait(SETTLE_MS);
            if Browser::of(&self.ready()?.read).item(child).is_some() {
                return Ok(());
            }
        }
        // Not shown: scrolled to, or not there at all.
        self.reveal(child).map(|_| ())
    }

    /// The playlist `name` of `source` open in the list; how many tracks it
    /// says it holds.
    pub fn open_playlist(&mut self, source: Source, name: &str) -> Result<Option<u32>, Fault> {
        self.source(source)?;
        let path = folders(source);
        match path.last() {
            None => self.tab(LIBRARY)?,
            Some(last) => {
                for w in path.windows(2) {
                    self.expand(w[0], w[1])?;
                }
                self.expand(last, name)?;
            }
        }
        for _ in 0..2 {
            let (_, l) = self.reveal(name)?;
            self.click(centre(&l))?;
            self.ui.wait(OPEN_MS);
            let v = self.ready()?;
            if let Some((open, n)) = Browser::of(&v.read).open() {
                if plain(&open) == plain(name) {
                    return Ok(n);
                }
            }
        }
        Err(Fault::NoEffect(format!("opening the playlist \"{name}\"")))
    }

    /// Spotify's tab `tab` chosen, its tabs read where they show.
    fn tab(&mut self, tab: usize) -> Result<(), Fault> {
        let v = self.ready()?;
        let at = spotify_tab(&Browser::of(&v.read), tab)
            .ok_or_else(|| Fault::NotFound(format!("Spotify's {} tab", TABS[tab])))?;
        self.click(at)?;
        self.ui.wait(OPEN_MS);
        Ok(())
    }

    /// The playlist `name` of `source` read again from the service: left —
    /// for its folder, or Spotify's next tab — and opened again, as a
    /// streaming list is fetched as it is opened. The two buttons beside a
    /// source's root are its account's, not a refresh: the circular one asks
    /// to log in with another account and logs the source out (BlackWorld,
    /// 2026-12-02), so neither is clicked.
    pub fn refresh(&mut self, source: Source, name: &str) -> Result<Option<u32>, Fault> {
        self.open_playlist(source, name)?;
        match folders(source).last() {
            None => self.tab(AWAY)?,
            Some(folder) => {
                let (_, f) = self.reveal(folder)?;
                self.click(centre(&f))?;
                self.ui.wait(OPEN_MS);
            }
        }
        self.open_playlist(source, name)
    }

    /// The open list's rows as they show.
    pub fn rows(&mut self) -> Result<Vec<Row>, Fault> {
        Ok(Browser::of(&self.ready()?.read).rows)
    }

    /// Whether the open list shows the row `title` — by `artist` too, when
    /// given.
    pub fn shows_row(&mut self, title: &str, artist: Option<&str>) -> Result<bool, Fault> {
        let v = self.ready()?;
        Ok(Browser::of(&v.read).row(title, artist).is_some())
    }

    /// The open list's row `title` — by `artist` too, when given — selected.
    pub fn select(&mut self, title: &str, artist: Option<&str>) -> Result<Row, Fault> {
        let v = self.ready()?;
        let row = Browser::of(&v.read)
            .row(title, artist)
            .cloned()
            .ok_or_else(|| Fault::NotFound(format!("the row \"{title}\" in the open list")))?;
        self.click(row.at.centre())?;
        self.ui.wait(SETTLE_MS / 2);
        Ok(row)
    }

    /// Where the top bar's `LINK` is, and whether it is lit.
    fn link_state(&mut self) -> Result<(Rect, bool), Fault> {
        let v = self.ready()?;
        let bar = (v.shot.height as f32 * TOP_BAR) as i32;
        let r = v
            .read
            .find("LINK")
            .into_iter()
            .find(|r| r.y < bar)
            .ok_or_else(|| Fault::NotFound("the LINK button".into()))?;
        let on =
            lit(&v.shot, r).ok_or_else(|| Fault::NotFound("the LINK button's label".into()))?;
        Ok((r, on))
    }

    /// Whether rekordbox's Ableton Link is on, by its button.
    pub fn link(&mut self) -> Result<bool, Fault> {
        self.link_state().map(|(_, on)| on)
    }

    /// Ableton Link on: its button clicked only if it is off.
    pub fn link_on(&mut self) -> Result<(), Fault> {
        for _ in 0..2 {
            let (r, on) = self.link_state()?;
            if on {
                return Ok(());
            }
            self.click(r.centre())?;
            self.ui.wait(SETTLE_MS);
        }
        match self.link()? {
            true => Ok(()),
            false => Err(Fault::NoEffect("switching Link on".into())),
        }
    }
}
