//! A rekordbox for the commands' tests: the browser's strip, each source's
//! tree, the open list, the top bar's LINK and modal dialogs, drawn as a
//! reading and a picture laid out as rekordbox lays them out on BlackWorld —
//! and the faults a real one has: a click that does not take, a dialog that
//! comes up mid-way, a source signed out, a tree too long to show, a track
//! the service has that the list shows only once refreshed.

use std::collections::{BTreeSet, HashMap};

use super::super::super::shot::Shot;
use super::super::dialogs::Shown;
use super::super::input::Key;
use super::super::ocr::{union, Line, Read, Word};
use super::super::pixels::Rect;
use super::ui::{Ui, View};
use crate::next::Source;

const W: usize = 600;
const H: usize = 1000;
const STRIP_X: i32 = 29;
const STRIP_Y: i32 = 607;
const PITCH: i32 = 25;
const TREE_X: i32 = 60;
const TREE_Y: i32 = 600;
const ROW: i32 = 19;
const INDENT: i32 = 25;
const HASH_X: i32 = 555;
const TITLE_X: i32 = 977;
const ARTIST_X: i32 = 1137;
const LIST_Y: i32 = 658;
const LIST_LEFT: i32 = HASH_X - 100;
const LINK_AT: Rect = Rect::new(515, 74, 35, 11);
/// Spotify's tabs: the first's left, and the pitch between them
/// (BlackWorld, 2026-12-03: `Made to DJ` read at 237, `Recents` at 366).
const TAB_X: i32 = 108;
const TAB_PITCH: i32 = 129;
/// Where Spotify's playlists begin, below its tabs.
const TABBED_Y: i32 = TREE_Y + 34;
/// Their depth: drawn at 159 on BlackWorld.
const TABBED_DEPTH: i32 = 4;
const DIALOG_AT: Rect = Rect::new(800, 500, 866, 336);

/// A line of `text` at (`x`, `y`), its words eight pixels a letter.
fn line(text: &str, x: i32, y: i32) -> Line {
    let mut words = Vec::new();
    let mut at = x;
    for w in text.split_whitespace() {
        let width = 8 * w.chars().count() as i32;
        words.push(Word {
            text: w.into(),
            at: Rect::new(at, y, width, 10),
        });
        at += width + 5;
    }
    Line {
        text: text.into(),
        at: union(&words.iter().map(|w| w.at).collect::<Vec<_>>()),
        words,
    }
}

/// A dialog in front of rekordbox.
#[derive(Debug, Clone)]
pub struct Dialog {
    pub title: String,
    pub says: Vec<String>,
    /// Whether Escape closes it.
    pub escape: bool,
    /// Whether it has a cross in its title bar, which closes it. One without
    /// asked to close quits rekordbox, as on BlackWorld.
    pub cross: bool,
    /// How many waits it goes after by itself, showing rekordbox at work.
    pub lasts: Option<u32>,
    /// Whether it holds the others up: they take nothing, and Escape is its.
    pub modal: bool,
    pub at: Rect,
    pub buttons: Vec<String>,
}

impl Dialog {
    pub fn new(title: &str, says: &[&str], escape: bool, buttons: &[&str]) -> Dialog {
        Dialog {
            title: title.into(),
            says: says.iter().map(|s| s.to_string()).collect(),
            escape,
            cross: false,
            lasts: None,
            modal: false,
            at: DIALOG_AT,
            buttons: buttons.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// A playlist of a source: its name and its tracks, title and artist.
type Playlist = (Source, String, Vec<(String, String)>);

pub struct Fake {
    pub running: bool,
    /// How many waits until its welcome gives way to its window.
    pub welcomes: u32,
    pub title: String,
    /// The strip's icons: the source each shows, or another view.
    pub strip: Vec<Option<Source>>,
    /// The source the browser is on; none, the collection.
    pub on: Option<Source>,
    pub expanded: BTreeSet<String>,
    pub playlists: Vec<Playlist>,
    /// Tracks the service has that the list shows once opened afresh.
    pub pending: Vec<(String, (String, String))>,
    pub open: Option<String>,
    /// The words entered in the search field, in turn.
    pub searched: Vec<String>,
    pub focus: Option<String>,
    pub selected: Option<String>,
    pub dialogs: Vec<Dialog>,
    /// Each dialog's button pressed, or the Escape it took, in turn.
    pub answered: Vec<String>,
    /// A dialog that comes up at the given click.
    pub dialog_at_click: Option<(u32, Dialog)>,
    /// How many clicks to come do not take.
    pub drop: u32,
    pub link: bool,
    pub signed_out: Vec<Source>,
    /// Whether a whole look misses the boxed `Log in` beside a signed-out
    /// root, as one did on BlackWorld; read on its own, it shows.
    pub faint: bool,
    /// How many tree rows show; the rest are scrolled to.
    pub visible: usize,
    /// Whether the selected tree row reads garbled, as white on blue did on
    /// BlackWorld (`Playlists` read as `ay IS`).
    pub garble: bool,
    pub scroll: usize,
    /// Where each source was left scrolled, kept while another shows, as
    /// rekordbox keeps it: TIDAL's root may be scrolled out of sight when it
    /// is chosen again.
    pub scrolls: HashMap<Option<Source>, usize>,
    /// Spotify's tab: 0 Your Library, 1 Made to DJ, 2 Recents.
    pub tab: usize,
    pub clicks: u32,
}

impl Default for Fake {
    fn default() -> Fake {
        Fake::new()
    }
}

impl Fake {
    /// rekordbox on its collection: the strip of BlackWorld's (Collection,
    /// Playlists, Spotify, TIDAL, …), Spotify's Your Library and TIDAL's
    /// playlists holding a few lists, NYE Next among them.
    pub fn new() -> Fake {
        let nye = vec![("Voices In My Head".to_string(), "Anyma".to_string())];
        Fake {
            running: true,
            welcomes: 0,
            title: "rekordbox".into(),
            strip: vec![
                None,
                None,
                None,
                Some(Source::Spotify),
                None,
                None,
                Some(Source::Tidal),
                None,
            ],
            on: None,
            expanded: BTreeSet::new(),
            playlists: vec![
                (
                    Source::Spotify,
                    "NYE 2027".into(),
                    vec![("Odyssey".into(), "Alfa Romero".into())],
                ),
                (Source::Spotify, "NYE Next".into(), nye.clone()),
                (Source::Tidal, "Warm Up".into(), vec![]),
                (Source::Tidal, "NYE Next".into(), nye),
            ],
            pending: Vec::new(),
            open: None,
            searched: Vec::new(),
            focus: None,
            selected: None,
            dialogs: Vec::new(),
            answered: Vec::new(),
            dialog_at_click: None,
            drop: 0,
            link: true,
            signed_out: Vec::new(),
            faint: false,
            visible: 30,
            garble: false,
            scroll: 0,
            scrolls: HashMap::new(),
            tab: 0,
            clicks: 0,
        }
    }

    /// Whether Spotify's tabs show: it is on and signed in. Its playlists lie
    /// under them, with no root line above (BlackWorld, 2026-12-03).
    fn tabbed(&self) -> bool {
        self.on == Some(Source::Spotify) && !self.signed_out.contains(&Source::Spotify)
    }

    /// Where the tree's rows begin.
    fn first_y(&self) -> i32 {
        match self.tabbed() {
            true => TABBED_Y,
            false => TREE_Y,
        }
    }

    /// The tree as it stands open: each row's depth and name.
    fn rows(&self) -> Vec<(i32, String)> {
        let open = |n: &str| self.expanded.contains(n);
        let mut out = Vec::new();
        let lists = |s: Source, depth: i32, out: &mut Vec<(i32, String)>| {
            for (src, name, _) in &self.playlists {
                if *src == s {
                    out.push((depth, name.clone()));
                }
            }
        };
        match self.on {
            None => {
                out.push((0, "Collection".into()));
                out.push((1, "All".into()));
            }
            // Signed out, its root and `Log in`, as Beatport's shows.
            Some(Source::Spotify) if !self.tabbed() => out.push((0, "Spotify".into())),
            Some(Source::Spotify) => {
                if self.tab == 0 {
                    lists(Source::Spotify, TABBED_DEPTH, &mut out);
                }
            }
            Some(Source::Tidal) => {
                out.push((0, "Tidal".into()));
                if open("Tidal") {
                    out.push((1, "Search Tracks".into()));
                    out.push((1, "My Collection".into()));
                    if open("My Collection") {
                        out.push((2, "Tracks".into()));
                        out.push((2, "Playlists".into()));
                        if open("Playlists") {
                            lists(Source::Tidal, 3, &mut out);
                        }
                    }
                    out.push((1, "Recommend".into()));
                }
            }
        }
        out
    }

    /// The rows showing, with where each is.
    fn showing(&self) -> Vec<(i32, i32, String)> {
        self.rows()
            .into_iter()
            .skip(self.scroll)
            .take(self.visible)
            .enumerate()
            .map(|(i, (d, n))| (TREE_X + d * INDENT, self.first_y() + i as i32 * ROW, n))
            .collect()
    }

    fn tracks(&self) -> Vec<(String, String)> {
        let Some(open) = &self.open else {
            return Vec::new();
        };
        self.playlists
            .iter()
            .find(|(s, n, _)| Some(*s) == self.on && n == open)
            .map(|p| p.2.clone())
            .unwrap_or_default()
    }

    fn picture(&self) -> Shot {
        let mut rgba = [18u8, 18, 18, 255].repeat(W * H);
        let mut fill = |r: Rect, rgb: [u8; 3]| {
            for y in r.y.max(0)..(r.y + r.h).min(H as i32) {
                for x in r.x.max(0)..(r.x + r.w).min(W as i32) {
                    let p = (y as usize * W + x as usize) * 4;
                    rgba[p..p + 3].copy_from_slice(&rgb);
                }
            }
        };
        for i in 0..self.strip.len() as i32 {
            fill(
                Rect::new(STRIP_X - 8, STRIP_Y + i * PITCH - 8, 16, 16),
                [220, 220, 220],
            );
        }
        let label = match self.link {
            true => [59, 130, 246],
            false => [150, 150, 150],
        };
        fill(Rect::new(LINK_AT.x, LINK_AT.y + 3, LINK_AT.w, 5), label);
        Shot {
            width: W,
            height: H,
            rgba,
        }
    }

    /// The words on the screen; `closely`, read part by part, which finds the
    /// faint ones a whole look misses.
    fn read(&self, closely: bool) -> Read {
        let mut lines = vec![
            line("PERFORMANCE", 30, 78),
            line("LINK", LINK_AT.x, LINK_AT.y),
        ];
        let signed_out = self.on.is_some_and(|s| self.signed_out.contains(&s));
        if self.tabbed() {
            // The selected tab is drawn white on blue, and a reading has no
            // word of it (BlackWorld, 2026-12-03).
            for (i, t) in ["Your Library", "Made to DJ", "Recents"].iter().enumerate() {
                if i != self.tab {
                    lines.push(line(t, TAB_X + i as i32 * TAB_PITCH, TREE_Y));
                }
            }
        }
        for (x, y, n) in self.showing() {
            let root = x == TREE_X && self.on.is_some();
            let text = match (
                root && self.expanded.contains(&n),
                self.garble && self.focus.as_ref() == Some(&n),
            ) {
                (_, true) => "ay IS".to_string(),
                (true, false) => format!("V {n}"),
                (false, false) => n.clone(),
            };
            lines.push(line(&text, x, y));
            if root && signed_out && (closely || !self.faint) {
                lines.push(line("Log in", 390, y));
            }
        }
        // A folder chosen shows no list, so no headers, under its own name
        // (BlackWorld, 2026-12-25).
        let folder = match self.focus.as_deref() {
            Some(f @ ("My Collection" | "Playlists")) if self.open.is_none() => Some(f.to_string()),
            _ => None,
        };
        let title = match (&self.open, self.on) {
            _ if folder.is_some() => folder.clone().unwrap_or_default(),
            (Some(o), _) => format!("{o} ({} Tracks)", self.tracks().len()),
            (None, Some(_)) if self.focus.as_deref() == Some("Search Tracks") => {
                "Search Tracks".into()
            }
            (None, Some(s)) => super::root(s).to_string(),
            (None, None) => "Collection (2 Tracks)".into(),
        };
        lines.push(line(&title, 480, 614));
        if folder.is_none() {
            lines.push(line("#", HASH_X, 639));
            lines.push(line("Preview", 627, 639));
            lines.push(line("Track Title", TITLE_X, 639));
            lines.push(line("Artist", ARTIST_X, 639));
        }
        for (i, (t, a)) in self.tracks().iter().enumerate() {
            let y = LIST_Y + i as i32 * ROW;
            lines.push(line(t, TITLE_X, y));
            lines.push(line(a, ARTIST_X, y));
        }
        for d in &self.dialogs {
            // A dialog hides what lies behind it.
            let r = d.at;
            lines.retain(|l| {
                l.at.x + l.at.w < r.x
                    || l.at.x > r.x + r.w
                    || l.at.y + l.at.h < r.y
                    || l.at.y > r.y + r.h
            });
            lines.push(line(&d.title, r.x + 400, r.y + 20));
            for (i, s) in d.says.iter().enumerate() {
                lines.push(line(s, r.x + 100, r.y + 70 + 30 * i as i32));
            }
            for (i, b) in d.buttons.iter().enumerate() {
                lines.push(line(b, r.x + 300 + 150 * i as i32, r.y + 290));
            }
        }
        Read { lines }
    }

    /// The dialog that takes what is done to the one at `at`, by its place
    /// in `dialogs`: that one, unless a modal one is up.
    fn taker(&self, at: Rect) -> Option<usize> {
        self.dialogs
            .iter()
            .rposition(|d| d.modal)
            .or_else(|| self.dialogs.iter().rposition(|d| d.at == at))
    }

    fn windows(&self) -> Vec<Shown> {
        let mut out: Vec<Shown> = self
            .dialogs
            .iter()
            .rev()
            .map(|d| Shown {
                title: d.title.clone(),
                class: "JUCE".into(),
                at: d.at,
                cross: d.cross,
            })
            .collect();
        out.push(Shown {
            title: self.title.clone(),
            class: "JUCE".into(),
            at: Rect::new(0, 0, 2575, 1388),
            cross: true,
        });
        out
    }

    /// What a click at (`x`, `y`) does, when it takes.
    fn act(&mut self, x: i32, y: i32) {
        if !self.dialogs.is_empty() {
            let on = self.dialogs.iter().rposition(|d| {
                x >= d.at.x && x < d.at.x + d.at.w && y >= d.at.y && y < d.at.y + d.at.h
            });
            let Some(n) = on.filter(|n| self.taker(self.dialogs[*n].at) == Some(*n)) else {
                return;
            };
            let d = &self.dialogs[n];
            let hit = d.buttons.iter().enumerate().find(|(i, b)| {
                let r = line(b, d.at.x + 300 + 150 * *i as i32, d.at.y + 290).at;
                x >= r.x && x <= r.x + r.w && (y - r.y).abs() <= 8
            });
            if let Some((_, b)) = hit {
                self.answered.push(b.clone());
                self.dialogs.remove(n);
            }
            return;
        }
        if (x - STRIP_X).abs() <= 10 {
            for (i, s) in self.strip.clone().into_iter().enumerate() {
                if (y - (STRIP_Y + i as i32 * PITCH)).abs() <= 10 {
                    self.scrolls.insert(self.on, self.scroll);
                    self.on = s;
                    self.open = None;
                    self.focus = None;
                    self.scroll = self.scrolls.get(&s).copied().unwrap_or(0);
                }
            }
            return;
        }
        if self.tabbed() && (y - (TREE_Y + 5)).abs() <= 8 {
            for i in 0..3 {
                let left = TAB_X + i as i32 * TAB_PITCH;
                if x >= left - 10 && x <= left + TAB_PITCH - 20 {
                    self.tab = i;
                    self.open = None;
                    self.scroll = 0;
                }
            }
            return;
        }
        // The account button beside the root logs the source out, as a real
        // one's did.
        if (x - (LIST_LEFT - 22)).abs() <= 10 && (y - (TREE_Y + 5)).abs() <= 8 {
            if let Some(s) = self.on {
                self.signed_out.push(s);
                self.expanded.clear();
            }
            return;
        }
        if (x - LINK_AT.x - LINK_AT.w / 2).abs() <= 20 && (y - LINK_AT.y - 5).abs() <= 8 {
            self.link = !self.link;
            return;
        }
        if x >= TITLE_X - 10 {
            for (i, (t, _)) in self.tracks().iter().enumerate() {
                if (y - (LIST_Y + i as i32 * ROW + 5)).abs() <= 8 {
                    self.selected = Some(t.clone());
                }
            }
            return;
        }
        for (rx, ry, n) in self.showing() {
            if (y - (ry + 5)).abs() <= 8 && x >= rx - 20 && x <= rx + 300 {
                self.focus = Some(n.clone());
                if self
                    .playlists
                    .iter()
                    .any(|(s, p, _)| Some(*s) == self.on && *p == n)
                {
                    // A streaming list is fetched as it is opened afresh:
                    // what the service has, the list shows.
                    if self.open.as_ref() != Some(&n) {
                        let on = self.on;
                        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending)
                            .into_iter()
                            .partition(|(list, _)| *list == n);
                        self.pending = later;
                        if let Some(p) = self
                            .playlists
                            .iter_mut()
                            .find(|(s, l, _)| Some(*s) == on && *l == n)
                        {
                            p.2.extend(now.into_iter().map(|(_, t)| t));
                        }
                    }
                    self.open = Some(n);
                } else {
                    self.open = None;
                }
            }
        }
    }
}

impl Ui for Fake {
    fn look(&mut self) -> Result<View, String> {
        if !self.running {
            return Err("rekordbox is not running".into());
        }
        Ok(View {
            shot: self.picture(),
            read: self.read(false),
            windows: self.windows(),
            origin: (0, 0),
        })
    }

    fn click(&mut self, x: i32, y: i32) -> Result<(), String> {
        self.clicks += 1;
        if self.drop > 0 {
            self.drop -= 1;
        } else {
            self.act(x, y);
        }
        if let Some((n, _)) = &self.dialog_at_click {
            if *n == self.clicks {
                let (_, d) = self.dialog_at_click.take().expect("checked");
                self.dialogs.push(d);
            }
        }
        Ok(())
    }

    fn key(&mut self, x: i32, y: i32, key: Key) -> Result<(), String> {
        self.click(x, y)?;
        match key {
            Key::Right if self.dialogs.is_empty() => {
                if let Some(f) = self.focus.clone() {
                    self.expanded.insert(f);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn enter(&mut self, _x: i32, _y: i32, text: &str) -> Result<(), String> {
        self.searched.push(text.into());
        Ok(())
    }

    fn close(&mut self, d: &Shown) -> Result<(), String> {
        self.running &= d.cross;
        let n = self.taker(d.at);
        if let Some(n) = n.filter(|n| self.dialogs[*n].at == d.at && self.dialogs[*n].cross) {
            self.dialogs.remove(n);
        }
        Ok(())
    }

    fn escape(&mut self, d: &Shown) -> Result<(), String> {
        if let Some(n) = self.taker(d.at).filter(|n| self.dialogs[*n].escape) {
            self.answered.push("Escape".into());
            self.dialogs.remove(n);
        }
        Ok(())
    }

    fn wheel(&mut self, x: i32, y: i32, notches: i32) -> Result<(), String> {
        // Higher up lie the decks, which the wheel does nothing to.
        if x < LIST_LEFT && y >= self.first_y() {
            let max = self.rows().len().saturating_sub(self.visible);
            self.scroll = (self.scroll as i32 - notches).clamp(0, max as i32) as usize;
        }
        Ok(())
    }

    fn wait(&mut self, _ms: u64) {
        if self.welcomes > 0 {
            self.welcomes -= 1;
            if self.welcomes == 0 {
                self.title = "rekordbox".into();
            }
        }
        for d in &mut self.dialogs {
            d.lasts = d.lasts.map(|n| n.saturating_sub(1));
        }
        self.dialogs.retain(|d| d.lasts != Some(0));
    }

    fn read_closely(&mut self, _view: &View, r: Rect) -> Result<Read, String> {
        let mut read = self.read(true);
        read.lines.retain(|l| {
            l.at.x >= r.x
                && l.at.y >= r.y
                && l.at.x + l.at.w <= r.x + r.w
                && l.at.y + l.at.h <= r.y + r.h
        });
        Ok(read)
    }
}
