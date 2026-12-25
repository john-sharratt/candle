//! A browser that behaves as rekordbox's was measured to (BlackWorld,
//! 2026-12-03), for the MIDI hands' tests: back up a level, forward down
//! one; at the top up and down choose a source and nothing shows it; in a
//! tree they open the playlist above or below; in a list they move the
//! selection; "load" puts the selected row of the open playlist on its
//! deck, playing or not, as rekordbox does. Presses can be lost on their
//! way, as MIDI messages are.

use std::collections::HashMap;
use std::mem;

use super::keys::{Keys, Look, STOPPED};
use crate::control::Button;
use crate::deck::browser::{Browser, Row};
use crate::deck::display::TOP;
use crate::deck::listed::Listed;
use crate::deck::tree::{Item, Openness};

/// A playlist: its name and rows.
pub type Playlist = (String, Vec<Row>);

pub struct Fake {
    /// Each source by name, with its tree's playlists in order.
    pub sources: Vec<(String, Vec<Playlist>)>,
    /// 0 the top, 1 a tree, 2 a list.
    pub level: u8,
    /// The source under the top's cursor: the one entered, below it.
    pub top: usize,
    /// Each tree's cursor: its open playlist.
    pub item: Vec<usize>,
    /// Each playlist's selected row, by source and playlist.
    pub selected: HashMap<(usize, usize), usize>,
    pub decks: Vec<Option<(String, String)>>,
    /// Whether each deck plays; none where its state reads as nothing.
    pub playing: Vec<Option<bool>>,
    /// The presses, counted from 1, lost on their way.
    pub lose: Vec<u32>,
    /// Backs a source's tree swallows once entered from the top, before
    /// back leaves it.
    pub sticky: HashMap<String, u32>,
    /// Backs the tree entered still swallows.
    pub held: u32,
    /// The trees' items that are folders: forward opens or closes them in
    /// place.
    pub folders: Vec<String>,
    /// How often each folder was opened or closed.
    pub toggled: HashMap<String, u32>,
    /// Folders whose playlists are made as they are first opened, by
    /// name: they come in the tree's order just below the folder, as its
    /// items, while it is open.
    pub holds: HashMap<String, Vec<Playlist>>,
    /// Each playlist inside a folder, by name: the folder's.
    inside: HashMap<String, String>,
    /// Each source's other tab, by the source: its playlists and its
    /// cursor. Up past the tree's top or down past its end shows it, the
    /// cursor where that tab last had it, as Spotify's Your Library and
    /// Made to DJ do (BlackWorld, 2026-12-03).
    pub tabs: HashMap<usize, (Vec<Playlist>, usize)>,
    /// Looks a list entered still shows the rows of the list before it, as
    /// rekordbox's does while it fetches the new one (BlackWorld,
    /// 2026-12-03).
    pub lag: u32,
    /// Every press that arrived.
    pub pressed: Vec<Button>,
    /// Looks a track loaded takes to be analysed — its tempo reading 0
    /// until then, as rekordbox's does while it buffers and analyses
    /// (BlackWorld, 2026-12-03); `u32::MAX` never.
    pub analysing: u32,
    /// Each deck's looks still to go before its track is analysed.
    unanalysed: Vec<u32>,
    /// The press, counted from 1, after which rekordbox has crashed: every
    /// press and look past it says [`STOPPED`].
    pub stops_after: Option<u32>,
    presses: u32,
    /// The rows the last look showed, and the looks they are still shown.
    shown: (Vec<Row>, u32),
    /// How many rows an open list's first page holds, and the looks into a
    /// list that show it alone.
    pub page: (usize, u32),
    /// Whether Spotify refuses the tracks loaded: the deck stays as it was.
    pub refuses: bool,
    /// How many it has refused.
    pub refusals: u32,
}

pub fn row(title: &str, artist: &str) -> Row {
    Row {
        title: title.into(),
        artist: artist.into(),
        path: String::new(),
    }
}

impl Fake {
    /// Related Tracks, Spotify and TIDAL, the keys in Spotify's NYE 2027
    /// with its second row selected; two empty decks.
    pub fn rekordbox() -> Fake {
        let p = |name: &str, rows: Vec<Row>| (name.to_string(), rows);
        let sources = vec![
            (
                "Related Tracks".to_string(),
                vec![p("BPM + KEY", vec![row("Demo Track 1", "Loopmasters")])],
            ),
            (
                "Spotify".to_string(),
                vec![
                    p("Your Library", vec![]),
                    p("Liked Songs", vec![row("Alright", "Junerule")]),
                    p("NYE Next", vec![row("The Pact", "Anyma")]),
                    p("Empty Crate", vec![]),
                    p(
                        "NYE 2027",
                        vec![
                            row("Love Without Tragedy", "Rihanna"),
                            row("Odyssey", "Alfa Romero"),
                            row("Reserva", "MRAK"),
                            row("Poison", "Adam Sellouk"),
                        ],
                    ),
                    p("Super Chill", vec![row("Sail Out", "Jhené Aiko")]),
                ],
            ),
            (
                // As rekordbox's top names it (BlackWorld, 2026-12-03).
                "Tidal".to_string(),
                vec![
                    p("Warm Up", vec![row("Feels Right", "Alina Baraz")]),
                    p(
                        "NYE Next",
                        vec![row("Voices In My Head", "Anyma"), row("Solaris", "REZarin")],
                    ),
                ],
            ),
        ];
        Fake {
            item: vec![0, 4, 0],
            sources,
            level: 2,
            top: 1,
            selected: HashMap::from([((1, 4), 1)]),
            decks: vec![None, None],
            playing: vec![Some(false), Some(false)],
            lose: Vec::new(),
            sticky: HashMap::new(),
            held: 0,
            folders: vec!["Your Library".into()],
            toggled: HashMap::new(),
            holds: HashMap::new(),
            inside: HashMap::new(),
            tabs: HashMap::new(),
            lag: 0,
            pressed: Vec::new(),
            analysing: 0,
            unanalysed: vec![0, 0],
            stops_after: None,
            presses: 0,
            shown: (Vec::new(), 0),
            page: (0, 0),
            refuses: false,
            refusals: 0,
        }
    }

    /// [`STOPPED`] once rekordbox has crashed.
    fn alive(&self) -> Result<(), String> {
        match self.stops_after.is_some_and(|n| self.presses >= n) {
            true => Err(STOPPED.into()),
            false => Ok(()),
        }
    }

    fn open(&self) -> (usize, usize) {
        (self.top, self.item[self.top])
    }

    fn rows(&self) -> &[Row] {
        let (s, p) = self.open();
        &self.sources[s].1[p].1
    }

    /// Where the keys are, as the display data names it.
    pub fn place(&self) -> String {
        let (s, p) = self.open();
        match self.level {
            0 => TOP.into(),
            1 => self.sources[s].0.clone(),
            _ => self.sources[s].1[p].0.clone(),
        }
    }

    /// The tree of the source entered, as memory holds it: the source's
    /// item, open, its playlists under it, the cursor's flagged. Its
    /// folders hold nothing to show.
    pub fn tree(&self) -> Item {
        let item = |name: &str, selected: bool, openness, children| Item {
            at: 0,
            vtable: 0,
            name: name.into(),
            y: 0,
            height: 15,
            total: 15,
            uid: 0,
            flags: 2 | u8::from(selected),
            openness,
            children,
        };
        let (s, at) = self.open();
        let mut playlists: Vec<Item> = Vec::new();
        for (i, (name, _)) in self.sources[s].1.iter().enumerate() {
            let open = self.toggled.get(name).is_some_and(|n| n % 2 == 1);
            let openness = match (self.folders.contains(name), open) {
                (false, _) => Openness::Default,
                (true, false) => Openness::Closed,
                (true, true) => Openness::Open,
            };
            let it = item(name, i == at, openness, vec![]);
            match self.inside.get(name) {
                Some(f) => {
                    if let Some(folder) = playlists.iter_mut().find(|p| &p.name == f) {
                        folder.children.push(it);
                    }
                }
                None => playlists.push(it),
            }
        }
        item(&self.sources[s].0, false, Openness::Open, playlists)
    }

    /// The folder `name` of the open source, opened the first time: the
    /// playlists it holds made, just below it.
    fn first_open(&mut self, name: &str) {
        let Some(held) = self.holds.remove(name) else {
            return;
        };
        let (s, p) = self.open();
        for (i, h) in held.into_iter().enumerate() {
            self.inside.insert(h.0.clone(), name.into());
            self.sources[s].1.insert(p + 1 + i, h);
        }
    }

    fn apply(&mut self, b: Button) {
        let up = |at: &mut usize, by: i32, len: usize| {
            *at = (*at as i32 + by).clamp(0, len as i32 - 1) as usize;
        };
        let by = match b {
            Button::BrowseUp => -1,
            _ => 1,
        };
        match (self.level, b) {
            (1, Button::BrowseBack) if self.held > 0 => self.held -= 1,
            (_, Button::BrowseBack) => self.level = self.level.saturating_sub(1),
            (0, Button::BrowseForward) => {
                self.level = 1;
                self.held = self
                    .sticky
                    .get(&self.sources[self.top].0)
                    .copied()
                    .unwrap_or(0);
            }
            (1, Button::BrowseForward) => {
                let (s, p) = self.open();
                let name = self.sources[s].1[p].0.clone();
                match self.folders.contains(&name) {
                    // A folder opens or closes in place.
                    true => {
                        self.first_open(&name);
                        *self.toggled.entry(name).or_default() += 1;
                    }
                    false => {
                        self.level = 2;
                        self.shown.1 = self.lag;
                    }
                }
            }
            (0, Button::BrowseUp | Button::BrowseDown) => {
                let n = self.sources.len();
                up(&mut self.top, by, n)
            }
            (1, Button::BrowseUp | Button::BrowseDown) => {
                let s = self.top;
                let n = self.sources[s].1.len();
                let past = (by < 0 && self.item[s] == 0) || (by > 0 && self.item[s] + 1 == n);
                match self.tabs.remove(&s) {
                    Some((other, at)) if past => {
                        let shown = mem::replace(&mut self.sources[s].1, other);
                        self.tabs.insert(s, (shown, self.item[s]));
                        self.item[s] = at;
                    }
                    kept => {
                        if let Some(t) = kept {
                            self.tabs.insert(s, t);
                        }
                        up(&mut self.item[s], by, n)
                    }
                }
            }
            (2, Button::BrowseUp | Button::BrowseDown) => {
                let n = self.rows().len();
                if n > 0 {
                    let key = self.open();
                    let mut s = self.selected.get(&key).copied().unwrap_or(0);
                    if self.selected.contains_key(&key) {
                        up(&mut s, by, n);
                    }
                    self.selected.insert(key, s);
                }
            }
            (_, Button::Load(_)) if self.refuses => self.refusals += 1,
            (_, Button::Load(d)) => {
                let rows = match self.shown.1 {
                    0 => self.rows(),
                    _ => &self.shown.0,
                };
                let row = self.selected.get(&self.open()).and_then(|&i| rows.get(i));
                if let Some(r) = row {
                    let song = Some((r.title.clone(), r.artist.clone()));
                    self.decks[usize::from(d) - 1] = song;
                    self.unanalysed[usize::from(d) - 1] = self.analysing;
                }
            }
            _ => {}
        }
    }
}

impl Keys for Fake {
    fn press(&mut self, b: Button) -> Result<(), String> {
        self.alive()?;
        self.presses += 1;
        if self.lose.contains(&self.presses) {
            return Ok(());
        }
        self.pressed.push(b);
        self.apply(b);
        Ok(())
    }

    fn look(&mut self, list: bool) -> Result<Look, String> {
        self.alive()?;
        let mut rows = match self.shown.1 {
            0 => self.rows().to_vec(),
            _ => {
                self.shown.1 -= 1;
                self.shown.0.clone()
            }
        };
        if list && self.level == 2 && self.page.1 > 0 {
            self.page.1 -= 1;
            rows.truncate(self.page.0);
        }
        if self.level == 2 {
            self.shown.0 = rows.clone();
        }
        let analysed = (self.decks.iter().zip(&self.unanalysed))
            .map(|(song, &to_go)| song.is_some() && to_go == 0)
            .collect();
        for to_go in self.unanalysed.iter_mut().filter(|n| **n != u32::MAX) {
            *to_go = to_go.saturating_sub(1);
        }
        Ok(Look {
            place: self.place(),
            // As the live keys, the list read only while the keys are in it.
            list: (list && self.level == 2 && !rows.is_empty()).then(|| Browser {
                playlist: self.place(),
                selected: self.selected.get(&self.open()).copied(),
                rows,
            }),
            tree: (self.level == 1).then(|| self.tree()),
            decks: self.decks.clone(),
            playing: self.playing.clone(),
            analysed,
            // The fake keep no clock: where a deck plays is not read.
            position_ms: Vec::new(),
        })
    }

    fn detailed(&mut self) -> Option<Vec<Listed>> {
        let rows = self.look(true).ok()?.list?.rows;
        let plain = |row| Listed {
            row,
            length_ms: 0,
            bpm: None,
        };
        Some(rows.into_iter().map(plain).collect())
    }

    fn listed(&mut self) -> Option<Browser> {
        self.look(true).ok()?.list
    }

    fn refused(&mut self) -> Option<String> {
        (self.refusals > 0).then(|| format!("refusal {}", self.refusals))
    }

    fn wait(&mut self, _ms: u64) {}
}
