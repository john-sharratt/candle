//! rekordbox's own keys and memory for the MIDI hands: a key pressed by
//! whatever holds the virtual controller's port — the conductor in the
//! night, the port opened afresh by `zenj browse` — and memory read straight
//! from rekordbox's process, never from a reader's last publishing, so a
//! key's effect is seen within a look.
//!
//! What is found in the heap is kept from one piece of work to the next
//! ([`Kept`]). The display data is found once; the list is read only when asked for and
//! the keys are in one (`keys::in_list`), its objects found again when they
//! no longer show it (`browser::current`), at most once a [`RESEARCH`] —
//! while a playlist fetches its rows there is no list to find. In a source's
//! tree the tree is read from the source's item (`deck::tree`), a walk of
//! pointers; the trees' roots are searched for in the heap only when it is
//! not found.

use std::collections::HashMap;
use std::mem::take;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use super::keys::{in_list, in_tree, Keys, Look, STOPPED};
use crate::control::Button;
use crate::deck::browser::{self, Browser, Found, Vtables};
use crate::deck::display::{deck_song, place};
use crate::deck::heap::{of_classes, words};
use crate::deck::listed::{self, Listed};
use crate::deck::memory::{Memory, Process};
use crate::deck::offsets::DeckChains;
use crate::deck::players::{self, held, plays, Held};
use crate::deck::reader::EXE;
use crate::deck::state::{BPM_RANGE, SAMPLE_RATE};
use crate::deck::tree::{item, roots, same_name, Item};
use crate::rekordbox::spotify_log::Refusals;

/// The least time from the end of one search of the heap for the list or the
/// tree to the next. From its end, as a search itself may take longer: looks
/// that each search make a wait of two seconds one of minutes.
const RESEARCH: Duration = Duration::from_secs(1);
/// How long the heap is searched in one piece of work with nothing found
/// before the work is given up: hands that wait for what is never found
/// would hold the browser for good.
const FRUITLESS: Duration = Duration::from_secs(120);
/// A search of the heap longer than this is said in the log.
const SLOW: Duration = Duration::from_millis(500);
/// The most objects of each tree item class looked for.
const TREE_ITEMS: usize = 512;
/// The decks whose songs a look carries.
const DECKS: u8 = 2;

/// How a key is pressed.
pub type Press = Box<dyn FnMut(Button) -> Result<(), String> + Send>;

/// Where rekordbox's objects were found in one run of it. Searching its heap
/// takes seconds once the decks hold songs, so what one piece of work found
/// the next begins with ([`Kept`]); each is looked at before it is used, and
/// found again when it is no longer what it was.
#[derive(Debug, Clone, Default)]
pub struct Seen {
    /// The process it is of.
    process: u32,
    display: Option<usize>,
    found: Option<Found>,
    /// The decks' players and their states.
    players: (Vec<usize>, HashMap<usize, usize>),
    /// The browse trees' roots.
    roots: Vec<usize>,
    /// The item of the source whose tree was last read.
    source: Option<usize>,
}

/// [`Seen`], kept from one piece of work to the next.
pub type Kept = Arc<Mutex<Seen>>;

pub struct LiveKeys {
    process: Process,
    vt: Vtables,
    /// Each deck's chains, from deck 1, as the deck reader reads them: its
    /// tempo and its position.
    chains: Vec<DeckChains>,
    press: Press,
    /// The tracks Spotify refused, as rekordbox logs them.
    refusals: Refusals,
    seen: Seen,
    kept: Kept,
    searched: Option<Instant>,
    players_searched: Option<Instant>,
    tree_searched: Option<Instant>,
    /// How long the heap has been searched since a search last found.
    fruitless: Duration,
}

impl LiveKeys {
    /// rekordbox's running process, its browser's classes `vt`, each deck's
    /// tempo and position read through `chains`, keys pressed by `press`, and
    /// the tracks Spotify refuses read from `refusals`; what an earlier piece
    /// of work found of this run in `kept`, and what this one finds left there.
    pub fn open(
        vt: Vtables,
        chains: Vec<DeckChains>,
        press: Press,
        refusals: Refusals,
        kept: Kept,
    ) -> Result<LiveKeys, String> {
        let process = Process::open(EXE).map_err(|e| e.to_string())?;
        let mut seen = kept.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if seen.process != process.id() {
            seen = Seen {
                process: process.id(),
                ..Seen::default()
            };
        }
        Ok(LiveKeys {
            process,
            vt,
            chains,
            press,
            refusals,
            seen,
            kept,
            searched: None,
            players_searched: None,
            tree_searched: None,
            fruitless: Duration::ZERO,
        })
    }

    /// A search of the heap for `what`, begun at `began`, is over: it found
    /// it or not.
    fn search_over(&mut self, what: &str, began: Instant, found: bool) {
        let took = began.elapsed();
        self.fruitless = match found {
            true => Duration::ZERO,
            false => self.fruitless + took,
        };
        if took > SLOW || !found {
            let ms = took.as_millis() as u64;
            tracing::info!(what, ms, found, "rekordbox's heap searched");
        }
    }

    /// The tree of the source named `place`: from its item found before
    /// while it is still that source's, else found again below the tree's
    /// roots — themselves searched for in the heap afresh, at most once a
    /// [`RESEARCH`], when none holds it.
    fn tree(&mut self, place: &str) -> Option<Item> {
        let mem = &self.process;
        let here = |mem: &Process, at: usize| item(mem, at).filter(|i| same_name(&i.name, place));
        if let Some(i) = self.seen.source.and_then(|at| here(mem, at)) {
            return Some(i);
        }
        let below = |mem: &Process, roots: &[usize]| {
            roots
                .iter()
                .find_map(|&r| item(mem, r)?.find(place).map(|i| i.at))
        };
        let mut at = below(mem, &self.seen.roots);
        if at.is_none() && !self.tree_searched.is_some_and(|t| t.elapsed() < RESEARCH) {
            let began = Instant::now();
            let base = mem.base();
            let vtables: Vec<u64> = (self.vt.tree.iter())
                .map(|&rva| (base + rva as usize) as u64)
                .collect();
            let found = of_classes(mem, &vtables, TREE_ITEMS).concat();
            self.seen.roots = roots(mem, &found);
            at = below(mem, &self.seen.roots);
            tracing::info!(
                place,
                classes = vtables.len(),
                items = found.len(),
                roots = self.seen.roots.len(),
                "rekordbox's browse trees looked for"
            );
            self.search_over("a source's tree", began, at.is_some());
            self.tree_searched = Some(Instant::now());
        }
        self.seen.source = at;
        here(&self.process, at?)
    }

    fn display(&mut self) -> Result<usize, String> {
        if let Some(d) = self.seen.display {
            return Ok(d);
        }
        let rva = self.vt.display.ok_or("rekordbox names no display data")?;
        let at = (self.process.base() + rva as usize) as u64;
        let d = *words(&self.process, at, 1)
            .first()
            .ok_or("rekordbox's display data is not in its heap")?;
        self.seen.display = Some(d);
        Ok(d)
    }

    /// What the decks' players hold, by path: from the players found before
    /// while they are still players, else found again in the heap, at most
    /// once a [`RESEARCH`]; nothing when rekordbox names no players.
    fn held(&mut self) -> HashMap<String, Held> {
        let Some(vt) = self.vt.players else {
            return HashMap::new();
        };
        let (players, states) = &self.seen.players;
        let recent = self
            .players_searched
            .is_some_and(|t| t.elapsed() < RESEARCH);
        // A song whose play is not said: its player has a new state.
        let said = |h: &HashMap<String, Held>| h.values().all(|h| h.playing.is_some());
        if let Some(h) = held(&self.process, players, states)
            .filter(|h| !players.is_empty() && (recent || said(h)))
        {
            return h;
        }
        if recent {
            return HashMap::new();
        }
        let began = Instant::now();
        self.seen.players = players::find(&self.process, vt);
        self.search_over("the decks' players", began, !self.seen.players.0.is_empty());
        self.players_searched = Some(Instant::now());
        let (players, states) = &self.seen.players;
        held(&self.process, players, states).unwrap_or_default()
    }

    /// [`STOPPED`] once the process opened has ended: a rekordbox started
    /// again is another process, read by keys opened afresh.
    fn alive(&self) -> Result<(), String> {
        match self.process.running() {
            true => Ok(()),
            false => Err(STOPPED.into()),
        }
    }

    /// The open list, its objects found again when they no longer show it.
    fn list(&mut self) -> Option<Browser> {
        if let Some(f) = self.seen.found {
            // The same list with nothing in it: a search under way.
            if browser::empty(&self.process, &f) {
                return None;
            }
        }
        if let Some(f) = self
            .seen
            .found
            .filter(|f| browser::current(&self.process, f))
        {
            return browser::read(&self.process, &f);
        }
        if self.searched.is_some_and(|t| t.elapsed() < RESEARCH) {
            return None;
        }
        let began = Instant::now();
        let f = browser::search(&self.process, &self.vt);
        self.search_over("the open list", began, f.is_some());
        self.searched = Some(Instant::now());
        let f = f?;
        self.seen.found = Some(f);
        browser::read(&self.process, &f)
    }
}

impl Drop for LiveKeys {
    fn drop(&mut self) {
        *self.kept.lock().unwrap_or_else(|e| e.into_inner()) = take(&mut self.seen);
    }
}

impl Keys for LiveKeys {
    fn press(&mut self, b: Button) -> Result<(), String> {
        self.alive()?;
        (self.press)(b)
    }

    fn look(&mut self, list: bool) -> Result<Look, String> {
        self.alive()?;
        if self.fruitless > FRUITLESS {
            return Err(format!(
                "rekordbox's memory was searched for {} s and the browser's place not found in it",
                self.fruitless.as_secs()
            ));
        }
        let d = self.display()?;
        let at = place(&self.process, d).ok_or("rekordbox's browse place is unread")?;
        let decks: Vec<Option<(String, String)>> = (1..=DECKS)
            .map(|n| deck_song(&self.process, d, n))
            .collect();
        // Whether a deck plays matters only to a load onto one that holds a
        // song: its players are read only then.
        let held = match decks.iter().any(Option::is_some) {
            true => self.held(),
            false => HashMap::new(),
        };
        let playing = decks
            .iter()
            .map(|s| s.as_ref().and_then(|(t, a)| plays(&held, t, a)))
            .collect();
        let chains = self.chains.iter().take(DECKS as usize);
        let analysed = (chains.clone())
            .map(|c| (self.process.f32_at(&c.bpm)).is_ok_and(|t| BPM_RANGE.contains(&t)))
            .collect();
        let position_ms = chains
            .map(|c| {
                let samples = self.process.i64_at(&c.samples).ok()?;
                Some((samples as f64 / SAMPLE_RATE * 1000.0).round() as i64)
            })
            .collect();
        // Searching the heap for a list costs a second; at the top and in a
        // tree there is none to read.
        let list = match list && in_list(&at) {
            true => self.list().map(|b| Browser {
                playlist: at.clone(),
                ..b
            }),
            false => None,
        };
        let tree = match in_tree(&at) {
            true => self.tree(&at),
            false => None,
        };
        Ok(Look {
            place: at,
            list,
            tree,
            decks,
            playing,
            analysed,
            position_ms,
        })
    }

    fn detailed(&mut self) -> Option<Vec<Listed>> {
        self.list()?;
        listed::listed(&self.process, &self.seen.found?)
    }

    fn listed(&mut self) -> Option<Browser> {
        self.list()
    }

    fn refused(&mut self) -> Option<String> {
        self.refusals.last()
    }

    fn wait(&mut self, ms: u64) {
        thread::sleep(Duration::from_millis(ms));
    }
}
