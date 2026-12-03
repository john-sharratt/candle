//! rekordbox's own keys and memory for the MIDI hands: a key pressed by
//! whatever holds the virtual controller's port — the conductor in the
//! night, the port opened afresh by `zenj browse` — and memory read straight
//! from rekordbox's process, never from a reader's last publishing, so a
//! key's effect is seen within a look.
//!
//! The display data is found once; the list is read only when asked for and
//! the keys are in one (`keys::in_list`), from the track list open there
//! ([`OpenList`]). The track lists are searched for in the heap while none
//! is known — first away from any list, so the rows they held before are
//! seen — and when none known is open, at most once a [`RESEARCH`]: while a
//! playlist fetches its rows there is no list to find. In a source's tree
//! the tree is read from the source's item (`deck::tree`), a walk of
//! pointers; the trees' roots are searched for in the heap only when it is
//! not found.

use std::thread;
use std::time::{Duration, Instant};

use super::keys::{in_list, in_tree, Keys, Look};
use super::open_list::OpenList;
use crate::control::Button;
use crate::deck::browser::{self, Browser, Found, Vtables};
use crate::deck::display::{deck_song, place};
use crate::deck::heap::words;
use crate::deck::memory::{Memory, Process};
use crate::deck::reader::EXE;
use crate::deck::tree::{item, roots, same_name, Item};

/// The least time between searches of the heap for the list or the tree.
const RESEARCH: Duration = Duration::from_secs(1);
/// The most objects of each tree item class looked for.
const TREE_ITEMS: usize = 512;
/// The decks whose songs a look carries.
const DECKS: u8 = 2;

/// How a key is pressed.
pub type Press = Box<dyn FnMut(Button) -> Result<(), String> + Send>;

pub struct LiveKeys {
    process: Process,
    vt: Vtables,
    press: Press,
    display: Option<usize>,
    lists: OpenList,
    searched: Option<Instant>,
    /// The browse trees' roots, as last searched for.
    roots: Vec<usize>,
    tree_searched: Option<Instant>,
    /// The item of the source whose tree was last read.
    source: Option<usize>,
}

impl LiveKeys {
    /// rekordbox's running process, its browser's classes `vt`, keys pressed
    /// by `press`.
    pub fn open(vt: Vtables, press: Press) -> Result<LiveKeys, String> {
        Ok(LiveKeys {
            process: Process::open(EXE).map_err(|e| e.to_string())?,
            vt,
            press,
            display: None,
            lists: OpenList::default(),
            searched: None,
            roots: Vec::new(),
            tree_searched: None,
            source: None,
        })
    }

    /// The tree of the source named `place`: from its item found before
    /// while it is still that source's, else found again below the tree's
    /// roots — themselves searched for in the heap afresh, at most once a
    /// [`RESEARCH`], when none holds it.
    fn tree(&mut self, place: &str) -> Option<Item> {
        let mem = &self.process;
        let here = |at: usize| item(mem, at).filter(|i| same_name(&i.name, place));
        if let Some(i) = self.source.and_then(here) {
            return Some(i);
        }
        let below = |roots: &[usize]| {
            roots
                .iter()
                .find_map(|&r| item(mem, r)?.find(place).map(|i| i.at))
        };
        let mut at = below(&self.roots);
        if at.is_none() && !self.tree_searched.is_some_and(|t| t.elapsed() < RESEARCH) {
            self.tree_searched = Some(Instant::now());
            let base = mem.base();
            let objects: Vec<usize> = self
                .vt
                .tree
                .iter()
                .flat_map(|&rva| words(mem, (base + rva as usize) as u64, TREE_ITEMS))
                .collect();
            self.roots = roots(mem, &objects);
            at = below(&self.roots);
        }
        self.source = at;
        here(at?)
    }

    fn display(&mut self) -> Result<usize, String> {
        if let Some(d) = self.display {
            return Ok(d);
        }
        let rva = self.vt.display.ok_or("rekordbox names no display data")?;
        let at = (self.process.base() + rva as usize) as u64;
        let d = *words(&self.process, at, 1)
            .first()
            .ok_or("rekordbox's display data is not in its heap")?;
        self.display = Some(d);
        Ok(d)
    }

    /// The track lists searched for in the heap, at most once a
    /// [`RESEARCH`]; whether they were.
    fn search(&mut self) -> bool {
        if self.searched.is_some_and(|t| t.elapsed() < RESEARCH) {
            return false;
        }
        self.searched = Some(Instant::now());
        self.lists
            .learn(browser::search_all(&self.process, &self.vt));
        true
    }

    /// The keys at `place`: the lists' marks taken there, the lists
    /// searched for first away from any list.
    fn mark(&mut self, place: &str) {
        let list = in_list(place);
        if !list && !self.lists.knows() {
            self.search();
        }
        let mem = &self.process;
        self.lists
            .at(place, list, &|f: &Found| browser::mark(mem, f));
    }

    /// The list open at `place`, the lists searched for again when none
    /// known is.
    fn list(&mut self, place: &str) -> Option<Browser> {
        let open = |o: &OpenList, mem: &Process| {
            o.open(place, &|f| browser::current(mem, f), &|f| {
                browser::mark(mem, f)
            })
        };
        let f = match open(&self.lists, &self.process) {
            Some(f) => f,
            None if self.search() => open(&self.lists, &self.process)?,
            None => return None,
        };
        browser::read(&self.process, &f)
    }
}

impl Keys for LiveKeys {
    fn press(&mut self, b: Button) -> Result<(), String> {
        (self.press)(b)
    }

    fn look(&mut self, list: bool) -> Result<Look, String> {
        let d = self.display()?;
        let at = place(&self.process, d).ok_or("rekordbox's browse place is unread")?;
        self.mark(&at);
        let decks = (1..=DECKS)
            .map(|n| deck_song(&self.process, d, n))
            .collect();
        // Searching the heap for a list costs a second; at the top and in a
        // tree there is none to read.
        let list = match list && in_list(&at) {
            true => self.list(&at).map(|b| Browser {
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
        })
    }

    fn wait(&mut self, ms: u64) {
        thread::sleep(Duration::from_millis(ms));
    }
}
