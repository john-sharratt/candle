//! rekordbox's own keys and memory for the MIDI hands: a key pressed by
//! whatever holds the virtual controller's port — the conductor in the
//! night, the port opened afresh by `zenj browse` — and memory read straight
//! from rekordbox's process, never from a reader's last publishing, so a
//! key's effect is seen within a look.
//!
//! The display data is found once; the list is read only when asked for and
//! the keys are in one (`keys::in_list`), its objects found again when they no longer show
//! it (`browser::current`), at most once a [`RESEARCH`] — while a playlist
//! fetches its rows there is no list to find.

use std::thread;
use std::time::{Duration, Instant};

use super::keys::{in_list, Keys, Look};
use crate::control::Button;
use crate::deck::browser::{self, Browser, Found, Vtables};
use crate::deck::display::{deck_song, place};
use crate::deck::heap::words;
use crate::deck::memory::{Memory, Process};
use crate::deck::reader::EXE;

/// The least time between searches of the heap for the list.
const RESEARCH: Duration = Duration::from_secs(1);
/// The decks whose songs a look carries.
const DECKS: u8 = 2;

/// How a key is pressed.
pub type Press = Box<dyn FnMut(Button) -> Result<(), String> + Send>;

pub struct LiveKeys {
    process: Process,
    vt: Vtables,
    press: Press,
    display: Option<usize>,
    found: Option<Found>,
    searched: Option<Instant>,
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
            found: None,
            searched: None,
        })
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

    /// The open list, its objects found again when they no longer show it.
    fn list(&mut self) -> Option<Browser> {
        if let Some(f) = self.found.filter(|f| browser::current(&self.process, f)) {
            return browser::read(&self.process, &f);
        }
        if self.searched.is_some_and(|t| t.elapsed() < RESEARCH) {
            return None;
        }
        self.searched = Some(Instant::now());
        self.found = browser::search(&self.process, &self.vt);
        browser::read(&self.process, &self.found?)
    }
}

impl Keys for LiveKeys {
    fn press(&mut self, b: Button) -> Result<(), String> {
        (self.press)(b)
    }

    fn look(&mut self, list: bool) -> Result<Look, String> {
        let d = self.display()?;
        let at = place(&self.process, d).ok_or("rekordbox's browse place is unread")?;
        let decks = (1..=DECKS)
            .map(|n| deck_song(&self.process, d, n))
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
        Ok(Look {
            place: at,
            list,
            decks,
        })
    }

    fn wait(&mut self, ms: u64) {
        thread::sleep(Duration::from_millis(ms));
    }
}
