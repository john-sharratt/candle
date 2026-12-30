//! The virtual controller's browse keys as hands (§6.2, §6.4), steered by
//! rekordbox's memory: every key pressed is checked there, and pressed again
//! when it did not show.
//!
//! The browse keys move through levels (`deck::display`): the top, where up
//! and down choose a source; a source's tree, where up and down open the
//! playlist above or below at once; a playlist's list, where they move the
//! selection. Forward goes down a level — on a folder it opens or closes it
//! in place — and back up one.
//!
//! In a tree and in a list memory shows where the cursor is (`deck::tree`,
//! `deck::browser`), so the cursor is *driven*: memory looked at every few
//! milliseconds, the rows still to go counted each time, and a key pressed
//! whenever fewer than three are on their way — the cursor never more than
//! that past, a press lost made up as soon as it shows nothing. A closed
//! folder the playlist is in is reached and opened on the way; a playlist
//! the tree's tab in memory lacks is looked for in its other tab. At the
//! top nothing shows the source under the cursor, so a source is found by
//! *peeking*: forward into it, read its name, back out, and move on; at the
//! end, the other way. Where each lies is remembered, so the next time it is
//! a walk and one peek.
//!
//! Every tree looked at and every list read goes into the inventory
//! (`scenario::inventory`); a survey reads each playlist of a source into it.
//!
//! A load ("load to deck *n*") takes the selected row, and is done when the
//! deck's screen shows the song. A deck that plays is never loaded: its
//! player's state is in memory (`deck::players`), and a deck holding a song
//! whose play is not known is refused as well.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::goal::{Goal, Song};
use super::hands::Hands;
use super::inventory::Inventory;
use super::keys::{in_list, Keys, Look, STOPPED};
use super::target::{pick, Target};
use crate::control::{Button, Control};
use crate::deck::browser::{Browser, Row};
use crate::deck::display::TOP;
use crate::deck::listed::Listed;
use crate::deck::mixes::{is_song, row_of};
use crate::deck::tree::{route, same_name, Item, Route};
use crate::library::streams::{service_of, stream_id};
use crate::next::Source;
use crate::rekordbox::screen::drive::Fault;
use crate::rekordbox::spotify_log::newly;

/// How often memory is looked at while a key's effect is waited for.
const POLL_MS: u64 = 50;
/// How long a key's effect may take to show in memory.
const SHOWS_MS: u64 = 1500;
/// How long forward may take to show it entered: pressed once, it is given
/// longer than a key that is pressed again.
const ENTERS_MS: u64 = 2500;
/// How long a load may take to show on its deck.
const LOAD_SHOWS_MS: u64 = 4000;
/// How long a track loaded may take to be analysed: a stream is fetched
/// whole first.
const ANALYSED_MS: u64 = 30_000;
/// How long an opened playlist may take to fetch its rows: the first after
/// rekordbox opens showed none after 30 s (BlackWorld, 2026-12-23).
const ROWS_MS: u64 = 60_000;
/// How long a playlist found open may take to show a song before it is
/// opened afresh.
const AFRESH_MS: u64 = 8000;
/// How long a folder just opened may take to make its items.
const ITEMS_MS: u64 = 8000;
/// How long the next page of a playlist's rows may take after the last: a
/// long one comes in by pages, 20 rows every 10 s just after rekordbox opens
/// (BlackWorld, 2026-12-23).
const PAGE_MS: u64 = 20_000;
/// How long a move is let settle where memory does not show it.
const SETTLE_MS: u64 = 300;
/// The most presses on their way that memory has not shown yet: a batch of
/// them overshoots, or — 68 rows up Spotify's tree at once — takes the keys
/// out of the tree (BlackWorld, 2026-12-03).
const AHEAD: i64 = 3;
/// How often memory is looked at while the cursor is driven.
const DRIVE_POLL_MS: u64 = 10;
/// How long presses on their way may show nothing before they are taken
/// for lost.
const LOST_MS: u64 = 500;
/// The longest the tree's cursor is waited for to come to rest.
const REST_MS: u64 = 2000;
/// Presses beyond the rows to go before a drive is given up.
const SPARE: u64 = 40;
/// The same, driving past a tree's edge to its other tab: an edge with
/// none past it does not move, and is soon left for the other.
const EDGE_SPARE: u64 = 2;
/// Drives begun afresh before the way is given up: TIDAL's playlists are
/// four on — Tidal opened, My Collection reached and opened, Playlists
/// reached and opened, perhaps twice, and the playlist reached.
const ROUNDS: u32 = 16;
/// How long before a tree that lacks the playlist is looked at again.
const SHOWS_POLL_MS: u64 = 100;
/// How long an opened playlist's rows stay as they are before they are
/// taken for fetched: they come in from the service in parts.
const ROWS_STEADY_MS: u64 = 300;
/// The most items a survey tries: Spotify's Made to DJ is some 140, its
/// folders and their playlists (BlackWorld, 2026-12-03).
const SURVEY_ITEMS: usize = 600;
/// Presses of a key whose effect does not show before it is given up.
const PRESSES: u32 = 3;
/// Presses of back before it is given up: in a source's tree back may take
/// the cursor up its nodes before it leaves (BlackWorld, 2026-12-03: three
/// backs in 4.5 s did not leave Cloud Export's tree, one more later did).
const BACKS: u32 = 6;
/// The most levels climbed: a list, its tree, the top.
const LEVELS: usize = 4;
/// The most items of a level scanned through.
const ITEMS: usize = 120;

/// Where a level's items lie, counted from where the cursor was first.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Places {
    /// Where the cursor is.
    at: i64,
    /// Where each item seen lies.
    of: HashMap<String, i64>,
}

/// The browse keys as hands.
pub struct MidiHands<K: Keys> {
    pub keys: K,
    /// Each level's items, by the level's name.
    places: HashMap<String, Places>,
    /// The last list seen: the place it was read at, and its rows.
    seen: Option<(String, Vec<Row>)>,
    /// What the browser holds, added to as trees are seen and lists read.
    pub inventory: Arc<Mutex<Inventory>>,
}

/// What a survey read of each playlist, by name: its rows' count, or why
/// none were read.
pub type Surveyed = Vec<(String, Result<usize, Fault>)>;

/// What forward did on an item of a tree.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Entered {
    /// Into its list: a playlist.
    List,
    /// Opened in place: a folder, its items' names.
    Folder(Vec<String>),
}

/// Now, in milliseconds since 1970.
/// Why a song a search did not bring is not loaded.
pub const ABSENT: &str = "none of the search's results is this recording";
/// What a search that brought no results is said as.
pub const NOTHING: &str = "the search, which brought no results,";
/// How long a search is given, and how long its results stay as they are
/// before a song not among them is taken as absent.
const SEARCH_MS: u64 = 20_000;
const RESULTS_STEADY_MS: u64 = 3000;
/// How long results read whole hold still: their lengths are waited for after.
const LISTED_STEADY_MS: u64 = 1000;
/// How long the results' lengths are given to come in, after the results.
const LENGTHS_MS: u64 = 8000;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Where `source`'s library is in its tree, from the source's item: the
/// items a survey reads below. All of Spotify's, both its tabs; TIDAL's My
/// Collection — the rest of its tree is TIDAL's catalogue, each genre and
/// mood a folder of albums and playlists without end (BlackWorld,
/// 2026-12-03).
fn library(source: Source) -> &'static [&'static str] {
    match source {
        Source::Spotify => &[],
        Source::Tidal => &["My Collection"],
    }
}

/// The source named `name`.
fn source_named(name: &str) -> Option<Source> {
    [Source::Spotify, Source::Tidal]
        .into_iter()
        .find(|s| same_name(s.name(), name))
}

/// What a key or a look failed at, as a fault: rekordbox gone mid-routine
/// is its not running, which ends the routine (`docs/zenj_scenarios.md`,
/// 59); anything else, the keys not worked.
fn fault(why: String) -> Fault {
    match why == STOPPED {
        true => Fault::NotRunning(why),
        false => Fault::Ui(why),
    }
}

/// Whether deck `deck` may be loaded, as `l` shows it: never one that plays,
/// or that holds a song whose play its player does not say.
fn free(l: &Look, deck: u8) -> Result<(), Fault> {
    let Some((title, artist)) = l.deck(deck) else {
        return Ok(());
    };
    let why = match l.plays(deck) {
        Some(false) => return Ok(()),
        Some(true) => "plays",
        None => "holds a song whose play its player does not say",
    };
    Err(Fault::Refused(format!(
        "deck {deck} {why} ({artist} — {title}): a deck on air is never loaded"
    )))
}

/// Whether `rows` are another service's than `source`'s, as their paths name
/// it: two services may each hold a playlist of one name.
fn foreign(rows: &[Row], source: Source) -> bool {
    let named = rows.iter().find_map(|r| service_of(&r.path));
    named.is_some_and(|s| s != source)
}

impl<K: Keys> MidiHands<K> {
    pub fn new(keys: K, inventory: Arc<Mutex<Inventory>>) -> MidiHands<K> {
        MidiHands {
            keys,
            places: HashMap::new(),
            seen: None,
            inventory,
        }
    }

    fn inventory(&self) -> MutexGuard<'_, Inventory> {
        self.inventory.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// rekordbox's memory; the open list with it when `list`, kept as the
    /// last seen; a source's tree in it added to the inventory.
    fn look(&mut self, list: bool) -> Result<Look, Fault> {
        let l = self.keys.look(list).map_err(fault)?;
        if let Some(b) = &l.list {
            self.seen = Some((l.place.clone(), b.rows.clone()));
        }
        if let (Some(t), Some(s)) = (&l.tree, source_named(&l.place)) {
            self.inventory().saw_tree(s, t);
        }
        Ok(l)
    }

    fn press(&mut self, b: Button) -> Result<(), Fault> {
        self.keys.press(b).map_err(fault)
    }

    /// The look in which `shown` holds, looked for over `within`
    /// milliseconds, with the list when `list`; none when it never does.
    fn shows(
        &mut self,
        within: u64,
        list: bool,
        shown: &dyn Fn(&Look) -> bool,
    ) -> Result<Option<Look>, Fault> {
        let mut waited = 0;
        loop {
            let l = self.look(list)?;
            if shown(&l) {
                return Ok(Some(l));
            }
            if waited >= within {
                return Ok(None);
            }
            self.keys.wait(POLL_MS);
            waited += POLL_MS;
        }
    }

    /// `b` pressed until `shown` holds within `within` of a press, at most
    /// [`PRESSES`] times: a press lost on its way is pressed again.
    fn press_until(
        &mut self,
        b: Button,
        within: u64,
        list: bool,
        shown: &dyn Fn(&Look) -> bool,
    ) -> Result<Look, Fault> {
        self.press_times(b, PRESSES, within, list, shown)
    }

    /// As [`Self::press_until`], at most `times` presses.
    fn press_times(
        &mut self,
        b: Button,
        times: u32,
        within: u64,
        list: bool,
        shown: &dyn Fn(&Look) -> bool,
    ) -> Result<Look, Fault> {
        for _ in 0..times {
            self.press(b)?;
            if let Some(l) = self.shows(within, list, shown)? {
                return Ok(l);
            }
        }
        Err(Fault::NoEffect(format!(
            "{} pressed {times} times",
            Control::Button(b)
        )))
    }

    /// Back from `from` to the level above: in a tree, back may first take
    /// the cursor up its nodes, so it is pressed up to [`BACKS`] times.
    fn back_from(&mut self, from: &str) -> Result<Look, Fault> {
        self.press_times(Button::BrowseBack, BACKS, SHOWS_MS, false, &|l| {
            l.place != from
        })
    }

    /// Back from an item of `level` to `level`.
    fn leave(&mut self, level: &str) -> Result<(), Fault> {
        self.press_times(Button::BrowseBack, BACKS, SHOWS_MS, false, &|l| {
            l.place == level
        })
        .map(|_| ())
    }

    /// Forward from `level` into the item under the cursor: its name; none
    /// when forward shows nothing there. Pressed once, not again as a key
    /// lost: on a folder forward opens or closes it in place (BlackWorld,
    /// 2026-12-03), so forward is pressed a second time to leave the folder
    /// as it was, its items where they were.
    fn enter(&mut self, level: &str) -> Result<Option<String>, Fault> {
        match self.press_times(Button::BrowseForward, 1, ENTERS_MS, false, &|l| {
            l.place != level
        }) {
            Ok(l) => Ok(Some(l.place)),
            Err(Fault::NoEffect(_)) => {
                self.press(Button::BrowseForward)?;
                self.keys.wait(SETTLE_MS);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// Up level by level until at `stop` or the top: where it stopped.
    fn climb(&mut self, stop: &str) -> Result<String, Fault> {
        let mut place = self.look(false)?.place;
        for _ in 0..LEVELS {
            if same_name(&place, stop) || place == TOP {
                return Ok(place);
            }
            place = self.back_from(&place)?.place;
        }
        Err(Fault::NotFound(format!(
            "the top of the browser, from {place}"
        )))
    }

    /// The item under the cursor at `level` peeked: `Ok` when it is
    /// `target`, left inside it; else its name, the cursor at `level` again.
    fn peek(&mut self, level: &str, target: &str) -> Result<Result<(), Option<String>>, Fault> {
        let name = self.enter(level)?;
        tracing::info!(level, target, item = ?name, "midi hands: peeked");
        // By name as shown: the top names TIDAL "Tidal" (BlackWorld,
        // 2026-12-03).
        if name.as_deref().is_some_and(|n| same_name(n, target)) {
            return Ok(Ok(()));
        }
        if name.is_some() {
            self.leave(level)?;
        }
        Ok(Err(name))
    }

    /// `by` items down (up, below zero) at `level`, each move let settle.
    fn walk(&mut self, by: i64) -> Result<(), Fault> {
        let b = match by > 0 {
            true => Button::BrowseDown,
            false => Button::BrowseUp,
        };
        for _ in 0..by.unsigned_abs() {
            self.press(b)?;
            self.keys.wait(SETTLE_MS);
        }
        Ok(())
    }

    /// The cursor driven by memory: `rows` says, of each look, how many
    /// rows down (up, below zero) the cursor still has to go — none when
    /// the look is no longer one it counts in. Memory is looked at every
    /// [`DRIVE_POLL_MS`]; a key is pressed whenever fewer than [`AHEAD`]
    /// presses are on their way and fewer than the rows to go, so the
    /// cursor never runs more than that past. Presses that show nothing
    /// for [`LOST_MS`] are taken for lost. The last look: at the place,
    /// out of `rows`' count, or given up after `spare` presses more than
    /// the rows there were to go.
    fn drive(
        &mut self,
        list: bool,
        spare: u64,
        rows: &dyn Fn(&Look) -> Option<i64>,
    ) -> Result<Look, Fault> {
        let (mut last, mut ahead, mut idle, mut pressed) = (None::<i64>, 0i64, 0, 0u64);
        let mut budget = None;
        loop {
            let l = self.look(list)?;
            let Some(to) = rows(&l) else {
                return Ok(l);
            };
            let budget = *budget.get_or_insert(to.unsigned_abs() + spare);
            if let Some(was) = last {
                // From the place, any move is a press on its way landing.
                let moved = match was {
                    0 => to.abs(),
                    _ => (was - to) * was.signum(),
                };
                if moved != 0 {
                    idle = 0;
                }
                // Past the place: what is still on its way runs further past.
                ahead = match was == 0 || to == 0 || to.signum() == was.signum() {
                    true => (ahead - moved).max(0),
                    false => 0,
                };
            }
            last = Some(to);
            // At the place, done once nothing is on its way to take it past.
            if to == 0 && (ahead == 0 || idle >= LOST_MS) {
                return Ok(l);
            }
            if to != 0 && ahead < AHEAD.min(to.abs()) {
                if pressed >= budget {
                    return Ok(l);
                }
                let b = match to > 0 {
                    true => Button::BrowseDown,
                    false => Button::BrowseUp,
                };
                self.press(b)?;
                (ahead, idle, pressed) = (ahead + 1, 0, pressed + 1);
                continue;
            }
            self.keys.wait(DRIVE_POLL_MS);
            idle += DRIVE_POLL_MS;
            if idle >= LOST_MS {
                (ahead, idle) = (0, 0);
            }
        }
    }

    /// In `source`'s tree, its cursor on the item at `path` (`route`):
    /// driven there by the rows memory shows between them (`drive`); a
    /// closed folder on the way opened, and the source's other tab passed
    /// into when the tab memory holds has no such item. A folder just opened
    /// whose items are not made yet is given [`ITEMS_MS`] to make them before
    /// forward is pressed on it again, which would close it.
    fn reach_playlist(&mut self, source: Source, path: &[String]) -> Result<(), Fault> {
        let name = source.name();
        let path: Vec<&str> = path.iter().map(String::as_str).collect();
        let path = path.as_slice();
        let playlist = path.join("/");
        let playlist = playlist.as_str();
        let (mut switched, mut missing, mut opened) = (false, false, false);
        // The item under the cursor, and whether its items show.
        let on = |t: &Item| {
            let rows = t.rows();
            let r = rows.get(t.cursor()?)?;
            Some((r.name.clone(), r.shows_children()))
        };
        for _ in 0..ROUNDS {
            let l = self.look(false)?;
            if !same_name(&l.place, name) {
                // The keys are out of the tree: back into it.
                tracing::info!(place = %l.place, "midi hands: back to the tree");
                self.source(source)?;
                continue;
            }
            let Some(tree) = l.tree else {
                return Err(Fault::NotFound(format!("{name}'s tree in memory")));
            };
            let way = route(&tree, path);
            tracing::info!(playlist, ?way, "midi hands: in the tree");
            let first_missing = way == Route::Missing && !missing;
            missing = way == Route::Missing;
            let moved = |n: &Look| {
                n.tree
                    .as_ref()
                    .is_some_and(|t| route(t, path) != Route::Open)
            };
            match way {
                Route::At => return Ok(()),
                // A tree read as it is made anew may lack it a moment.
                Route::Missing if first_missing => self.keys.wait(SHOWS_POLL_MS),
                Route::Missing if !switched => {
                    switched = true;
                    self.switch_tab(&tree)?;
                }
                Route::Missing => return Err(Fault::NotFound(format!("\"{playlist}\" in {name}"))),
                // Opened, its items still to be made.
                Route::Open if opened && on(&tree).is_some_and(|(_, open)| open) => {
                    opened = false;
                    self.shows(ITEMS_MS, false, &moved)?;
                }
                Route::Open => {
                    let was = on(&tree);
                    self.press(Button::BrowseForward)?;
                    opened = true;
                    let changed =
                        |n: &Look| moved(n) || n.tree.as_ref().is_some_and(|t| on(t) != was);
                    self.shows(SHOWS_MS, false, &changed)?;
                }
                Route::Move(_) => {
                    let rows = |n: &Look| match route(n.tree.as_ref()?, path) {
                        _ if !same_name(&n.place, name) => None,
                        Route::Move(by) => Some(by),
                        Route::At => Some(0),
                        Route::Open | Route::Missing => None,
                    };
                    opened = false;
                    self.drive(false, SPARE, &rows)?;
                }
            }
        }
        Err(Fault::NoEffect(format!(
            "\"{playlist}\" in {name}: not reached in {ROUNDS} drives"
        )))
    }

    /// The other tab of a source whose tree, `tree`, holds one tab at a
    /// time — Spotify's Your Library and Made to DJ: past the tree's nearer
    /// edge, its top or its end, else past the other. The keys pass from one
    /// tab to the other there, the cursor where that tab last had it
    /// (BlackWorld, 2026-12-03), and come to rest before anything is read
    /// of it. Nothing happens in a tree of one tab.
    fn switch_tab(&mut self, tree: &Item) -> Result<(), Fault> {
        let first = |t: &Item| t.children.first().map(|c| c.name.clone());
        let shown = first(tree);
        // Row 0 is the source's own, never under the cursor.
        let at = |t: &Item| t.cursor().unwrap_or(1) as i64;
        let (to_top, to_end) = (at(tree), tree.rows().len() as i64 - at(tree));
        // The nearer edge first.
        let edges = match to_end < to_top {
            true => [false, true],
            false => [true, false],
        };
        for up in edges {
            // The rows to just past the top, or the end; none once the
            // other tab shows.
            let past = |n: &Look| {
                let t = n.tree.as_ref()?;
                if first(t) != shown {
                    return None;
                }
                Some(if up {
                    -at(t)
                } else {
                    t.rows().len() as i64 - at(t)
                })
            };
            let l = self.drive(false, EDGE_SPARE, &past)?;
            if past(&l).is_none() {
                // Presses still on their way land in the tab passed into.
                return self.rest();
            }
        }
        Ok(())
    }

    /// The tree's cursor come to rest: looked at until it stays on one item
    /// for [`LOST_MS`], as presses on their way land within that, or for
    /// [`REST_MS`] at most.
    fn rest(&mut self) -> Result<(), Fault> {
        let on = |l: &Look| {
            let t = l.tree.as_ref()?;
            t.cursor().map(|i| t.rows()[i].name.clone())
        };
        let (mut last, mut still, mut waited) = (None, 0, 0);
        while still < LOST_MS && waited < REST_MS {
            let now = on(&self.look(false)?);
            match now == last {
                true => still += DRIVE_POLL_MS,
                false => (last, still) = (now, 0),
            }
            self.keys.wait(DRIVE_POLL_MS);
            waited += DRIVE_POLL_MS;
        }
        Ok(())
    }

    /// From the tree's cursor on `playlist` into its list.
    fn enter_list(&mut self, playlist: &str) -> Result<(), Fault> {
        if same_name(&self.look(false)?.place, playlist) {
            return Ok(());
        }
        self.press_until(Button::BrowseForward, ENTERS_MS, false, &|l| {
            same_name(&l.place, playlist)
        })
        .map(|_| ())
    }

    /// `source`'s `playlist`, its list entered: reached by the folders the
    /// inventory has it in.
    fn playlist(&mut self, source: Source, playlist: &str) -> Result<(), Fault> {
        self.source(source)?;
        let path = self.inventory().path(source, playlist);
        self.reach_playlist(source, &path)?;
        self.enter_list(playlist)
    }

    /// Into `target`, an item of `level`, from `level`: by the way
    /// remembered and one peek, else by scanning.
    fn find(&mut self, level: &str, target: &str) -> Result<(), Fault> {
        let known = self
            .places
            .get(level)
            .and_then(|p| Some((p.at, *p.of.get(target)?)));
        if let Some((at, to)) = known {
            self.walk(to - at)?;
            if let Some(p) = self.places.get_mut(level) {
                p.at = to;
            }
            match self.peek(level, target)? {
                Ok(()) => return Ok(()),
                // Not where it was: the level is learned again.
                Err(_) => {
                    self.places.remove(level);
                }
            }
        }
        self.scan(level, target)
    }

    /// Into `target` by peeking at each item of `level` in turn, down to
    /// its end and then up; every item's place remembered on the way.
    fn scan(&mut self, level: &str, target: &str) -> Result<(), Fault> {
        let Places { at, mut of } = self.places.remove(level).unwrap_or_default();
        let mut pos = at;
        let outcome = 'scan: {
            let mut last = match self.peek(level, target) {
                Err(e) => break 'scan Err(e),
                Ok(Ok(())) => {
                    of.insert(target.into(), pos);
                    break 'scan Ok(());
                }
                Ok(Err(n)) => n,
            };
            if let Some(n) = &last {
                of.insert(n.clone(), pos);
            }
            let first = last.clone();
            let (start, mut step, mut turned, mut retried) = (pos, 1i64, false, false);
            for _ in 0..ITEMS * 2 {
                if let Err(e) = self.walk(step) {
                    break 'scan Err(e);
                }
                let name = match self.peek(level, target) {
                    Err(e) => break 'scan Err(e),
                    Ok(Ok(())) => {
                        pos += step;
                        of.insert(target.into(), pos);
                        break 'scan Ok(());
                    }
                    Ok(Err(n)) => n,
                };
                if name == last {
                    // Not moved: a press lost, pressed again — or the end. A
                    // folder next to a folder reads the same, and ends it.
                    if !retried {
                        retried = true;
                        continue;
                    }
                    if turned {
                        break;
                    }
                    // The end: back past what was seen, then on the other way.
                    turned = true;
                    retried = false;
                    if let Err(e) = self.walk(start - pos) {
                        break 'scan Err(e);
                    }
                    pos = start;
                    step = -1;
                    last = first.clone();
                    continue;
                }
                retried = false;
                pos += step;
                if let Some(n) = &name {
                    of.insert(n.clone(), pos);
                }
                last = name;
            }
            Err(Fault::NotFound(format!("\"{target}\" in {level}")))
        };
        self.places
            .insert(level.to_string(), Places { at: pos, of });
        outcome
    }

    /// The browser in `source`'s tree.
    fn source(&mut self, source: Source) -> Result<(), Fault> {
        let name = source.name();
        match self.climb(name)? {
            p if same_name(&p, name) => Ok(()),
            _ => self.find(TOP, name),
        }
    }

    /// Whether `source`'s `playlist` is open, and not another service's of
    /// that name.
    fn stands_on(&mut self, source: Source, playlist: &str) -> Result<bool, Fault> {
        if !same_name(&self.look(false)?.place, playlist) {
            return Ok(false);
        }
        let list = self.look(true)?.list;
        Ok(!list.is_some_and(|b| foreign(&b.rows, source)))
    }

    /// Whether `source`'s `playlist`, open, comes to hold `song` within `within`,
    /// while its rows are fetched.
    fn rows_hold(
        &mut self,
        source: Source,
        playlist: &str,
        song: &Song,
        within: u64,
    ) -> Result<bool, Fault> {
        let held = |l: &Look| {
            same_name(&l.place, playlist)
                && l.list
                    .as_ref()
                    .filter(|b| !foreign(&b.rows, source))
                    .is_some_and(|b| row_of(&b.rows, &song.title, &song.artists).is_some())
        };
        Ok(self.shows(within, true, &held)?.is_some())
    }

    /// `source`'s `playlist` open, its list holding `song`: opened afresh —
    /// off it and back in the tree — when it is open without the song, as
    /// a playlist is fetched from its service as it opens.
    fn holds(&mut self, source: Source, playlist: &str, song: &Song) -> Result<(), Fault> {
        if self.stands_on(source, playlist)? {
            if self.rows_hold(source, playlist, song, AFRESH_MS)? {
                return Ok(());
            }
            let place = self.look(false)?.place;
            self.back_from(&place)?;
            self.walk(1)?;
            self.walk(-1)?;
        }
        self.playlist(source, playlist)?;
        match self.rows_hold(source, playlist, song, ROWS_MS)? {
            true => Ok(()),
            false => Err(Fault::NotFound(format!("\"{}\" on {playlist}", song.title))),
        }
    }

    /// `source`'s `playlist` open: its rows, once fetched.
    ///
    /// The place names a playlist entered before its rows are in: until
    /// they are, memory holds the list before it — and a load takes from
    /// that. So the rows are taken once they are not the last list's seen
    /// under another name, and have stayed as they are for
    /// [`ROWS_STEADY_MS`], as they come in from the service in parts.
    pub fn open(&mut self, source: Source, playlist: &str) -> Result<Vec<Row>, Fault> {
        // Taken before going: once there, the old rows read under the new name.
        let before = self.before(playlist);
        if !self.stands_on(source, playlist)? {
            self.playlist(source, playlist)?;
        }
        self.fetched(source, playlist, before)
    }

    /// The rows of the last list seen, when it was not `playlist`'s: what
    /// memory holds under `playlist`'s name until its own rows are in.
    fn before(&self, playlist: &str) -> Option<Vec<Row>> {
        self.seen
            .clone()
            .filter(|(p, _)| !same_name(p, playlist))
            .map(|(_, rows)| rows)
    }

    /// The rows of `source`'s `playlist`, its list entered: once not
    /// `before` and steady (`open`), kept in the inventory.
    fn fetched(
        &mut self,
        source: Source,
        playlist: &str,
        before: Option<Vec<Row>>,
    ) -> Result<Vec<Row>, Fault> {
        // Bounded by the clock as well as the waits: a list memory does not
        // hold is searched for in the heap, a second or more a look.
        let start = Instant::now();
        let (mut last, mut still, mut waited) = (None::<Vec<Row>>, 0, 0);
        while waited < ROWS_MS && start.elapsed() < Duration::from_millis(ROWS_MS) {
            let l = self.look(true)?;
            let rows = l
                .list
                .map(|b| b.rows)
                .filter(|r| same_name(&l.place, playlist) && !r.is_empty())
                .filter(|r| before.as_ref() != Some(r) && !foreign(r, source));
            match (rows, &last) {
                (Some(r), Some(was)) if &r == was => {
                    if still >= ROWS_STEADY_MS {
                        self.inventory().read(source, playlist, r.clone(), now_ms());
                        return Ok(r);
                    }
                    still += POLL_MS;
                }
                (r, _) => (last, still) = (r, 0),
            }
            self.keys.wait(POLL_MS);
            waited += POLL_MS;
        }
        Err(Fault::NotFound(format!("the rows of {playlist}")))
    }

    /// `song`'s row selected in the open list: the rows to it counted from
    /// the selection memory shows and pressed in a burst, until it shows
    /// there; from the tree, into the list first.
    fn select(&mut self, song: &Song) -> Result<(), Fault> {
        let l = self.look(false)?;
        if l.place == TOP {
            return Err(Fault::NotFound("a list: the browser is at its top".into()));
        }
        if !in_list(&l.place) {
            let from = l.place.clone();
            self.press_until(Button::BrowseForward, SHOWS_MS, false, &|n| n.place != from)?;
        }
        let place = self.look(false)?.place;
        let read = |n: &Look| n.place == place && n.list.is_some();
        let Some(mut l) = self.shows(ROWS_MS, true, &read)? else {
            return Err(Fault::NotFound(format!("the list of {place}")));
        };
        let rows = l.list.as_ref().map(|b| b.rows.clone()).unwrap_or_default();
        let Some(want) = row_of(&rows, &song.title, &song.artists) else {
            return Err(Fault::NotFound(format!("\"{}\" on {place}", song.title)));
        };
        // With none selected, the first down selects the first row.
        let rows = |n: &Look| match n.list.as_ref().map(|b| b.selected) {
            _ if n.place != place => None,
            Some(Some(s)) => Some(want as i64 - s as i64),
            Some(None) => Some(want as i64 + 1),
            None => None,
        };
        for _ in 0..ROUNDS {
            if l.place != place {
                // The keys left the list: a move now would open playlists.
                return Err(Fault::NoEffect(format!(
                    "the keys left {place} for {}",
                    l.place
                )));
            }
            match rows(&l) {
                Some(0) => return Ok(()),
                // The list unread a moment, as it is made anew.
                None => {
                    self.keys.wait(POLL_MS);
                    l = self.look(true)?;
                }
                Some(_) => l = self.drive(true, SPARE, &rows)?,
            }
        }
        Err(Fault::NoEffect(format!(
            "\"{}\" on {place}: not selected in {ROUNDS} drives",
            song.title
        )))
    }

    /// The song `target` names loaded to `deck`, by the keys alone: its
    /// playlist opened, its row picked from the rows memory shows, selected
    /// and loaded. The row loaded.
    pub fn load_target(&mut self, target: &Target, deck: u8) -> Result<Row, Fault> {
        let rows = self.open(target.source, &target.playlist)?;
        let row = self.arriving(target, rows)?;
        let song = Song {
            title: row.title.clone(),
            artists: vec![row.artist.clone()],
        };
        self.select(&song)?;
        self.load(deck, &song)?;
        Ok(row)
    }

    /// The row `target` names among `rows`, its playlist's as opened, or
    /// among those still coming in: waited for as long as they grow, each
    /// page within [`PAGE_MS`] of the last.
    fn arriving(&mut self, target: &Target, rows: Vec<Row>) -> Result<Row, Fault> {
        let holds = |rows: &[Row]| pick(rows, &target.song).is_ok();
        let rows = self.grown(target.source, &target.playlist, rows, &holds)?;
        pick(&rows, &target.song)
            .cloned()
            .map_err(|e| Fault::NotFound(format!("{target}: {e}")))
    }

    /// Every row of `source`'s `playlist`: opened, and its pages waited for
    /// until no more come.
    pub fn every_row(&mut self, source: Source, playlist: &str) -> Result<Vec<Row>, Fault> {
        let rows = self.open(source, playlist)?;
        self.grown(source, playlist, rows, &|_| false)
    }

    /// Every row of `source`'s `playlist` ([`MidiHands::every_row`]), or as
    /// last read and when (`Listing::read_ms`) where its place in the tree is
    /// not found: rekordbox 7.3.0 holds no tree of Spotify's that its items'
    /// classes find (BlackWorld, 2026-12-31).
    pub fn rows_known(
        &mut self,
        source: Source,
        playlist: &str,
    ) -> Result<(Vec<Row>, Option<u64>), Fault> {
        match self.every_row(source, playlist) {
            Ok(rows) => Ok((rows, None)),
            Err(f @ Fault::NotFound(_)) => match self.inventory().kept(source, playlist) {
                Some(l) => Ok((l.rows.clone(), Some(l.read_ms))),
                None => Err(f),
            },
            Err(f) => Err(f),
        }
    }

    /// The rows of `source`'s `playlist`, open and showing `rows`, as they
    /// come in: until `enough` of them, or until no page follows the last
    /// within [`PAGE_MS`].
    fn grown(
        &mut self,
        source: Source,
        playlist: &str,
        mut rows: Vec<Row>,
        enough: &dyn Fn(&[Row]) -> bool,
    ) -> Result<Vec<Row>, Fault> {
        let (mut since, mut waited) = (Instant::now(), 0);
        while !enough(&rows) && waited < PAGE_MS && since.elapsed() < Duration::from_millis(PAGE_MS)
        {
            self.keys.wait(POLL_MS);
            waited += POLL_MS;
            let l = self.look(true)?;
            let here = same_name(&l.place, playlist);
            if let Some(b) = l.list.filter(|b| here && b.rows.len() > rows.len()) {
                rows = b.rows;
                (since, waited) = (Instant::now(), 0);
                self.inventory()
                    .read(source, playlist, rows.clone(), now_ms());
            }
        }
        Ok(rows)
    }

    /// Forward on the tree's cursor, on the item at `path`: into its list,
    /// or — a folder — opened in place, its items made. Pressed once more
    /// when neither shows, as a press lost; never once a folder shows open,
    /// which a second press would close.
    fn enter_item(&mut self, path: &[String]) -> Result<Entered, Fault> {
        let name = path.last().map_or("", String::as_str);
        let way: Vec<&str> = path.iter().map(String::as_str).collect();
        let entered = |l: &Look| -> Option<Entered> {
            if same_name(&l.place, name) {
                return Some(Entered::List);
            }
            let (items, made) = l.tree.as_ref()?.walk(&way);
            let item = items.last().filter(|_| made)?;
            let items = item.children.iter().map(|c| c.name.trim().to_string());
            (!item.children.is_empty()).then(|| Entered::Folder(items.collect()))
        };
        for _ in 0..2 {
            self.press(Button::BrowseForward)?;
            if let Some(l) = self.shows(ENTERS_MS, false, &|l| entered(l).is_some())? {
                if let Some(e) = entered(&l) {
                    return Ok(e);
                }
            }
        }
        Err(Fault::NoEffect(format!(
            "forward on \"{name}\": neither its list nor its items show"
        )))
    }

    /// Every playlist of `source` read into the inventory: the items with
    /// none below them in its library ([`library`]), each by its path as
    /// memory names it — in Spotify's two tabs, the tab not showing first,
    /// passed into, then the other — each tried with forward: a playlist's
    /// rows read, a folder opened and its items tried next, at most
    /// [`SURVEY_ITEMS`] in all. What came of each playlist, and of each item
    /// that showed nothing, by name: its rows' count, or why none were read.
    pub fn survey(&mut self, source: Source) -> Result<Surveyed, Fault> {
        let scope: Vec<String> = library(source).iter().map(|s| s.to_string()).collect();
        // The library's leaves, each by its path from the source's item;
        // the library's own item while its items are not made yet.
        let leaves = |t: &Item| -> Vec<Vec<String>> {
            let way: Vec<&str> = scope.iter().map(String::as_str).collect();
            let under = match t.walk(&way) {
                (items, true) => items.last().copied().unwrap_or(t),
                (_, false) => return vec![scope.clone()],
            };
            if under.children.is_empty() {
                return vec![scope.clone()];
            }
            under
                .leaves()
                .into_iter()
                .map(|(within, l)| {
                    let name = l.name.trim().to_string();
                    scope.iter().cloned().chain(within).chain([name]).collect()
                })
                .collect()
        };
        self.source(source)?;
        let tree = self
            .look(false)?
            .tree
            .ok_or_else(|| Fault::NotFound(format!("{}'s tree in memory", source.name())))?;
        let shown = leaves(&tree);
        let mut queue: VecDeque<Vec<String>> = match scope.is_empty() {
            true => {
                self.switch_tab(&tree)?;
                let other = match self.look(false)?.tree {
                    Some(t) => leaves(&t),
                    None => vec![],
                };
                let mut all: VecDeque<Vec<String>> =
                    other.into_iter().filter(|p| !shown.contains(p)).collect();
                all.extend(shown);
                all
            }
            false => shown.into_iter().collect(),
        };
        let (mut read, mut playlists, mut folders) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..SURVEY_ITEMS {
            let Some(path) = queue.pop_front() else { break };
            let name = path.last().cloned().unwrap_or_default();
            let before = self.before(&name);
            let tried = self
                .reach_playlist(source, &path)
                .and_then(|_| self.enter_item(&path));
            match tried {
                Ok(Entered::Folder(items)) => {
                    tracing::info!(folder = %name, items = items.len(), "midi hands: surveyed");
                    for i in items.into_iter().rev() {
                        let inside = path.iter().cloned().chain([i]).collect();
                        queue.push_front(inside);
                    }
                    folders.push(name);
                }
                // rekordbox gone ends the survey: no other item can be read.
                Err(e @ Fault::NotRunning(_)) => return Err(e),
                Ok(Entered::List) => {
                    let rows = match self.fetched(source, &name, before) {
                        Err(e @ Fault::NotRunning(_)) => return Err(e),
                        r => r.map(|r| r.len()),
                    };
                    tracing::info!(playlist = %name, ?rows, "midi hands: surveyed");
                    let within = path[..path.len() - 1].to_vec();
                    playlists.push((within, name.clone()));
                    read.push((name, rows));
                }
                Err(e) => read.push((name, Err(e))),
            }
        }
        for path in queue {
            let past = Fault::NotFound(format!("a survey's place: past {SURVEY_ITEMS} items"));
            read.push((path.last().cloned().unwrap_or_default(), Err(past)));
        }
        self.inventory().surveyed(source, playlists, folders);
        Ok(read)
    }

    /// The selected row, `song`, loaded to `deck`: done when the deck's
    /// screen shows it, "load" pressed again while it does not, and its
    /// tempo reads — rekordbox buffering and analysing it first, a stream
    /// for longer (`docs/zenj_scenarios.md`, 48). A deck that holds it
    /// already is left as it is; a deck that plays another is refused, as is
    /// one holding a song whose play its player does not say — rekordbox
    /// loads a playing deck and plays the new song at once. A track Spotify
    /// refuses is said and not pressed again (`rekordbox::spotify_log`).
    pub fn load(&mut self, deck: u8, song: &Song) -> Result<(), Fault> {
        let before = self.keys.refused();
        self.put_on(deck, song, &before)?;
        self.analysed(deck, &song.title, &before)
    }

    /// Deck `deck`'s tempo waited for, `title` loaded on it.
    fn analysed(&mut self, deck: u8, title: &str, before: &Option<String>) -> Result<(), Fault> {
        let analysed = |l: &Look| l.analysed(deck);
        if self.shows(ANALYSED_MS, false, &analysed)?.is_none() {
            self.given(before)?;
            return Err(Fault::Unready(format!(
                "deck {deck} holds \"{title}\" and shows no tempo within {} s: rekordbox has not \
                 analysed it",
                ANALYSED_MS / 1000
            )));
        }
        Ok(())
    }

    /// The list showing, wherever the keys are.
    pub fn listed(&mut self) -> Option<Browser> {
        self.keys.listed()
    }

    /// The row streamed as `id` among a search's results, `before` the list
    /// it was made over: [`ABSENT`] once results are in without it.
    pub fn result(&mut self, id: &str, before: Option<&Browser>) -> Result<Row, Fault> {
        let start = Instant::now();
        let (mut last, mut still, mut waited) = (Vec::new(), 0, 0);
        while waited < SEARCH_MS && start.elapsed() < Duration::from_millis(SEARCH_MS) {
            let rows = self.keys.listed().map(|b| b.rows).unwrap_or_default();
            if let Some(r) = rows.iter().find(|r| stream_id(&r.path) == Some(id)) {
                return Ok(r.clone());
            }
            let new = !rows.is_empty() && before.map(|b| &b.rows) != Some(&rows);
            still = match new && rows == last {
                true => still + POLL_MS,
                false => 0,
            };
            if still >= RESULTS_STEADY_MS {
                return Err(Fault::Refused(ABSENT.into()));
            }
            last = rows;
            self.keys.wait(POLL_MS);
            waited += POLL_MS;
        }
        Err(Fault::NoEffect(NOTHING.into()))
    }

    /// What a search brought, `before` the list it was made over: its rows
    /// once they hold still, each with its length and tempo; none when it
    /// brought nothing.
    pub fn results(&mut self, before: Option<&Browser>) -> Vec<Listed> {
        let start = Instant::now();
        let (mut last, mut still, mut waited) = (Vec::new(), 0, 0);
        while waited < SEARCH_MS && start.elapsed() < Duration::from_millis(SEARCH_MS) {
            let rows = self.keys.listed().map(|b| b.rows).unwrap_or_default();
            let new = !rows.is_empty() && before.map(|b| &b.rows) != Some(&rows);
            still = match new && rows == last {
                true => still + POLL_MS,
                false => 0,
            };
            if still >= LISTED_STEADY_MS {
                return self.lengths();
            }
            last = rows;
            self.keys.wait(POLL_MS);
            waited += POLL_MS;
        }
        Vec::new()
    }

    /// The list's rows with their lengths, which rekordbox fills in after the
    /// rows themselves: once every row has one, or as they stand after a while.
    fn lengths(&mut self) -> Vec<Listed> {
        let mut waited = 0;
        loop {
            let rows = self.keys.detailed().unwrap_or_default();
            if waited >= LENGTHS_MS || rows.iter().all(|r| r.length_ms > 0) {
                return rows;
            }
            self.keys.wait(POLL_MS);
            waited += POLL_MS;
        }
    }

    /// Whatever row is selected in the list showing loaded to `deck`: the
    /// title and artist the deck then shows. Memory keeps a list's rows in
    /// their own order and the row selected by its place on the screen, so
    /// of a list sorted it names another row: the deck says which came.
    pub fn load_showing(&mut self, deck: u8) -> Result<(String, String), Fault> {
        let before = self.keys.refused();
        let l = self.look(false)?;
        free(&l, deck)?;
        if self.keys.listed().and_then(|b| b.selected).is_none() {
            return Err(Fault::NotFound("a row selected in the list showing".into()));
        }
        let was = l.deck(deck).cloned();
        let changed = |l: &Look| l.deck(deck).is_some() && l.deck(deck) != was.as_ref();
        let load = Button::Load(deck);
        for _ in 0..PRESSES {
            self.press(load)?;
            let shown = self.shows(LOAD_SHOWS_MS, false, &changed)?;
            if let Some(song) = shown.and_then(|l| l.deck(deck).cloned()) {
                self.analysed(deck, &song.0, &before)?;
                return Ok(song);
            }
            self.given(&before)?;
        }
        Err(Fault::NoEffect(format!(
            "{} pressed {PRESSES} times",
            Control::Button(load)
        )))
    }

    /// The selected row of the list showing, `row`, loaded to `deck` as
    /// [`MidiHands::load`] loads a playlist's. Pressed even when the deck
    /// shows a song so titled: that may be another recording.
    pub fn load_selected(&mut self, deck: u8, row: &Row) -> Result<(), Fault> {
        let before = self.keys.refused();
        let l = self.look(false)?;
        free(&l, deck)?;
        let list = self.keys.listed();
        if list.as_ref().and_then(|b| b.selected_row()) != Some(row) {
            return Err(Fault::NotFound(format!("\"{}\" selected", row.title)));
        }
        let on = |l: &Look| l.deck(deck).is_some_and(|(t, _)| *t == row.title);
        let namesake = on(&l);
        let load = Button::Load(deck);
        for _ in 0..PRESSES {
            self.press(load)?;
            if namesake {
                self.keys.wait(LOAD_SHOWS_MS);
            }
            if self.shows(LOAD_SHOWS_MS, false, &on)?.is_some() {
                return self.analysed(deck, &row.title, &before);
            }
            self.given(&before)?;
        }
        Err(Fault::NoEffect(format!(
            "{} pressed {PRESSES} times",
            Control::Button(load)
        )))
    }

    /// The row selected in the list showing, the track `path`, sent to `deck`
    /// and not waited for: rekordbox streams and analyses it by itself.
    pub fn begin_load(&mut self, deck: u8, path: &str) -> Result<(), Fault> {
        free(&self.look(false)?, deck)?;
        let list = self.keys.listed();
        match list.as_ref().and_then(|b| b.selected_row()) {
            Some(r) if r.path == path => self.press(Button::Load(deck)),
            _ => Err(Fault::NotFound(format!("{path} selected"))),
        }
    }

    /// Whether Spotify has given what was asked of it since `before`, the last
    /// refusal then: a refusal logged since is the fault.
    fn given(&mut self, before: &Option<String>) -> Result<(), Fault> {
        match newly(before, &self.keys.refused()) {
            Some(why) => Err(Fault::Refused(why.into())),
            None => Ok(()),
        }
    }

    /// The selected row, `song`, on `deck` (`load`); `before` is the last
    /// refusal before it.
    fn put_on(&mut self, deck: u8, song: &Song, before: &Option<String>) -> Result<(), Fault> {
        let l = self.look(true)?;
        let rows = l.list.as_ref().map(|b| b.rows.clone()).unwrap_or_default();
        let on = |l: &Look| {
            l.deck(deck)
                .is_some_and(|(t, a)| is_song(&rows, t, a, &song.title, &song.artists))
        };
        if on(&l) {
            return Ok(());
        }
        free(&l, deck)?;
        match l.list.as_ref().and_then(|b| b.selected_row()) {
            Some(r) if is_song(&rows, &r.title, &r.artist, &song.title, &song.artists) => {}
            Some(r) => {
                return Err(Fault::NotFound(format!(
                    "\"{}\" selected: {} — {} is",
                    song.title, r.artist, r.title
                )))
            }
            None => {
                return Err(Fault::NotFound(format!(
                    "\"{}\" selected: nothing is",
                    song.title
                )))
            }
        }
        let load = Button::Load(deck);
        for _ in 0..PRESSES {
            self.press(load)?;
            if self.shows(LOAD_SHOWS_MS, false, &on)?.is_some() {
                return Ok(());
            }
            self.given(before)?;
        }
        Err(Fault::NoEffect(format!(
            "{} pressed {PRESSES} times",
            Control::Button(load)
        )))
    }
}

impl<K: Keys> Hands for MidiHands<K> {
    fn name(&self) -> &'static str {
        "MIDI"
    }

    fn achieve(&mut self, goal: &Goal) -> Result<(), Fault> {
        match goal {
            Goal::Source(s) => self.source(*s),
            Goal::Holds {
                source,
                playlist,
                song,
            } => self.holds(*source, playlist, song),
            Goal::Selected(s) => self.select(s),
            Goal::NoDialog | Goal::LinkOn => Err(Fault::NotFound(format!(
                "{goal}: not in the memory the keys are steered by"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rekordbox::scenario::eyes::Blind;
    use crate::rekordbox::scenario::fake_keys::{row, Fake};
    use crate::rekordbox::scenario::load::ready_to_load;
    use crate::rekordbox::scenario::runner::run;
    use crate::rekordbox::scenario::target::parse;
    use crate::rekordbox::spotify_log::FAILED;

    fn song(title: &str, artist: &str) -> Song {
        Song {
            title: title.into(),
            artists: vec![artist.into()],
        }
    }

    fn hands() -> MidiHands<Fake> {
        MidiHands::new(Fake::rekordbox(), Arc::default())
    }

    /// `source`'s `playlist` opened, `s` selected and loaded to `deck`.
    fn load_from(
        h: &mut MidiHands<Fake>,
        source: Source,
        playlist: &str,
        s: &Song,
        deck: u8,
    ) -> Result<(), Fault> {
        h.achieve(&Goal::Source(source))?;
        h.achieve(&Goal::Holds {
            source,
            playlist: playlist.into(),
            song: s.clone(),
        })?;
        h.achieve(&Goal::Selected(s.clone()))?;
        h.load(deck, s)
    }

    fn deck(h: &MidiHands<Fake>, d: u8) -> Option<&str> {
        h.keys.decks[usize::from(d) - 1]
            .as_ref()
            .map(|(t, _)| t.as_str())
    }

    /// **Between sources, playlists and rows, and onto both decks, by the
    /// keys alone**: TIDAL's NYE Next to deck 1, Spotify's NYE 2027 to deck
    /// 2, back to TIDAL for deck 2 again — each found by peeking, the
    /// selection moved a row at a time, each load seen on its deck.
    #[test]
    fn sources_playlists_and_rows_onto_both_decks() {
        let mut h = hands();
        let voices = song("Voices In My Head", "Anyma");
        let poison = song("Poison", "Adam Sellouk");
        let solaris = song("Solaris", "REZarin");
        load_from(&mut h, Source::Tidal, "NYE Next", &voices, 1).unwrap();
        assert_eq!(deck(&h, 1), Some("Voices In My Head"));
        load_from(&mut h, Source::Spotify, "NYE 2027", &poison, 2).unwrap();
        assert_eq!(deck(&h, 2), Some("Poison"));
        assert_eq!(h.keys.place(), "NYE 2027", "left in the list");
        load_from(&mut h, Source::Tidal, "NYE Next", &solaris, 2).unwrap();
        assert_eq!(deck(&h, 2), Some("Solaris"));
        assert_eq!(deck(&h, 1), Some("Voices In My Head"), "deck 1 untouched");
    }

    /// **A deck on air is never loaded** (scenario 46): deck 2 playing
    /// Poison is refused without a load pressed, and so is a deck holding a
    /// song whose play its player does not say; paused, it is loaded. A deck
    /// already holding the song is left as it is, nothing pressed (47).
    #[test]
    fn a_deck_on_air_is_never_loaded() {
        let mut h = hands();
        let poison = song("Poison", "Adam Sellouk");
        let voices = song("Voices In My Head", "Anyma");
        load_from(&mut h, Source::Spotify, "NYE 2027", &poison, 2).unwrap();
        h.keys.playing[1] = Some(true);
        let loads = |h: &MidiHands<Fake>| {
            let load = |b: &&Button| matches!(b, Button::Load(_));
            h.keys.pressed.iter().filter(load).count()
        };
        let before = loads(&h);
        let refused = load_from(&mut h, Source::Tidal, "NYE Next", &voices, 2).unwrap_err();
        assert_eq!(
            refused.to_string(),
            "refused: deck 2 plays (Adam Sellouk — Poison): a deck on air is never loaded"
        );
        assert_eq!(loads(&h), before, "no load pressed");
        assert_eq!(deck(&h, 2), Some("Poison"));
        h.keys.playing[1] = None;
        let unknown = h.load(2, &voices).unwrap_err().to_string();
        let said = "whose play its player does not say";
        assert!(unknown.contains(said), "{unknown}");
        h.keys.playing[1] = Some(false);
        h.load(2, &voices).unwrap();
        assert_eq!(deck(&h, 2), Some("Voices In My Head"));
        // The same song again, playing: left as it is.
        h.keys.playing[1] = Some(true);
        let before = loads(&h);
        h.load(2, &voices).unwrap();
        assert_eq!(loads(&h), before);
    }

    /// **A load is done once its track is analysed** (scenario 48): a
    /// track buffering shows on its deck with no tempo, and the load waits
    /// for it; one never analysed is said, not taken as loaded.
    #[test]
    fn a_load_waits_for_its_track_to_be_analysed() {
        let mut h = hands();
        h.keys.analysing = 20;
        let poison = song("Poison", "Adam Sellouk");
        load_from(&mut h, Source::Spotify, "NYE 2027", &poison, 2).unwrap();
        assert!(h.keys.look(false).unwrap().analysed(2));
        let mut h = hands();
        h.keys.analysing = u32::MAX;
        let failed = load_from(&mut h, Source::Spotify, "NYE 2027", &poison, 2).unwrap_err();
        assert_eq!(
            failed.to_string(),
            "not ready: deck 2 holds \"Poison\" and shows no tempo within 30 s: rekordbox \
             has not analysed it"
        );
        assert_eq!(deck(&h, 2), Some("Poison"), "on the deck all the same");
    }

    /// **A track Spotify refuses is asked for once**: the load says why and
    /// is not pressed again, and a refusal from before it is not taken for
    /// its own.
    #[test]
    fn a_track_spotify_refuses_is_asked_for_once() {
        let mut h = hands();
        h.keys.refuses = true;
        let poison = song("Poison", "Adam Sellouk");
        for asked in 1..=2 {
            let failed = load_from(&mut h, Source::Spotify, "NYE 2027", &poison, 2).unwrap_err();
            assert_eq!(failed, Fault::Refused(FAILED.into()));
            assert_eq!(h.keys.refusals, asked);
        }
        assert_eq!(deck(&h, 2), None);
        h.keys.refuses = false;
        load_from(&mut h, Source::Spotify, "NYE 2027", &poison, 2).unwrap();
        assert_eq!(deck(&h, 2), Some("Poison"));
    }

    /// **rekordbox crashing mid-routine ends it** (scenario 59): wherever
    /// the crash falls in a load or a survey, the routine stops at once
    /// saying so — no press after it, no playlist tried past it.
    #[test]
    fn a_crash_mid_routine_ends_it() {
        let stopped = Fault::NotRunning(STOPPED.into());
        for crash in 1..30 {
            let mut h = hands();
            h.keys.stops_after = Some(crash);
            let voices = song("Voices In My Head", "Anyma");
            let ended = load_from(&mut h, Source::Tidal, "NYE Next", &voices, 1);
            match ended {
                Err(e) => assert_eq!(e, stopped, "crash after press {crash}"),
                Ok(()) => assert!(h.keys.pressed.len() < crash as usize, "crash {crash}"),
            }
            assert!(
                h.keys.pressed.len() <= crash as usize,
                "pressed past the crash"
            );
            let mut h = hands();
            h.keys.stops_after = Some(crash);
            assert_eq!(
                h.survey(Source::Spotify).unwrap_err(),
                stopped,
                "survey, {crash}"
            );
        }
    }

    /// **A place found once is walked to after**: the second time to
    /// Spotify's Super Chill costs a walk and a peek, not a scan.
    #[test]
    fn a_place_found_is_walked_to_after() {
        let mut h = hands();
        let chill = song("Sail Out", "Jhené Aiko");
        let presses = |h: &MidiHands<Fake>| h.keys.pressed.len();
        load_from(&mut h, Source::Spotify, "Super Chill", &chill, 1).unwrap();
        let feels = song("Feels Right", "Alina Baraz");
        load_from(&mut h, Source::Tidal, "Warm Up", &feels, 2).unwrap();
        let before = presses(&h);
        load_from(&mut h, Source::Spotify, "Super Chill", &chill, 1).unwrap();
        let walked = presses(&h) - before;
        assert!(walked <= 12, "{walked} presses: {:?}", h.keys.pressed);
    }

    /// **A press lost on its way is pressed again**, wherever it is lost:
    /// a back, a peek, a move, a load.
    #[test]
    fn lost_presses_are_pressed_again() {
        for lost in 1..40 {
            let mut h = hands();
            h.keys.lose = vec![lost, lost + 7];
            let voices = song("Voices In My Head", "Anyma");
            load_from(&mut h, Source::Tidal, "NYE Next", &voices, 1)
                .unwrap_or_else(|e| panic!("presses {lost}, {} lost: {e}", lost + 7));
            assert_eq!(deck(&h, 1), Some("Voices In My Head"), "{lost}");
        }
    }

    /// **A playlist is reached in one burst**, counted from the cursor
    /// memory shows: from NYE 2027's list, back to Spotify's tree, three
    /// rows up past a folder, into Liked Songs.
    #[test]
    fn a_playlist_is_reached_in_one_burst() {
        let mut h = hands();
        let rows = h.open(Source::Spotify, "Liked Songs").unwrap();
        assert_eq!(rows.len(), 1);
        use Button::*;
        assert_eq!(
            h.keys.pressed,
            [BrowseBack, BrowseUp, BrowseUp, BrowseUp, BrowseForward]
        );
    }

    /// **Each mix of a song loads as itself**, whichever is listed first,
    /// and a deck holding one mix does not hold the other.
    #[test]
    fn each_mix_of_a_song_loads_as_itself() {
        let mut h = hands();
        let levels = |mix: &str| row(&format!("Levels - {mix}"), "Avicii");
        let place = |(name, _): &&mut (String, Vec<Row>)| name == "Super Chill";
        let (_, playlists) = &mut h.keys.sources[1];
        playlists.iter_mut().find(place).unwrap().1 =
            vec![levels("Original Version"), levels("Radio Edit")];
        for (n, mix) in [(1, "Radio Edit"), (0, "Original Version")] {
            let t = parse(&format!("Spotify/Super Chill/#{n}")).unwrap();
            h.load_target(&t, 2).unwrap();
            assert_eq!(deck(&h, 2), Some(format!("Levels - {mix}").as_str()));
        }
    }

    /// **A song named by where it is goes to its deck**: the row picked by
    /// what it holds, selected in one burst, loaded.
    #[test]
    fn a_target_is_loaded() {
        let mut h = hands();
        let t = |s: &str| parse(s).unwrap();
        let r = h.load_target(&t("Spotify/NYE 2027/Rihanna"), 2).unwrap();
        assert_eq!(r.title, "Love Without Tragedy");
        assert_eq!(deck(&h, 2), Some("Love Without Tragedy"));
        let before = h.keys.pressed.len();
        h.load_target(&t("Spotify/NYE 2027/poison"), 1).unwrap();
        assert_eq!(deck(&h, 1), Some("Poison"));
        use Button::*;
        assert_eq!(
            h.keys.pressed[before..],
            [BrowseDown, BrowseDown, BrowseDown, Load(1)],
            "three rows down in one burst"
        );
        h.load_target(&t("tidal/NYE Next/#1"), 2).unwrap();
        assert_eq!(deck(&h, 2), Some("Solaris"));
        assert_eq!(
            h.load_target(&t("TIDAL/NYE Next/Anyma Solaris"), 1)
                .unwrap_err()
                .to_string(),
            Fault::NotFound(
                "TIDAL/NYE Next/Anyma Solaris: no row of 2 holds \"Anyma Solaris\"".into()
            )
            .to_string()
        );
    }

    /// **The row selected in the list showing goes to a deck as it is**, no
    /// key but the load pressed.
    #[test]
    fn the_row_selected_is_loaded() {
        let mut h = hands();
        h.load_target(&parse("Spotify/NYE 2027/Rihanna").unwrap(), 2)
            .unwrap();
        let before = h.keys.pressed.len();
        let (title, artist) = h.load_showing(1).unwrap();
        assert_eq!(
            (title.as_str(), artist.as_str()),
            ("Love Without Tragedy", "Rihanna")
        );
        assert_eq!(deck(&h, 1), Some("Love Without Tragedy"));
        assert_eq!(h.keys.pressed[before..], [Button::Load(1)]);
    }

    /// **A playlist whose place in the tree is not found is known as last
    /// read**, and when that was; one never read is not known at all.
    #[test]
    fn a_playlist_not_in_the_tree_is_known_as_last_read() {
        let mut h = hands();
        let rows = vec![row("Voices", "Anyma")];
        h.inventory()
            .read(Source::Spotify, "Not There", rows.clone(), 7);
        assert_eq!(
            h.rows_known(Source::Spotify, "Not There"),
            Ok((rows, Some(7)))
        );
        let never = h.rows_known(Source::Spotify, "Never Read").unwrap_err();
        assert!(matches!(never, Fault::NotFound(_)), "{never}");
    }

    /// **A survey reads every playlist of both a source's tabs into the
    /// inventory**, the tab not showing first; a folder is opened and its
    /// playlists read in their turn, a folder that shows nothing and an
    /// empty playlist are said, and the songs read are found with the
    /// targets that load them.
    #[test]
    fn a_survey_reads_every_playlist() {
        let mut h = hands();
        let made = vec![("R&B".to_string(), vec![row("Pony", "Ginuwine")])];
        h.keys.tabs.insert(1, (made, 0));
        h.keys.sources[1].1.push(("Mixes".into(), vec![]));
        h.keys.folders.push("Mixes".into());
        let mix = vec![("Club Mix".to_string(), vec![row("Feel", "DJ")])];
        h.keys.holds.insert("Mixes".into(), mix);
        let read = h.survey(Source::Spotify).unwrap();
        let said: Vec<(&str, Option<usize>)> = read
            .iter()
            .map(|(n, r)| (n.as_str(), r.as_ref().ok().copied()))
            .collect();
        assert_eq!(
            said,
            [
                ("R&B", Some(1)),
                ("Your Library", None),
                ("Liked Songs", Some(1)),
                ("NYE Next", Some(1)),
                ("Empty Crate", None),
                ("NYE 2027", Some(4)),
                ("Super Chill", Some(1)),
                ("Club Mix", Some(1)),
            ]
        );
        assert_eq!(h.keys.toggled.get("Mixes"), Some(&1), "left open");
        let inv = h.inventory.lock().unwrap();
        assert_eq!(inv.playlists["Spotify"].len(), 7);
        assert_eq!(inv.folders["Spotify"], ["Mixes"]);
        let pony: Vec<String> = inv
            .find("ginuwine")
            .iter()
            .map(|f| f.target.to_string())
            .collect();
        assert_eq!(pony, ["Spotify/R&B/Pony"]);
        drop(inv);
        h.load_target(&parse("Spotify/R&B/Pony").unwrap(), 1)
            .unwrap();
        assert_eq!(deck(&h, 1), Some("Pony"));
    }

    /// **TIDAL's survey reads its My Collection, not its catalogue**: the
    /// collection opened and its playlists read, each kept with the folder
    /// it is in, the genres left shut; a load then goes by that folder.
    #[test]
    fn a_tidal_survey_reads_its_collection() {
        let mut h = hands();
        let blues = vec![("Blues".to_string(), vec![row("Hoochie", "Muddy")])];
        let mine = vec![
            (
                "NYE Next".to_string(),
                vec![row("Voices In My Head", "Anyma"), row("Solaris", "REZarin")],
            ),
            (
                "Warm Up".to_string(),
                vec![row("Feels Right", "Alina Baraz")],
            ),
        ];
        h.keys.sources[2].1 = vec![("Genres".into(), vec![]), ("My Collection".into(), vec![])];
        h.keys
            .folders
            .extend(["Genres".into(), "My Collection".into()]);
        h.keys.holds.insert("Genres".into(), blues);
        h.keys.holds.insert("My Collection".into(), mine);
        let read = h.survey(Source::Tidal).unwrap();
        let said: Vec<(&str, Option<usize>)> = read
            .iter()
            .map(|(n, r)| (n.as_str(), r.as_ref().ok().copied()))
            .collect();
        assert_eq!(said, [("NYE Next", Some(2)), ("Warm Up", Some(1))]);
        assert_eq!(h.keys.toggled.get("Genres"), None);
        let inv = h.inventory.lock().unwrap();
        assert_eq!(
            inv.path(Source::Tidal, "nye next"),
            ["My Collection", "NYE Next"]
        );
        drop(inv);
        h.load_target(&parse("TIDAL/NYE Next/Solaris").unwrap(), 2)
            .unwrap();
        assert_eq!(deck(&h, 2), Some("Solaris"));
    }

    /// **The other tab is passed into past the nearer edge**: from the
    /// tree's last item down past its end, from its first up past its top.
    #[test]
    fn the_other_tab_is_passed_into_past_the_nearer_edge() {
        for (item, key) in [(5, Button::BrowseDown), (0, Button::BrowseUp)] {
            let mut h = hands();
            let made = vec![("R&B".to_string(), vec![row("Pony", "Ginuwine")])];
            h.keys.tabs.insert(1, (made, 0));
            (h.keys.level, h.keys.item[1]) = (1, item);
            let tree = h.keys.tree();
            h.switch_tab(&tree).unwrap();
            assert_eq!(h.keys.pressed, [key]);
            assert_eq!(h.keys.tree().children[0].name, "R&B");
        }
    }

    /// **A list entered is read once its own rows are in**: while memory
    /// still holds the list before it under the new name, nothing is
    /// picked or loaded from it.
    #[test]
    fn the_last_lists_rows_are_not_taken() {
        let mut h = hands();
        let t = |s: &str| parse(s).unwrap();
        h.load_target(&t("Spotify/NYE 2027/Rihanna"), 1).unwrap();
        h.keys.lag = 20;
        let r = h.load_target(&t("Spotify/NYE Next/#0"), 2).unwrap();
        assert_eq!(r.title, "The Pact");
        assert_eq!(deck(&h, 2), Some("The Pact"));
    }

    /// **A playlist is its service's**: with TIDAL's of the same name open,
    /// Spotify's is gone to for its rows and for a song on both, and TIDAL's
    /// again after it.
    #[test]
    fn a_playlist_is_not_another_services_of_its_name() {
        let mut h = hands();
        let of = |title: &str, path: &str| Row {
            path: path.into(),
            ..row(title, "Anyma")
        };
        h.keys.sources[1].1[2].1 = vec![of("The Pact", "?/spotify:track:s1")];
        h.keys.sources[2].1[1].1 = vec![of("The Pact", "?/tidal:tracks:1")];
        let paths = |rows: Vec<Row>| rows.into_iter().map(|r| r.path).collect::<Vec<_>>();
        let tidal = h.open(Source::Tidal, "NYE Next").unwrap();
        assert_eq!(paths(tidal), ["?/tidal:tracks:1"]);
        let spotify = h.open(Source::Spotify, "NYE Next").unwrap();
        assert_eq!(paths(spotify), ["?/spotify:track:s1"]);
        let pact = song("The Pact", "Anyma");
        h.holds(Source::Tidal, "NYE Next", &pact).unwrap();
        assert_eq!(h.keys.top, 2, "on TIDAL");
    }

    /// **A playlist in the tab memory does not hold is reached through the
    /// other**, as Spotify's Made to DJ behind Your Library: up past the
    /// top, the tab's own cursor kept; and back again.
    #[test]
    fn the_other_tab_is_passed_into() {
        let mut h = hands();
        let made = vec![
            ("Intro to DJ".to_string(), vec![row("Intro", "DJ")]),
            ("Hip Hop".to_string(), vec![row("Lose Control", "Missy")]),
            ("R&B".to_string(), vec![row("Pony", "Ginuwine")]),
        ];
        h.keys.tabs.insert(1, (made, 1));
        let t = |s: &str| parse(s).unwrap();
        let r = h.load_target(&t("Spotify/R&B/pony"), 1).unwrap();
        assert_eq!(r.title, "Pony");
        assert_eq!(deck(&h, 1), Some("Pony"));
        let r = h.load_target(&t("Spotify/NYE Next/#0"), 2).unwrap();
        assert_eq!(r.title, "The Pact");
        assert_eq!(
            h.load_target(&t("Spotify/Nowhere/#0"), 2)
                .unwrap_err()
                .to_string(),
            Fault::NotFound("\"Nowhere\" in Spotify".into()).to_string()
        );
    }

    /// **A song on a later page of its playlist is waited for**: the first
    /// two rows show long enough to be taken for all of them, and the song
    /// is the fourth. One on no page is named, with every row looked at.
    #[test]
    fn a_song_on_a_later_page_is_waited_for() {
        let mut h = hands();
        h.keys.page = (2, 40);
        let t = |s: &str| parse(s).unwrap();
        let r = h.load_target(&t("Spotify/NYE 2027/Poison"), 1).unwrap();
        assert_eq!(r.title, "Poison");
        assert_eq!(deck(&h, 1), Some("Poison"));
        h.keys.page = (2, 40);
        assert_eq!(
            h.load_target(&t("Spotify/NYE 2027/Nowhere"), 2)
                .unwrap_err()
                .to_string(),
            Fault::NotFound("Spotify/NYE 2027/Nowhere: no row of 4 holds \"Nowhere\"".into())
                .to_string()
        );
    }

    /// **A playlist is opened for its rows**, from another source's list;
    /// an empty one has none to give.
    #[test]
    fn a_playlist_is_opened_for_its_rows() {
        let mut h = hands();
        let rows = h.open(Source::Tidal, "NYE Next").unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(h.keys.place(), "NYE Next");
        assert_eq!(
            h.open(Source::Spotify, "Empty Crate")
                .unwrap_err()
                .to_string(),
            Fault::NotFound("the rows of Empty Crate".into()).to_string()
        );
    }

    /// **Back is pressed until it leaves a tree that holds it**, as Cloud
    /// Export's held three backs on BlackWorld: from Related Tracks' tree,
    /// and past it while the top is scanned.
    #[test]
    fn back_is_pressed_until_it_leaves() {
        let mut h = hands();
        h.keys.sticky.insert("Related Tracks".into(), 4);
        h.keys.top = 0;
        h.keys.level = 1;
        h.keys.held = 4;
        let pact = song("The Pact", "Anyma");
        load_from(&mut h, Source::Spotify, "NYE Next", &pact, 2).unwrap();
        assert_eq!(deck(&h, 2), Some("The Pact"));
        let voices = song("Voices In My Head", "Anyma");
        load_from(&mut h, Source::Tidal, "NYE Next", &voices, 1).unwrap();
        assert_eq!(deck(&h, 1), Some("Voices In My Head"));
    }

    /// **The scenario runner reaches the browser ready to load through the
    /// keys**: the screen's goals — a dialog — passed to other hands.
    #[test]
    fn the_runner_makes_the_browser_ready_by_keys() {
        let mut h = hands();
        let pact = song("The Pact", "Anyma");
        let goals = ready_to_load(Source::Spotify, "NYE Next", &pact);
        assert!(run(&goals[1..], &Blind, &mut [&mut h], &|_| {}).is_ok());
        assert_eq!(h.keys.place(), "NYE Next");
        let b = h.keys.look(true).unwrap().list.unwrap();
        assert_eq!(b.selected_row().map(|r| r.title.as_str()), Some("The Pact"));
        assert!(h.achieve(&Goal::NoDialog).is_err());
    }

    /// **What is not there is not found, and says so**: a playlist, a song;
    /// a load refuses a row that is not the song meant.
    #[test]
    fn what_is_not_there_is_not_found() {
        let mut h = hands();
        let pact = song("The Pact", "Anyma");
        let r = h.achieve(&Goal::Holds {
            source: Source::Spotify,
            playlist: "Nowhere".into(),
            song: pact.clone(),
        });
        assert_eq!(
            r.unwrap_err().to_string(),
            Fault::NotFound("\"Nowhere\" in Spotify".into()).to_string()
        );
        // Read from memory, not looked for: no folder opened or closed.
        assert!(h.keys.toggled.is_empty(), "{:?}", h.keys.toggled);
        let r = load_from(&mut h, Source::Spotify, "NYE 2027", &pact, 1);
        assert_eq!(
            r.unwrap_err().to_string(),
            Fault::NotFound("\"The Pact\" on NYE 2027".into()).to_string()
        );
        h.achieve(&Goal::Selected(song("Odyssey", "Alfa Romero")))
            .unwrap();
        assert_eq!(
            h.load(1, &song("Poison", "Adam Sellouk"))
                .unwrap_err()
                .to_string(),
            Fault::NotFound("\"Poison\" selected: Alfa Romero — Odyssey is".into()).to_string()
        );
        assert_eq!(deck(&h, 1), None);
    }
}
