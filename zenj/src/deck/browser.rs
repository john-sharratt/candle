//! rekordbox's browser as its memory holds it (§6.2): the playlist open, its
//! rows in the order the list shows them, and the row selected — what
//! "load to deck" takes. Every object is found by its class's vtable
//! (`rekordbox::binary::classes`, `deck::heap`), so by name in any release
//! (BlackWorld, 7.2.19, 2026-12-03):
//!
//! ```text
//! browse::CustomTableListBox       +8 "TrackList" · +30 ──► its BrowseListViewer
//!                                  +120 rows · +130 the selected row
//! browse::BrowseListViewer         +30 ──► what it is in: a browse::LowerContainer for the browser's own
//! browse::BrowseColumnFilterView   +30 ──► its BrowseListViewer · a juce::Array of [db::RowDataTrack*]
//!                                  (data · room · how many), at +128 in one view, +258 in another
//! db::RowDataTrack                 +20 title · +98 path · +D0 artist · +3A8 tempo, +3D8 length (`listed`)
//! djplay::DisplayDataManager       +290 the open playlist's name, in its list (`display`)
//! ```
//!
//! rekordbox keeps some ten lists of this class, all named "TrackList" — the
//! palettes', the sub-browser's, the related tracks', which keeps the rows
//! it last showed while the browser shows another playlist. The browser's
//! own is told by what it is in, never by its name: a list, like every
//! `juce::Component`, starts with its texts and has its parent at +30, its
//! viewer, and the browser's viewer alone is in a `browse::LowerContainer`.
//! Every offset is into the list's own object, which is 360 bytes (hex)
//! long: what lies past it is another object's, and which one is chance.
//!
//! Other filter views may hold the very same rows, so the list's rows are
//! the view of its own viewer, and the array is found in the view by its
//! shape, the list's count held, its first a row. A selection past the
//! rows, or a row that is not a `RowDataTrack`, reads as none — never as
//! another row.

use std::iter;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use super::display::place;
use super::heap::of_classes;
use super::memory::{address, Memory, Process};
use super::players::Vtables as PlayerVtables;
use super::reader::EXE;
use super::rtti::class_of;
use super::texts::text;

pub const LIST: &str = "browse::CustomTableListBox";
pub const ROWS: &str = "browse::BrowseColumnFilterView";
pub const ROW: &str = "db::RowDataTrack";
const LIST_ROWS: usize = 0x120;
const LIST_SELECTED: usize = 0x130;
const VIEW_VIEWER: usize = 0x30;
/// How far into a filter view its rows' array is looked for: it lies at
/// +128 in one view and +258 in another of the same class.
const VIEW_SPAN: usize = 0x600;
/// A `juce::Array`: its data, then how many it holds room for, then how
/// many it holds.
const ARRAY_CAPACITY: usize = 0x8;
const ARRAY_SIZE: usize = 0xC;
const ROW_TITLE: usize = 0x20;
const ROW_PATH: usize = 0x98;
const ROW_ARTIST: usize = 0xD0;
/// What the viewer of the browser's own list, and no other list's, is in.
const OWN: &str = "browse::LowerContainer";
/// A `juce::Component`'s name, id, parent and bounds in its parent: its
/// five texts (name, id, title, description, help) come first.
const COMPONENT_NAME: usize = 0x8;
const COMPONENT_ID: usize = 0x10;
const COMPONENT_PARENT: usize = 0x30;
const COMPONENT_BOUNDS: usize = 0x38;
/// Of how many of the components a list is inside [`explain`] tells.
const ANCESTORS: usize = 8;
/// The most rows a list is read for.
const ROWS_MAX: usize = 5000;

/// One row of the list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub title: String,
    pub artist: String,
    /// Its path: `spotify:track:<id>` for a Spotify stream.
    pub path: String,
}

/// The browser at one instant.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Browser {
    /// The open playlist's name.
    pub playlist: String,
    pub rows: Vec<Row>,
    /// The selected row's index into `rows`.
    pub selected: Option<usize>,
}

impl Browser {
    pub fn selected_row(&self) -> Option<&Row> {
        self.rows.get(self.selected?)
    }
}

/// The browser's objects, found once per run of rekordbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Found {
    pub list: usize,
    /// The `juce::Array` of the list's rows, inside its filter view.
    pub rows: usize,
    pub display: Option<usize>,
}

fn i32_at(mem: &dyn Memory, at: usize) -> Option<i32> {
    let mut b = [0u8; 4];
    mem.read_into(at, &mut b).ok()?;
    Some(i32::from_le_bytes(b))
}

/// The array in `view` of `count` rows: data, room for at least `count`,
/// `count` held, its first a `RowDataTrack`.
fn rows_array(mem: &dyn Memory, view: usize, count: i32) -> Option<usize> {
    (0..VIEW_SPAN).step_by(8).map(|o| view + o).find(|&a| {
        i32_at(mem, a + ARRAY_SIZE) == Some(count)
            && i32_at(mem, a + ARRAY_CAPACITY).is_some_and(|c| c >= count)
            && mem.read_u64(a).ok().is_some_and(|d| {
                mem.read_u64(d as usize)
                    .ok()
                    .and_then(|r| class_of(mem, r as usize))
                    .as_deref()
                    == Some(ROW)
            })
    })
}

/// The component the component `c` is in.
fn parent(mem: &dyn Memory, c: usize) -> Option<usize> {
    address(mem.read_u64(c + COMPONENT_PARENT).ok()?)
}

/// The viewer of the list `l` when it is the browser's own: the one in a
/// [`OWN`].
fn own(mem: &dyn Memory, l: usize) -> Option<usize> {
    let viewer = parent(mem, l)?;
    (class_of(mem, parent(mem, viewer)?).as_deref() == Some(OWN)).then_some(viewer)
}

/// The rows' array of `list`: in the filter view of its `viewer`, of the
/// list's count.
fn rows_of(mem: &dyn Memory, list: usize, viewer: usize, views: &[usize]) -> Option<usize> {
    let count = i32_at(mem, list + LIST_ROWS).filter(|&n| n > 0)?;
    let mut matching = views
        .iter()
        .copied()
        .filter(|&v| mem.read_u64(v + VIEW_VIEWER).ok() == Some(viewer as u64))
        .filter_map(|v| rows_array(mem, v, count));
    let rows = matching.next()?;
    matching.next().is_none().then_some(rows)
}

/// The component `c` and those it is inside, at most [`ANCESTORS`] of them,
/// a line each: its class, name, id and bounds in its parent.
fn ancestry(mem: &dyn Memory, c: usize) -> Vec<String> {
    iter::successors(Some(c), |&c| parent(mem, c))
        .take(ANCESTORS)
        .enumerate()
        .map(|(depth, c)| {
            let bounds: Vec<i32> = (0..4)
                .filter_map(|i| i32_at(mem, c + COMPONENT_BOUNDS + i * 4))
                .collect();
            format!(
                "  {:width$}{c:#x} {} {:?} {:?} bounds {bounds:?}",
                "",
                class_of(mem, c).unwrap_or_default(),
                text(mem, c + COMPONENT_NAME).unwrap_or_default(),
                text(mem, c + COMPONENT_ID).unwrap_or_default(),
                width = depth * 2
            )
        })
        .collect()
}

/// Why [`find`] finds what it does: each list with its count, its selection,
/// whether it is the browser's own and what it is in, and each view of its
/// viewer with the rows' array found in it — a line each.
pub fn explain(mem: &dyn Memory, lists: &[usize], views: &[usize]) -> Vec<String> {
    let mut out = vec![format!("{} lists, {} views", lists.len(), views.len())];
    for &l in lists {
        let count = i32_at(mem, l + LIST_ROWS);
        out.push(format!(
            "list {l:#x}: count {count:?}, selected {:?}, the browser's own: {}",
            i32_at(mem, l + LIST_SELECTED),
            own(mem, l).is_some()
        ));
        out.extend(ancestry(mem, l));
        let viewer = parent(mem, l).map(|v| v as u64);
        for &v in views {
            if viewer.is_some() && mem.read_u64(v + VIEW_VIEWER).ok() == viewer {
                let array = count.and_then(|n| rows_array(mem, v, n));
                out.push(format!("  view {v:#x}: its rows' array {array:x?}"));
            }
        }
    }
    out
}

/// Of the objects `lists`, `views` and `displays` of their classes, the
/// browser's own lists ([`own`]) that hold rows, each with its rows' array
/// and the display data.
fn candidates(
    mem: &dyn Memory,
    lists: &[usize],
    views: &[usize],
    displays: &[usize],
) -> Vec<Found> {
    let display = displays.first().copied();
    lists
        .iter()
        .copied()
        .filter_map(|list| {
            Some(Found {
                list,
                rows: rows_of(mem, list, own(mem, list)?, views)?,
                display,
            })
        })
        .collect()
}

/// The track list, when one alone of the [`candidates`] holds rows.
pub fn find(
    mem: &dyn Memory,
    lists: &[usize],
    views: &[usize],
    displays: &[usize],
) -> Option<Found> {
    match candidates(mem, lists, views, displays).as_slice() {
        [f] => Some(*f),
        _ => None,
    }
}

/// The selected row's index, as the track list says it; none when nothing
/// is selected or the index is past its rows.
pub fn selected(mem: &dyn Memory, f: &Found) -> Option<usize> {
    let rows = i32_at(mem, f.list + LIST_ROWS)?;
    let s = i32_at(mem, f.list + LIST_SELECTED)?;
    (0..rows).contains(&s).then_some(s as usize)
}

/// The list's `RowDataTrack`s, in its order; none when they cannot be
/// vouched for — a slot that is not one, a count past reason.
pub(super) fn objects(mem: &dyn Memory, f: &Found) -> Option<Vec<usize>> {
    let n = usize::try_from(i32_at(mem, f.rows + ARRAY_SIZE)?).ok()?;
    if n > ROWS_MAX {
        return None;
    }
    if n == 0 {
        return Some(Vec::new());
    }
    let data = address(mem.read_u64(f.rows).ok()?)?;
    (0..n)
        .map(|i| {
            let r = mem.read_u64(data + i * 8).ok()? as usize;
            (class_of(mem, r)? == ROW).then_some(r)
        })
        .collect()
}

/// The list's rows, in its order; none when they cannot be vouched for
/// ([`objects`]).
pub fn rows(mem: &dyn Memory, f: &Found) -> Option<Vec<Row>> {
    objects(mem, f)?.into_iter().map(|r| row(mem, r)).collect()
}

/// The row the `RowDataTrack` at `r` is.
pub(super) fn row(mem: &dyn Memory, r: usize) -> Option<Row> {
    Some(Row {
        title: text(mem, r + ROW_TITLE)?,
        artist: text(mem, r + ROW_ARTIST)?,
        path: text(mem, r + ROW_PATH)?,
    })
}

/// Where the browse keys are (`display::place`): the open playlist's name
/// while they are in its list.
pub fn playlist(mem: &dyn Memory, f: &Found) -> String {
    f.display.and_then(|d| place(mem, d)).unwrap_or_default()
}

/// The whole browser: its playlist, rows and selection.
pub fn read(mem: &dyn Memory, f: &Found) -> Option<Browser> {
    Some(Browser {
        playlist: playlist(mem, f),
        rows: rows(mem, f)?,
        selected: selected(mem, f),
    })
}

/// The browser's classes' vtables' RVAs in rekordbox's executable.
#[derive(Debug, Clone)]
pub struct Vtables {
    pub list: u32,
    pub rows: u32,
    pub display: Option<u32>,
    /// The browse tree's item classes (`deck::tree`): its sources',
    /// folders' and playlists'.
    pub tree: Vec<u32>,
    /// The decks' players' (`deck::players`): whether a deck the browser
    /// would load plays.
    pub players: Option<PlayerVtables>,
}

/// How often the selection is read; the rows are read every [`ROWS_EVERY`]
/// of these.
pub const PERIOD: Duration = Duration::from_millis(20);
const ROWS_EVERY: u32 = 25;
/// How long before the objects are searched for again when not found.
const RESEARCH: Duration = Duration::from_secs(2);
/// The most objects of a class taken from the heap.
const OBJECTS: usize = 64;

/// Whether the objects found still show the list: the rows' array holds
/// the list's count. A playlist opened afresh may keep its rows elsewhere.
pub fn current(mem: &dyn Memory, f: &Found) -> bool {
    let count = i32_at(mem, f.list + LIST_ROWS);
    count.is_some_and(|n| n > 0) && count == i32_at(mem, f.rows + ARRAY_SIZE)
}

/// Whether the list found is still the browser's own and holds no rows, as
/// while a search is under way: there is nothing else to look for.
pub fn empty(mem: &dyn Memory, f: &Found) -> bool {
    i32_at(mem, f.list + LIST_ROWS) == Some(0) && own(mem, f.list).is_some()
}

/// The browser's objects searched for in `process`'s heap ([`find`]).
pub fn search(process: &Process, vt: &Vtables) -> Option<Found> {
    let base = process.base();
    let vtables: Vec<u64> = [Some(vt.list), Some(vt.rows), vt.display]
        .into_iter()
        .flatten()
        .map(|rva| (base + rva as usize) as u64)
        .collect();
    let mut found = of_classes(process, &vtables, OBJECTS).into_iter();
    let mut next = || found.next().unwrap_or_default();
    find(process, &next(), &next(), &next())
}

/// Read the browser until `stop`, publishing it to `out`: none while it
/// cannot be found or read.
pub fn run(vt: Vtables, out: Arc<ArcSwap<Option<Browser>>>, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        let Ok(process) = Process::open(EXE) else {
            out.store(Arc::new(None));
            thread::sleep(RESEARCH);
            continue;
        };
        let Some(f) = search(&process, &vt) else {
            out.store(Arc::new(None));
            thread::sleep(RESEARCH);
            continue;
        };
        let mut b = match read(&process, &f) {
            Some(b) => b,
            None => continue,
        };
        let mut n = 0u32;
        while !stop.load(Ordering::Relaxed) {
            n += 1;
            if n.is_multiple_of(ROWS_EVERY) {
                match read(&process, &f) {
                    Some(fresh) => b = fresh,
                    // A list opened afresh: its objects found again.
                    None => break,
                }
            } else {
                b.selected = selected(&process, &f);
            }
            out.store(Arc::new(Some(b.clone())));
            thread::sleep(PERIOD);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::object;
    use crate::deck::texts::TEXT_MAX;

    const BASE: usize = 0x1_4000_0000;
    const LIST_AT: usize = 0x2000_0000;
    const OTHER_LIST: usize = 0x2001_0000;
    const VIEW: usize = 0x2100_0000;
    const OTHER_VIEW: usize = 0x2101_0000;
    const DISPLAY_AT: usize = 0x2200_0000;
    const DATA: usize = 0x2300_0000;
    /// The first row; each other is 0x10000 on.
    pub(in crate::deck) const ROWS_AT: usize = 0x2400_0000;
    const VIEWER: usize = 0x2500_0000;
    const OTHER_VIEWER: usize = 0x2501_0000;
    const CONTAINER: usize = 0x2600_0000;
    const RELATED_AT: usize = 0x2601_0000;

    /// A text `t` at `at`, pointed at from `from`.
    fn put(m: &mut Image, from: usize, at: usize, t: &str) {
        let mut b = t.as_bytes().to_vec();
        b.resize(TEXT_MAX, 0);
        m.write(at, &b);
        m.pointer(from, at);
    }

    /// NYE 2027's three rows, the second selected; the related tracks
    /// panel's list, of three rows too, in its own viewer and that in the
    /// panel, and its filter view of the same rows beside them.
    pub(in crate::deck) fn image() -> Image {
        let mut m = Image::at(BASE);
        let row_vt = 0x1_4500_3010;
        let rows = [
            ("Love Without Tragedy", "Rihanna", "spotify:track:a"),
            ("Odyssey", "Alfa Romero", "spotify:track:b"),
            ("Poison", "Adam Sellouk", "spotify:track:c"),
        ];
        let mut data = Vec::new();
        for (i, (title, artist, path)) in rows.iter().enumerate() {
            let r = ROWS_AT + i * 0x10_000;
            object(
                &mut m,
                ".?AVRowDataTrack@db@@",
                0x700_3000,
                0x1_4600_3000,
                row_vt,
                r,
            );
            put(&mut m, r + ROW_TITLE, r + 0x1000, title);
            put(&mut m, r + ROW_ARTIST, r + 0x2000, artist);
            put(&mut m, r + ROW_PATH, r + 0x3000, path);
            // Its tempo and its length, none shown.
            m.write(r + 0x3A8, &[0; 4]);
            m.write(r + 0x3D8, &[0; 4]);
            data.extend((r as u64).to_le_bytes());
        }
        m.write(DATA, &data);
        object(
            &mut m,
            ".?AVLowerContainer@browse@@",
            0x700_4000,
            0x1_4600_4000,
            0x1_4500_4010,
            CONTAINER,
        );
        object(
            &mut m,
            ".?AVBrowseRelatedTracksView@browse@@",
            0x700_5000,
            0x1_4600_5000,
            0x1_4500_5010,
            RELATED_AT,
        );
        // The panel is in the same container as the browser's viewer: what
        // the viewer is in, not what is further out, tells them apart.
        m.pointer(RELATED_AT + COMPONENT_PARENT, CONTAINER);
        for (l, viewer, of) in [
            (LIST_AT, VIEWER, CONTAINER),
            (OTHER_LIST, OTHER_VIEWER, RELATED_AT),
        ] {
            put(&mut m, l + COMPONENT_NAME, l + 0x8000, "TrackList");
            m.pointer(l + COMPONENT_PARENT, viewer);
            m.pointer(viewer + COMPONENT_PARENT, of);
            m.write(l + LIST_ROWS, &3i32.to_le_bytes());
            m.write(l + LIST_SELECTED, &1i32.to_le_bytes());
        }
        // Both views hold the same rows, as the sub-browser holds the
        // playlist the browser shows: only the viewer tells them apart. Each
        // keeps its array where rekordbox's do, at +258 and +128.
        for (v, viewer, at) in [(VIEW, VIEWER, 0x258), (OTHER_VIEW, OTHER_VIEWER, 0x128)] {
            m.pointer(v + VIEW_VIEWER, viewer);
            m.pointer(v + at, DATA);
            m.write(v + at + ARRAY_CAPACITY, &64i32.to_le_bytes());
            m.write(v + at + ARRAY_SIZE, &3i32.to_le_bytes());
        }
        put(&mut m, DISPLAY_AT + 0x290, DISPLAY_AT + 0x1000, "NYE 2027");
        m
    }

    pub(in crate::deck) fn found(m: &Image) -> Found {
        find(
            m,
            &[OTHER_LIST, LIST_AT],
            &[OTHER_VIEW, VIEW],
            &[DISPLAY_AT],
        )
        .unwrap()
    }

    /// **The track list's rows are the array in the view of its own
    /// viewer**, found by its shape wherever in the view it lies, whatever
    /// other track lists and views of the same rows stand beside them.
    #[test]
    fn the_track_list_and_its_rows_are_found() {
        let m = image();
        assert_eq!(
            found(&m),
            Found {
                list: LIST_AT,
                rows: VIEW + 0x258,
                display: Some(DISPLAY_AT)
            }
        );
    }

    /// **The related tracks panel's list is never the browser's**: it holds
    /// rows of the list's count in a view of its own viewer too, and only
    /// what that viewer is in tells it apart — with both in the browser's
    /// container, the two lists are no telling which.
    #[test]
    fn the_related_tracks_list_is_passed_over() {
        let mut m = image();
        assert_eq!(own(&m, OTHER_LIST), None);
        assert_eq!(own(&m, LIST_AT), Some(VIEWER));
        m.pointer(OTHER_VIEWER + COMPONENT_PARENT, CONTAINER);
        assert_eq!(own(&m, OTHER_LIST), Some(OTHER_VIEWER));
        let lists = [OTHER_LIST, LIST_AT];
        assert_eq!(find(&m, &lists, &[OTHER_VIEW, VIEW], &[DISPLAY_AT]), None);
    }

    /// **A list is read from its own object alone**: what follows it on the
    /// heap — here an environment block, as rekordbox's had — changes
    /// nothing.
    #[test]
    fn what_follows_a_list_on_the_heap_changes_nothing() {
        const LIST_SIZE: usize = 0x360;
        let mut m = image();
        put(
            &mut m,
            LIST_AT + LIST_SIZE + COMPONENT_NAME,
            LIST_AT + 0x9000,
            "OS=Windows_NT",
        );
        m.pointer(LIST_AT + LIST_SIZE + COMPONENT_PARENT, RELATED_AT);
        assert_eq!(found(&m).list, LIST_AT);
    }

    /// **The browser reads as rekordbox shows it**: the playlist, its rows in
    /// order, the selected one.
    #[test]
    fn the_browser_reads_as_shown() {
        let m = image();
        let b = read(&m, &found(&m)).unwrap();
        assert_eq!(b.playlist, "NYE 2027");
        assert_eq!(b.rows.len(), 3);
        assert_eq!(
            b.selected_row(),
            Some(&Row {
                title: "Odyssey".into(),
                artist: "Alfa Romero".into(),
                path: "spotify:track:b".into()
            })
        );
    }

    /// **The browser's own list with no rows is empty, found or not**: the
    /// rows of a search under way come into the same list.
    #[test]
    fn a_list_with_no_rows_is_empty() {
        let mut m = image();
        let f = found(&m);
        assert!(!empty(&m, &f));
        m.write(LIST_AT + LIST_ROWS, &0i32.to_le_bytes());
        assert!(empty(&m, &f) && !current(&m, &f));
        let gone = Found { list: DATA, ..f };
        assert!(!empty(&m, &gone));
    }

    /// **A selection past the rows is none, and a slot that is not a row
    /// makes the rows unread** — never another row read in its place; two
    /// views of the list's viewer and count are no telling which.
    #[test]
    fn what_cannot_be_vouched_for_reads_as_none() {
        let mut m = image();
        let f = found(&m);
        m.write(LIST_AT + LIST_SELECTED, &3i32.to_le_bytes());
        assert_eq!(selected(&m, &f), None);
        m.write(LIST_AT + LIST_SELECTED, &(-1i32).to_le_bytes());
        assert_eq!(selected(&m, &f), None);
        assert!(current(&m, &f));
        m.write(VIEW + 0x258 + ARRAY_SIZE, &5i32.to_le_bytes());
        assert!(!current(&m, &f), "the rows elsewhere");
        m.write(VIEW + 0x258 + ARRAY_SIZE, &3i32.to_le_bytes());
        m.pointer(DATA + 8, DISPLAY_AT);
        assert_eq!(rows(&m, &f), None);
        m.pointer(OTHER_VIEW + VIEW_VIEWER, VIEWER);
        assert_eq!(find(&m, &[LIST_AT], &[OTHER_VIEW, VIEW], &[]), None);
    }
}
