//! rekordbox's browser as its memory holds it (§6.2): the playlist open, its
//! rows in the order the list shows them, and the row selected — what
//! "load to deck" takes. Every object is found by its class's vtable
//! (`rekordbox::binary::classes`, `deck::heap`), so by name in any release
//! (BlackWorld, 7.2.19, 2026-12-03):
//!
//! ```text
//! browse::CustomTableListBox "TrackList" (+278)
//!                                  +30 rows · +40 the selected row · +98 ──► a base inside its BrowseListViewer
//! browse::BrowseColumnFilterView   +30 ──► its BrowseListViewer · a juce::Array of [db::RowDataTrack*]
//!                                  (data · room · how many), at +128 in one view, +258 in another
//! db::RowDataTrack                 +20 title · +98 path · +D0 artist
//! djplay::DisplayDataManager       +290 the open playlist's name, in its list (`display`)
//! ```
//!
//! Other filter views may hold the very same rows (the sub-browser's, the
//! related tracks'), so the list's rows are the view whose viewer is the
//! list's own model — the model's pointer taken back to its object's start
//! by its run-time type information (`rtti::whole`) — and the array is
//! found in the view by its shape, the list's count held, its first a row.
//! The related tracks panel's list is a "TrackList" as well, and keeps the
//! rows it last showed while the browser shows another playlist, so a list
//! inside a `browse::BrowseRelatedTracksView` — its `juce::Component` at
//! +270, a component's parent at +30 — is never the browser's. A selection
//! past the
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
use super::heap::words;
use super::memory::{Memory, Process};
use super::players::Vtables as PlayerVtables;
use super::reader::EXE;
use super::rtti::{class_of, whole};
use super::texts::text;

pub const LIST: &str = "browse::CustomTableListBox";
pub const ROWS: &str = "browse::BrowseColumnFilterView";
pub const ROW: &str = "db::RowDataTrack";
/// The track lists' component name.
const TRACK_LIST: &str = "TrackList";
const LIST_NAME: usize = 0x278;
/// The list's model: its `browse::BrowseListViewer`, pointed at by a base
/// inside it, which its rows' view points at whole.
const LIST_VIEWER: usize = 0x98;
const LIST_ROWS: usize = 0x30;
const LIST_SELECTED: usize = 0x40;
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
/// The related tracks panel, whose list is a "TrackList" too.
const RELATED: &str = "browse::BrowseRelatedTracksView";
/// The list's `juce::Component`, from the base its fields are read at: its
/// name, at +8 in it, is the list's +278.
const LIST_COMPONENT: usize = 0x270;
/// A `juce::Component`'s name, parent and bounds in its parent: its five
/// texts (name, id, title, description, help) come first.
const COMPONENT_NAME: usize = 0x8;
const COMPONENT_PARENT: usize = 0x30;
const COMPONENT_BOUNDS: usize = 0x38;
/// How many of a component's words [`explain`] shows, and of how many
/// components it is inside.
const COMPONENT_WORDS: usize = 40;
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

/// The rows' array of `list`: in the filter view whose viewer is the list's
/// model, of the list's count.
fn rows_of(mem: &dyn Memory, list: usize, views: &[usize]) -> Option<usize> {
    let count = i32_at(mem, list + LIST_ROWS).filter(|&n| n > 0)?;
    let model = mem.read_u64(list + LIST_VIEWER).ok()? as usize;
    let viewer = whole(mem, model)? as u64;
    let mut matching = views
        .iter()
        .copied()
        .filter(|&v| mem.read_u64(v + VIEW_VIEWER).ok() == Some(viewer))
        .filter_map(|v| rows_array(mem, v, count));
    let rows = matching.next()?;
    matching.next().is_none().then_some(rows)
}

/// The component `c` and those it is inside, at most [`ANCESTORS`] of them.
fn ancestors(mem: &dyn Memory, c: usize) -> impl Iterator<Item = usize> + '_ {
    iter::successors(Some(c), move |&c| {
        mem.read_u64(c + COMPONENT_PARENT)
            .ok()
            .filter(|&p| p >= 0x10000)
            .map(|p| p as usize)
    })
    .take(ANCESTORS)
}

/// Whether the list `l` is the related tracks panel's: a component inside
/// a `browse::BrowseRelatedTracksView`, not the browser's own.
fn related(mem: &dyn Memory, l: usize) -> bool {
    ancestors(mem, l + LIST_COMPONENT).any(|c| class_of(mem, c).as_deref() == Some(RELATED))
}

/// The component `c` and those it is inside, a line each: its class, name,
/// bounds in its parent, and its first [`COMPONENT_WORDS`] words.
fn ancestry(mem: &dyn Memory, c: usize) -> Vec<String> {
    let mut out = Vec::new();
    for (depth, c) in ancestors(mem, c).enumerate() {
        let bounds: Vec<i32> = (0..4)
            .filter_map(|i| i32_at(mem, c + COMPONENT_BOUNDS + i * 4))
            .collect();
        let words: Vec<String> = (0..COMPONENT_WORDS)
            .map(|i| {
                let w = mem.read_u64(c + i * 8).unwrap_or(0);
                format!("{w:x}")
            })
            .collect();
        out.push(format!(
            "  {:width$}{c:#x} {:?} {:?} bounds {bounds:?}\n  {:width$}  {}",
            "",
            class_of(mem, c),
            text(mem, c + COMPONENT_NAME),
            "",
            words.join(" "),
            width = depth * 2
        ));
    }
    out
}

/// Why [`find`] finds what it does: each list by its name, if it has one,
/// those named
/// "TrackList" with their count, model and the viewer it is taken back to,
/// and each view of that viewer with the rows' array found in it — a line
/// each.
pub fn explain(mem: &dyn Memory, lists: &[usize], views: &[usize]) -> Vec<String> {
    let mut out = vec![format!("{} lists, {} views", lists.len(), views.len())];
    for &l in lists {
        let name = text(mem, l + LIST_NAME);
        if name.as_deref() != Some(TRACK_LIST) {
            if let Some(n) = name.filter(|n| !n.is_empty()) {
                out.push(format!("list {l:#x}: named {n:?}"));
            }
            continue;
        }
        let count = i32_at(mem, l + LIST_ROWS);
        let model = mem.read_u64(l + LIST_VIEWER).ok();
        let viewer = model.and_then(|m| whole(mem, m as usize));
        out.push(format!(
            "list {l:#x}: count {count:?}, selected {:?}, model {model:#x?}, viewer {viewer:#x?}",
            i32_at(mem, l + LIST_SELECTED)
        ));
        out.extend(ancestry(mem, l + LIST_COMPONENT));
        for &v in views {
            let of = mem.read_u64(v + VIEW_VIEWER).ok();
            if of.is_some() && of == viewer.map(|w| w as u64) {
                let array = count.and_then(|n| rows_array(mem, v, n));
                out.push(format!("  view {v:#x}: its rows' array {array:#x?}"));
            }
        }
    }
    out
}

/// Of the objects `lists`, `views` and `displays` of their classes, the
/// track lists, each with its rows' array and the display data: the lists
/// named "TrackList" whose model a filter view shows with an array of its
/// rows, but for the related tracks panel's ([`related`]): it is a
/// "TrackList" too, and keeps the rows it last showed, whole, while the
/// browser shows another playlist (BlackWorld, 2026-12-03).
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
        .filter(|&l| text(mem, l + LIST_NAME).as_deref() == Some(TRACK_LIST))
        .filter(|&l| !related(mem, l))
        .filter_map(|list| {
            Some(Found {
                list,
                rows: rows_of(mem, list, views)?,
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

/// The list's rows, in its order; none when they cannot be vouched for — a
/// slot that is not a `RowDataTrack`, a count past reason.
pub fn rows(mem: &dyn Memory, f: &Found) -> Option<Vec<Row>> {
    let n = usize::try_from(i32_at(mem, f.rows + ARRAY_SIZE)?).ok()?;
    if n > ROWS_MAX {
        return None;
    }
    let data = mem.read_u64(f.rows).ok()? as usize;
    (0..n)
        .map(|i| {
            let r = mem.read_u64(data + i * 8).ok()? as usize;
            if class_of(mem, r)?.as_str() != ROW {
                return None;
            }
            Some(Row {
                title: text(mem, r + ROW_TITLE)?,
                artist: text(mem, r + ROW_ARTIST)?,
                path: text(mem, r + ROW_PATH)?,
            })
        })
        .collect()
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

/// The browser's classes' vtables' RVAs in rekordbox's executable, and
/// where in a list object each of its class's bases lies.
#[derive(Debug, Clone)]
pub struct Vtables {
    pub list: u32,
    /// The list class's vtables' offsets into its objects: the list's
    /// fields are read from one of its bases, not from its start.
    pub list_bases: Vec<u32>,
    pub rows: u32,
    pub display: Option<u32>,
    /// The browse tree's item classes (`deck::tree`): its sources',
    /// folders' and playlists'.
    pub tree: Vec<u32>,
    /// The decks' players' (`deck::players`): whether a deck the browser
    /// would load plays.
    pub players: Option<PlayerVtables>,
}

/// Each of `objects` at each of `bases`: the places a list's fields may be
/// read from, the base its name stands in telling which.
pub fn at_bases(objects: &[usize], bases: &[u32]) -> Vec<usize> {
    objects
        .iter()
        .flat_map(|&o| bases.iter().map(move |&b| o + b as usize))
        .collect()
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

/// The browser's objects searched for in `process`'s heap ([`find`]).
pub fn search(process: &Process, vt: &Vtables) -> Option<Found> {
    let base = process.base();
    let of = |rva: u32| words(process, (base + rva as usize) as u64, OBJECTS);
    find(
        process,
        &at_bases(&of(vt.list), &vt.list_bases),
        &of(vt.rows),
        &vt.display.map(of).unwrap_or_default(),
    )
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
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::{base_of, object};
    use crate::deck::texts::TEXT_MAX;

    const BASE: usize = 0x1_4000_0000;
    const LIST_AT: usize = 0x2000_0000;
    const OTHER_LIST: usize = 0x2001_0000;
    const VIEW: usize = 0x2100_0000;
    const OTHER_VIEW: usize = 0x2101_0000;
    const DISPLAY_AT: usize = 0x2200_0000;
    const DATA: usize = 0x2300_0000;
    const VIEWER: usize = 0x2500_0000;
    const OTHER_VIEWER: usize = 0x2501_0000;
    const RELATED_AT: usize = 0x2600_0000;
    /// Where in a viewer its list-model base lies.
    const MODEL: usize = 0x128;

    /// A text `t` at `at`, pointed at from `from`.
    fn put(m: &mut Image, from: usize, at: usize, t: &str) {
        let mut b = t.as_bytes().to_vec();
        b.resize(TEXT_MAX, 0);
        m.write(at, &b);
        m.pointer(from, at);
    }

    /// NYE 2027's three rows, the second selected; the related tracks
    /// panel's list box, also a "TrackList" of three rows, inside its view
    /// by way of a viewer, and its filter view of the same rows beside them.
    fn image() -> Image {
        let mut m = Image::at(BASE);
        let row_vt = 0x1_4500_3010;
        let rows = [
            ("Love Without Tragedy", "Rihanna", "spotify:track:a"),
            ("Odyssey", "Alfa Romero", "spotify:track:b"),
            ("Poison", "Adam Sellouk", "spotify:track:c"),
        ];
        let mut data = Vec::new();
        for (i, (title, artist, path)) in rows.iter().enumerate() {
            let r = 0x2400_0000 + i * 0x10_000;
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
            data.extend((r as u64).to_le_bytes());
        }
        m.write(DATA, &data);
        // Each list's model is a base 0x128 into its viewer.
        let viewer_vt = 0x1_4500_4010;
        base_of(
            &mut m,
            ".?AVBrowseListViewer@browse@@",
            0x700_4000,
            0x1_4600_4000,
            viewer_vt,
            VIEWER + MODEL,
            MODEL as u32,
        );
        m.pointer(OTHER_VIEWER + MODEL, viewer_vt);
        for (l, viewer) in [(LIST_AT, VIEWER), (OTHER_LIST, OTHER_VIEWER)] {
            put(&mut m, l + LIST_NAME, l + 0x8000, "TrackList");
            m.pointer(l + LIST_VIEWER, viewer + MODEL);
            m.write(l + LIST_ROWS, &3i32.to_le_bytes());
            m.write(l + LIST_SELECTED, &1i32.to_le_bytes());
        }
        // The related tracks panel's list is inside its view, by way of a
        // component of another class.
        object(
            &mut m,
            ".?AVBrowseRelatedTracksView@browse@@",
            0x700_5000,
            0x1_4600_5000,
            0x1_4500_5010,
            RELATED_AT,
        );
        let between = RELATED_AT + 0x1_0000;
        m.pointer(OTHER_LIST + LIST_COMPONENT + COMPONENT_PARENT, between);
        m.pointer(between + COMPONENT_PARENT, RELATED_AT);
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

    fn found(m: &Image) -> Found {
        find(
            m,
            &[OTHER_LIST, LIST_AT],
            &[OTHER_VIEW, VIEW],
            &[DISPLAY_AT],
        )
        .unwrap()
    }

    /// **The track list's rows are the array in the view of its own
    /// model**, found by its shape wherever in the view it lies, whatever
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
    /// rows of the list's count in a view of its own model too, and only
    /// what it is inside tells it apart — taken out of its view, the two
    /// lists are no telling which.
    #[test]
    fn the_related_tracks_list_is_passed_over() {
        let mut m = image();
        assert!(related(&m, OTHER_LIST));
        assert!(!related(&m, LIST_AT));
        let between = RELATED_AT + 0x1_0000;
        m.write(between + COMPONENT_PARENT, &0u64.to_le_bytes());
        assert!(!related(&m, OTHER_LIST));
        let lists = [OTHER_LIST, LIST_AT];
        assert_eq!(find(&m, &lists, &[OTHER_VIEW, VIEW], &[DISPLAY_AT]), None);
    }

    /// **A list object is tried at each of its class's bases**: the list
    /// rekordbox keeps 0xF0 into its object is found from the object's
    /// start.
    #[test]
    fn a_list_is_found_at_its_base() {
        let m = image();
        assert_eq!(
            at_bases(&[0x100, 0x2000], &[0, 0xF0]),
            [0x100, 0x1F0, 0x2000, 0x20F0]
        );
        let lists = at_bases(&[OTHER_LIST - 0xF0, LIST_AT - 0xF0], &[0, 0xF0]);
        assert_eq!(
            find(&m, &lists, &[OTHER_VIEW, VIEW], &[DISPLAY_AT]),
            Some(found(&m))
        );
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
