//! rekordbox's browser as its memory holds it (§6.2): the playlist open, its
//! rows in the order the list shows them, and the row selected — what
//! "load to deck" takes. Every object is found by its class's vtable
//! (`rekordbox::binary::classes`, `deck::heap`), so by name in any release
//! (BlackWorld, 7.2.19, 2026-12-03):
//!
//! ```text
//! browse::CustomTableListBox "TrackList" (+278) "ListView" (+280)
//!                                  +30 rows · +40 the selected row · +2A0 ──► its BrowseListViewer
//! browse::BrowseColumnFilterView   +30 ──► its BrowseListViewer · +128 ──► [db::RowDataTrack*] · +134 how many
//! db::RowDataTrack                 +20 title · +98 path · +D0 artist
//! djplay::DisplayDataManager       +290 the open playlist's name
//! ```
//!
//! The browser's list shares its component id "TrackList" with the
//! sub-browser's, the related tracks' and the suggestions', and is told from
//! them by its name "ListView"; its rows' view is the one sharing its
//! viewer, since the other lists may hold the very same rows. A selection
//! past the rows, or a row that is not a `RowDataTrack`, reads as none —
//! never as another row.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;
use serde::Serialize;

use super::heap::words;
use super::memory::{Memory, Process};
use super::reader::EXE;
use super::rtti::class_of;
use super::texts::text;

pub const LIST: &str = "browse::CustomTableListBox";
pub const ROWS: &str = "browse::BrowseColumnFilterView";
pub const ROW: &str = "db::RowDataTrack";
pub const DISPLAY: &str = "djplay::DisplayDataManager";
/// The track lists' component id: the browser's list, the sub-browser's,
/// the related tracks' and the suggestions' all carry it.
const TRACK_LIST: &str = "TrackList";
/// The browser's own list's component name, beside the id.
const LIST_VIEW: &str = "ListView";
const LIST_NAME: usize = 0x278;
const LIST_VIEW_NAME: usize = 0x280;
/// The list's `browse::BrowseListViewer`, which its rows' view shares.
const LIST_VIEWER: usize = 0x2A0;
const LIST_ROWS: usize = 0x30;
const LIST_SELECTED: usize = 0x40;
const VIEW_VIEWER: usize = 0x30;
const ROWS_DATA: usize = 0x128;
const ROWS_SIZE: usize = 0x134;
const ROW_TITLE: usize = 0x20;
const ROW_PATH: usize = 0x98;
const ROW_ARTIST: usize = 0xD0;
const DISPLAY_PLAYLIST: usize = 0x290;
/// The most rows a list is read for.
const ROWS_MAX: usize = 5000;

/// One row of the list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
    pub rows: usize,
    pub display: Option<usize>,
}

fn i32_at(mem: &dyn Memory, at: usize) -> Option<i32> {
    let mut b = [0u8; 4];
    mem.read_into(at, &mut b).ok()?;
    Some(i32::from_le_bytes(b))
}

/// Of the objects `lists`, `views` and `displays` of their classes, the
/// track list, the filter view holding its rows, and the display data: the
/// "TrackList" named "ListView", the one view sharing its viewer whose
/// count is its rows'.
pub fn find(
    mem: &dyn Memory,
    lists: &[usize],
    views: &[usize],
    displays: &[usize],
) -> Option<Found> {
    let mut named = lists.iter().copied().filter(|&l| {
        text(mem, l + LIST_NAME).as_deref() == Some(TRACK_LIST)
            && text(mem, l + LIST_VIEW_NAME).as_deref() == Some(LIST_VIEW)
    });
    let list = named.next()?;
    if named.next().is_some() {
        return None;
    }
    let count = i32_at(mem, list + LIST_ROWS)?;
    let viewer = mem.read_u64(list + LIST_VIEWER).ok().filter(|&p| p != 0)?;
    let mut matching = views.iter().copied().filter(|&v| {
        mem.read_u64(v + VIEW_VIEWER).ok() == Some(viewer)
            && i32_at(mem, v + ROWS_SIZE) == Some(count)
            && mem.read_u64(v + ROWS_DATA).is_ok_and(|d| d != 0)
    });
    let rows = matching.next()?;
    if matching.next().is_some() {
        return None;
    }
    Some(Found {
        list,
        rows,
        display: displays.first().copied(),
    })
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
    let n = usize::try_from(i32_at(mem, f.rows + ROWS_SIZE)?).ok()?;
    if n > ROWS_MAX {
        return None;
    }
    let data = mem.read_u64(f.rows + ROWS_DATA).ok()? as usize;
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

/// The open playlist's name.
pub fn playlist(mem: &dyn Memory, f: &Found) -> String {
    f.display
        .and_then(|d| text(mem, d + DISPLAY_PLAYLIST))
        .unwrap_or_default()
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
#[derive(Debug, Clone, Copy)]
pub struct Vtables {
    pub list: u32,
    pub rows: u32,
    pub display: Option<u32>,
}

/// How often the selection is read; the rows are read every [`ROWS_EVERY`]
/// of these.
pub const PERIOD: Duration = Duration::from_millis(20);
const ROWS_EVERY: u32 = 25;
/// How long before the objects are searched for again when not found.
const RESEARCH: Duration = Duration::from_secs(2);
/// The most objects of a class taken from the heap.
const OBJECTS: usize = 64;

/// The browser's objects searched for in `process`'s heap.
fn search(process: &Process, vt: &Vtables) -> Option<Found> {
    let base = process.base();
    let of = |rva: u32| words(process, (base + rva as usize) as u64, OBJECTS);
    find(
        process,
        &of(vt.list),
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
    use crate::deck::rtti::build::object;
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

    /// A text `t` at `at`, pointed at from `from`.
    fn put(m: &mut Image, from: usize, at: usize, t: &str) {
        let mut b = t.as_bytes().to_vec();
        b.resize(TEXT_MAX, 0);
        m.write(at, &b);
        m.pointer(from, at);
    }

    /// NYE 2027's three rows, the second selected; the sub-browser's list
    /// box, also a "TrackList", and its filter view of the same rows beside
    /// them.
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
        for (l, name, viewer) in [
            (LIST_AT, "ListView", VIEWER),
            (OTHER_LIST, "subListView", OTHER_VIEWER),
        ] {
            put(&mut m, l + LIST_NAME, l + 0x8000, "TrackList");
            put(&mut m, l + LIST_VIEW_NAME, l + 0x9000, name);
            m.pointer(l + LIST_VIEWER, viewer);
            m.write(l + LIST_ROWS, &3i32.to_le_bytes());
            m.write(l + LIST_SELECTED, &1i32.to_le_bytes());
        }
        // Both views hold the same rows, as the sub-browser holds the
        // playlist the browser shows: only the viewer tells them apart.
        for (v, viewer) in [(VIEW, VIEWER), (OTHER_VIEW, OTHER_VIEWER)] {
            m.pointer(v + VIEW_VIEWER, viewer);
            m.pointer(v + ROWS_DATA, DATA);
            m.write(v + ROWS_SIZE, &3i32.to_le_bytes());
        }
        put(
            &mut m,
            DISPLAY_AT + DISPLAY_PLAYLIST,
            DISPLAY_AT + 0x1000,
            "NYE 2027",
        );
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

    /// **The track list is the "TrackList" named "ListView", its rows the
    /// view sharing its viewer**, whatever other track lists and views of
    /// the same rows stand beside them.
    #[test]
    fn the_track_list_and_its_rows_are_found() {
        let m = image();
        assert_eq!(
            found(&m),
            Found {
                list: LIST_AT,
                rows: VIEW,
                display: Some(DISPLAY_AT)
            }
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
        m.pointer(DATA + 8, DISPLAY_AT);
        assert_eq!(rows(&m, &f), None);
        m.pointer(OTHER_VIEW + VIEW_VIEWER, VIEWER);
        assert_eq!(find(&m, &[LIST_AT], &[OTHER_VIEW, VIEW], &[]), None);
    }
}
