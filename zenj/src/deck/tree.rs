//! rekordbox's browse tree as its memory holds it: each source, folder and
//! playlist a JUCE `TreeViewItem` (`browse::CategoryTreeViewItem`,
//! `browse::FolderListTreeViewItem`, and the sources' own classes), found by
//! its class's vtable (BlackWorld, 7.2.19, 2026-12-03):
//!
//! ```text
//! +20 the tree view it is in        +28 its parent item (null at a root)
//! +30 its children: a pointer to their item pointers, +3C how many
//! +40 its top, in pixels from the tree's top     +44 its own row's height
//! +48 its height with its open children (0 while a parent is closed)
//! +54 its id, counted up as items are made
//! +58 its flags, one bit each               +5C open: 0 as made, 1 closed, 2 open
//! +E0 its name
//! ```

use std::{iter, ptr};

use super::memory::{address, Memory};
use super::texts::text;

const PARENT: usize = 0x28;
/// Where the fields read in one go start, and how many bytes they are.
const FIELDS: usize = 0x30;
const FIELDS_LEN: usize = 0x30;
const NAME: usize = 0xE0;
/// The most children an item is read with: more is not a tree item.
const CHILDREN_MAX: usize = 4096;
/// The deepest an item's children are read to.
const DEPTH: usize = 12;
/// The most items one read takes in: all of Spotify's tree and TIDAL's are
/// some hundreds. What is found by its class's vtable may be no item any more,
/// and words read as children lead on without end.
const ITEMS_MAX: usize = 20_000;

/// Whether an item's children show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Openness {
    /// As the item was made: its tree's default.
    Default,
    Closed,
    Open,
    /// A value no item was seen to hold.
    Other(u32),
}

impl From<u32> for Openness {
    fn from(v: u32) -> Openness {
        match v {
            0 => Openness::Default,
            1 => Openness::Closed,
            2 => Openness::Open,
            v => Openness::Other(v),
        }
    }
}

/// One item of the tree, with its children.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub at: usize,
    pub vtable: u64,
    pub name: String,
    /// Its top, in pixels from the tree's top: as it was when last laid
    /// out, which a closed folder's items keep.
    pub y: i32,
    /// Its own row's height.
    pub height: i32,
    /// Its height with its open children; 0 while hidden.
    pub total: i32,
    pub uid: u32,
    pub flags: u8,
    pub openness: Openness,
    pub children: Vec<Item>,
}

/// The flag of the item the tree's cursor is on: what up and down move.
const SELECTED: u8 = 1;

/// Whether two names are the same item's: as rekordbox shows them, a
/// trailing space and case aside.
pub fn same_name(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

impl Item {
    /// Whether the tree's cursor is on it.
    pub fn selected(&self) -> bool {
        self.flags & SELECTED != 0
    }

    /// Whether its children show: as memory says, open or closed — closed
    /// as made — and where memory holds no openness an item was seen to hold
    /// (TIDAL's own item, BlackWorld, 2026-12-03), by its height with its
    /// children, laid out anew whenever it opens or closes: more than its
    /// own row's. The tops of a closed item's children are no guide: they
    /// keep the places they had while it was open.
    pub fn shows_children(&self) -> bool {
        match self.openness {
            Openness::Open => true,
            Openness::Closed | Openness::Default => false,
            Openness::Other(_) => self.total > self.height,
        }
    }

    /// The rows it shows, itself first, each open item's children under it.
    pub fn rows(&self) -> Vec<&Item> {
        let mut out = vec![self];
        if self.shows_children() {
            for c in &self.children {
                out.extend(c.rows());
            }
        }
        out
    }

    /// Which of its rows the cursor is on; none when none is flagged.
    pub fn cursor(&self) -> Option<usize> {
        self.rows().iter().position(|r| r.selected())
    }

    /// The first item below it named `name`, in the tree's order, with the
    /// items between: from its child down to the item itself. A tab not
    /// showing, its row of no height, holds none.
    pub fn path(&self, name: &str) -> Option<Vec<&Item>> {
        for c in self.children.iter().filter(|c| c.height > 0) {
            if same_name(&c.name, name) {
                return Some(vec![c]);
            }
            if let Some(mut p) = c.path(name) {
                p.insert(0, c);
                return Some(p);
            }
        }
        None
    }

    /// The items below it with none below them, in the tree's order, shown
    /// or not, each with the names of the items it is in below this one:
    /// its playlists, and the folders whose items are not made yet — a
    /// folder's are made as it is first opened, and its class and openness
    /// are a playlist's (BlackWorld, 2026-12-03), so forward tells them
    /// apart. A tab not showing, its row of no height, is none.
    pub fn leaves(&self) -> Vec<(Vec<String>, &Item)> {
        self.children
            .iter()
            .flat_map(|c| match c.children.is_empty() {
                true if c.height > 0 => vec![(Vec::new(), c)],
                true => vec![],
                false => c
                    .leaves()
                    .into_iter()
                    .map(|(mut within, l)| {
                        within.insert(0, c.name.trim().to_string());
                        (within, l)
                    })
                    .collect(),
            })
            .collect()
    }

    /// It or the first item below it named `name`.
    pub fn find(&self, name: &str) -> Option<&Item> {
        match same_name(&self.name, name) {
            true => Some(self),
            false => self.children.iter().find_map(|c| c.find(name)),
        }
    }

    /// The item at `path`, each name an item below the one before: the
    /// items on the way from its child, as far as they are made.
    pub fn walk(&self, path: &[&str]) -> (Vec<&Item>, bool) {
        let mut items: Vec<&Item> = Vec::new();
        for name in path {
            let below = items.last().copied().unwrap_or(self);
            match below.path(name) {
                Some(p) => items.extend(p),
                None => return (items, false),
            }
        }
        (items, true)
    }
}

/// What the keys do next to reach an item of a tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The cursor is on it.
    At,
    /// Down this many rows (up, below zero).
    Move(i64),
    /// The cursor is on a closed folder the item is in: forward opens it.
    Open,
    /// No item of that name is in the tree.
    Missing,
}

/// The way from the tree's cursor to the item at `path` below `root`, each
/// name an item below the one before — one name, the first item so named:
/// to it, or first to the closed folder it is in — `root` itself, when it
/// is closed (TIDAL's, BlackWorld, 2026-12-03). A folder on the way whose
/// items are not made yet is gone to and forward pressed on it as well:
/// they are made as it opens, and one that reads open with none (TIDAL's
/// Playlists) closes and opens again. With no row selected the cursor is taken for the
/// first. Names are needed in full where one is used more than once:
/// TIDAL's every genre holds a Tracks, Albums and Playlists, as its My
/// Collection does.
pub fn route(root: &Item, path: &[&str]) -> Route {
    let (below, made) = root.walk(path);
    let way: Vec<&Item> = iter::once(root).chain(below).collect();
    // Short of the item past one whose items are shown: not there.
    let end = way[way.len() - 1];
    if !made && end.shows_children() && !end.children.is_empty() {
        return Route::Missing;
    }
    let rows = root.rows();
    let row = |it: &Item| rows.iter().position(|r| ptr::eq(*r, it));
    let at = root.cursor().unwrap_or(0) as i64;
    let last = way.len() - 1;
    for (i, it) in way.iter().enumerate() {
        let Some(r) = row(it) else {
            return Route::Missing;
        };
        let r = r as i64;
        // A folder on the way whose next item on it is not shown is closed;
        // so is the last made, short of the item.
        let folder = match i < last {
            true => row(way[i + 1]).is_none(),
            false => !made,
        };
        match (r == at, folder) {
            (true, true) => return Route::Open,
            (true, false) if i == last => return Route::At,
            (false, true) => return Route::Move(r - at),
            (false, false) if i == last => return Route::Move(r - at),
            _ => {}
        }
    }
    Route::Missing
}

fn i32_at(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The item at `at`, with its children: those that say it is their parent.
/// None when it cannot be read, or holds more than any tree does.
pub fn item(mem: &dyn Memory, at: usize) -> Option<Item> {
    let mut left = ITEMS_MAX;
    read(mem, at, 0, &mut left).filter(|_| left > 0)
}

fn read(mem: &dyn Memory, at: usize, depth: usize, left: &mut usize) -> Option<Item> {
    *left = left.checked_sub(1)?;
    let vtable = mem.read_u64(at).ok()?;
    let mut b = [0u8; FIELDS_LEN];
    mem.read_into(at + FIELDS, &mut b).ok()?;
    let list = address(u64::from_le_bytes(b[..8].try_into().ok()?));
    let count = usize::try_from(i32_at(&b, 0xC)).ok()?;
    if count > CHILDREN_MAX {
        return None;
    }
    let children = match list.filter(|_| depth < DEPTH) {
        Some(list) => (0..count)
            .filter_map(|i| address(mem.read_u64(list + 8 * i).ok()?))
            .filter(|&c| mem.read_u64(c + PARENT).ok() == Some(at as u64))
            .map_while(|c| (*left > 0).then(|| read(mem, c, depth + 1, left)))
            .flatten()
            .collect(),
        None => Vec::new(),
    };
    Some(Item {
        at,
        vtable,
        name: text(mem, at + NAME).unwrap_or_default(),
        y: i32_at(&b, 0x10),
        height: i32_at(&b, 0x14),
        total: i32_at(&b, 0x18),
        uid: i32_at(&b, 0x24) as u32,
        flags: b[0x28],
        openness: Openness::from(i32_at(&b, 0x2C) as u32),
        children,
    })
}

/// Of `objects`, the tree items found by their classes, those at a tree's
/// root: with no parent, or a parent not among them — in address order.
pub fn roots(mem: &dyn Memory, objects: &[usize]) -> Vec<usize> {
    let mut roots: Vec<usize> = objects
        .iter()
        .copied()
        .filter(|&o| match mem.read_u64(o + PARENT) {
            Ok(0) => true,
            Ok(p) => !objects.contains(&(p as usize)),
            Err(_) => false,
        })
        .collect();
    roots.sort_unstable();
    roots.dedup();
    roots
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::texts::TEXT_MAX;

    const SPOTIFY: usize = 0x3000_0000;
    const NYE: usize = 0x3000_1000;
    const MADE: usize = 0x3000_2000;
    const LIST: usize = 0x3000_8000;

    /// An item's bytes: its vtable, parent, children and fields — its top,
    /// total height, id, flags and openness — as BlackWorld's were read, its
    /// name's pointer at +E0.
    fn put(
        m: &mut Image,
        at: usize,
        parent: usize,
        children: (usize, i32),
        f: [i32; 5],
        name: &str,
    ) {
        let [y, total, uid, flags, open] = f;
        let mut b = vec![0u8; 0x100];
        b[..8].copy_from_slice(&0x7ff7_5256_8d38u64.to_le_bytes());
        b[0x28..0x30].copy_from_slice(&(parent as u64).to_le_bytes());
        b[0x30..0x38].copy_from_slice(&(children.0 as u64).to_le_bytes());
        b[0x3C..0x40].copy_from_slice(&children.1.to_le_bytes());
        b[0x40..0x44].copy_from_slice(&y.to_le_bytes());
        b[0x44..0x48].copy_from_slice(&15i32.to_le_bytes());
        b[0x48..0x4C].copy_from_slice(&total.to_le_bytes());
        b[0x4C..0x50].copy_from_slice(&(-1i32).to_le_bytes());
        b[0x54..0x58].copy_from_slice(&uid.to_le_bytes());
        b[0x58] = flags as u8;
        b[0x5C..0x60].copy_from_slice(&open.to_le_bytes());
        let text = at + 0x800;
        b[0xE0..0xE8].copy_from_slice(&(text as u64).to_le_bytes());
        m.write(at, &b);
        let mut t = name.as_bytes().to_vec();
        t.resize(TEXT_MAX, 0);
        m.write(text, &t);
    }

    fn image() -> Image {
        let mut m = Image::at(0x1_4000_0000);
        let spotify = [0, 45, 0xb0d, 2, 2];
        put(&mut m, SPOTIFY, 0, (LIST, 2), spotify, "Spotify");
        let made = [15, 15, 0xb16, 2, 1];
        put(&mut m, MADE, SPOTIFY, (0, 0), made, "Made to DJ");
        let nye = [30, 15, 0xb20, 3, 0];
        put(&mut m, NYE, SPOTIFY, (0, 0), nye, "NYE 2027");
        let mut list = Vec::new();
        list.extend_from_slice(&(MADE as u64).to_le_bytes());
        list.extend_from_slice(&(NYE as u64).to_le_bytes());
        m.write(LIST, &list);
        m
    }

    /// **An item is read with its fields and its children in order.**
    #[test]
    fn an_item_is_read_with_its_children() {
        let m = image();
        let s = item(&m, SPOTIFY).expect("Spotify's item");
        assert_eq!(
            (s.name.as_str(), s.total, s.uid, s.openness),
            ("Spotify", 45, 0xb0d, Openness::Open)
        );
        let names: Vec<&str> = s.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["Made to DJ", "NYE 2027"]);
        let nye = &s.children[1];
        assert_eq!(
            (nye.at, nye.y, nye.height, nye.flags, nye.openness),
            (NYE, 30, 15, 3, Openness::Default)
        );
        assert_eq!(s.children[0].openness, Openness::Closed);
    }

    /// **What is no child is not followed**: a word that leads to an item of
    /// another parent, or back to the item itself, is none of its children.
    #[test]
    fn only_an_items_own_children_are_read() {
        let mut m = image();
        let stray = 0x3000_3000;
        put(&mut m, stray, MADE, (LIST, 2), [0, 15, 1, 2, 2], "Stray");
        let mut list = Vec::new();
        for at in [stray, NYE, SPOTIFY] {
            list.extend_from_slice(&(at as u64).to_le_bytes());
        }
        m.write(LIST, &list);
        let f = [0, 45, 0xb0d, 2, 2];
        put(&mut m, SPOTIFY, 0, (LIST, 3), f, "Spotify");
        let s = item(&m, SPOTIFY).expect("Spotify's item");
        let names: Vec<&str> = s.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["NYE 2027"]);
    }

    /// **A word that can be no address is none of an item's children**, and
    /// none is where its children are: a field's offset is never added to it.
    #[test]
    fn a_word_that_is_no_address_is_no_child() {
        let mut m = image();
        let mut list = Vec::new();
        for word in [u64::MAX, 1 << 63, NYE as u64, u64::MAX - 0x20, 7] {
            list.extend_from_slice(&word.to_le_bytes());
        }
        m.write(LIST, &list);
        let f = [0, 45, 0xb0d, 2, 2];
        put(&mut m, SPOTIFY, 0, (LIST, 5), f, "Spotify");
        let s = item(&m, SPOTIFY).expect("Spotify's item");
        let names: Vec<&str> = s.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["NYE 2027"]);
        put(&mut m, SPOTIFY, 0, (usize::MAX - 7, 5), f, "Spotify");
        let s = item(&m, SPOTIFY).expect("Spotify's item");
        assert!(s.children.is_empty());
    }

    /// **A read ends whatever memory holds**: an item that is its own parent
    /// and child many times over is no tree.
    #[test]
    fn an_endless_tree_is_none() {
        let mut m = Image::at(0x1_4000_0000);
        put(&mut m, NYE, NYE, (LIST, 64), [0, 15, 1, 2, 2], "Loop");
        m.write(LIST, &(NYE as u64).to_le_bytes().repeat(64));
        assert_eq!(item(&m, NYE), None);
    }

    fn it(name: &str, flags: u8, openness: Openness, children: Vec<Item>) -> Item {
        Item {
            at: 0,
            vtable: 0,
            name: name.into(),
            y: 0,
            height: 15,
            total: 15,
            uid: 0,
            flags,
            openness,
            children,
        }
    }

    /// Spotify's tree as BlackWorld's showed it, Made to DJ closed, the
    /// cursor on `selected`.
    fn spotify(selected: &str) -> Item {
        let leaf = |n: &str| {
            let f = if n == selected { 3 } else { 2 };
            it(n, f, Openness::Default, vec![])
        };
        let library = vec![leaf("Liked Songs"), leaf("NYE 2027 "), leaf("NYE Next")];
        let made = vec![leaf("Hip Hop"), leaf("R&B")];
        let flags = |n: &str| if n == selected { 3 } else { 2 };
        it(
            "Spotify",
            2,
            Openness::Open,
            vec![
                it(
                    "Your Library",
                    flags("Your Library"),
                    Openness::Open,
                    library,
                ),
                it("Made to DJ", flags("Made to DJ"), Openness::Closed, made),
            ],
        )
    }

    /// **The shown rows are each open item's children under it**: a closed
    /// folder's are not.
    #[test]
    fn the_rows_shown_are_the_open_items() {
        let s = spotify("NYE Next");
        let names: Vec<&str> = s.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Spotify",
                "Your Library",
                "Liked Songs",
                "NYE 2027 ",
                "NYE Next",
                "Made to DJ"
            ]
        );
    }

    /// **The leaves are every item below with none below it**, a closed
    /// folder's too and a folder not opened yet; a tab not showing is not.
    #[test]
    fn the_leaves_are_the_items_with_none_below() {
        let mut s = spotify("NYE Next");
        s.children
            .push(it("Unopened", 2, Openness::Default, vec![]));
        let mut tab = it("Other Tab", 2, Openness::Default, vec![]);
        tab.height = 0;
        s.children.push(tab);
        let leaves: Vec<(Vec<String>, &str)> = s
            .leaves()
            .into_iter()
            .map(|(w, l)| (w, l.name.as_str()))
            .collect();
        let lib = || vec!["Your Library".to_string()];
        let made = || vec!["Made to DJ".to_string()];
        assert_eq!(
            leaves,
            [
                (lib(), "Liked Songs"),
                (lib(), "NYE 2027 "),
                (lib(), "NYE Next"),
                (made(), "Hip Hop"),
                (made(), "R&B"),
                (vec![], "Unopened")
            ]
        );
    }

    /// **The way to a playlist is counted in rows from the cursor**, by its
    /// name as shown; a closed folder it is in is reached and opened first.
    #[test]
    fn the_way_is_counted_from_the_cursor() {
        let to = |at: &str, path: &[&str]| route(&spotify(at), path);
        assert_eq!(to("NYE Next", &["nye 2027"]), Route::Move(-1));
        assert_eq!(to("Liked Songs", &["NYE Next"]), Route::Move(2));
        assert_eq!(to("NYE Next", &["NYE Next"]), Route::At);
        assert_eq!(to("Liked Songs", &["R&B"]), Route::Move(3));
        assert_eq!(to("Made to DJ", &["R&B"]), Route::Open);
        assert_eq!(to("Made to DJ", &["Made to DJ", "R&B"]), Route::Open);
        assert_eq!(to("NYE Next", &["Nowhere"]), Route::Missing);
        assert_eq!(to("NYE Next", &["Your Library", "Nowhere"]), Route::Missing);
        assert_eq!(to("none", &["NYE Next"]), Route::Move(4));
        // The tab not showing holds nothing: missing, to be looked for there.
        let mut s = spotify("NYE Next");
        s.children[1].height = 0;
        assert_eq!(route(&s, &["Made to DJ", "R&B"]), Route::Missing);
        let s = spotify("NYE Next");
        assert_eq!(s.find("your library").map(|i| i.children.len()), Some(3));
    }

    /// TIDAL's tree as BlackWorld's memory held it (2026-12-03), closed on
    /// the screen, the cursor on it: its own item's openness a value no item
    /// holds, its height its own row's, its items at the places they had
    /// while open; My Collection closed, Recommend closed as made.
    fn tidal() -> Item {
        let at = |name: &str, y: i32, openness, children| Item {
            y,
            ..it(name, 2, openness, children)
        };
        let leaf = |name: &str, y: i32| at(name, y, Openness::Default, vec![]);
        let collection = vec![
            leaf("Tracks", 75),
            at("Playlists", 90, Openness::Open, vec![]),
            leaf("Albums", 480),
        ];
        let recommend = vec![leaf("Follow Recommend", 0)];
        let mut tidal = at(
            "Tidal",
            0,
            Openness::Other(577_074_545),
            vec![
                leaf("Search Tracks", 15),
                leaf("Genres", 30),
                at("My Collection", 45, Openness::Closed, collection),
                at("Recommend", 60, Openness::Default, recommend),
                leaf("Downloads", 75),
            ],
        );
        tidal.flags = 3;
        tidal
    }

    /// **An item memory holds no openness for shows its children when its
    /// height with them is more than its own row's**: TIDAL's, closed, is
    /// one row, the cursor on it, and forward opens it on the way to any of
    /// its items, whatever places they kept.
    #[test]
    fn an_item_of_no_openness_shows_its_children_by_its_height() {
        let t = tidal();
        let names: Vec<&str> = t.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["Tidal"]);
        assert_eq!(t.cursor(), Some(0));
        assert_eq!(route(&t, &["Downloads"]), Route::Open);
        assert_eq!(route(&t, &["playlists"]), Route::Open);
        // Opened, the cursor on Genres: My Collection's items still hidden.
        let mut open = tidal();
        (open.total, open.flags, open.children[1].flags) = (90, 2, 3);
        let names: Vec<&str> = open.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Tidal",
                "Search Tracks",
                "Genres",
                "My Collection",
                "Recommend",
                "Downloads"
            ]
        );
        assert_eq!(route(&open, &["Downloads"]), Route::Move(3));
        assert_eq!(route(&open, &["playlists"]), Route::Move(1));
        // A folder of no openness, by its height too.
        open.children[2].openness = Openness::Other(843_738_444);
        assert_eq!(open.rows().len(), 6);
        open.children[2].total = 60;
        let rows: Vec<&str> = open.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(rows[4..7], ["Tracks", "Playlists", "Albums"]);
        assert_eq!(route(&open, &["playlists"]), Route::Move(3));
    }

    /// **A path names an item where its name is used more than once**, and
    /// the folders on it whose items are not made yet are gone to and opened
    /// in turn: TIDAL's genres each hold an Albums, as My Collection does,
    /// and its Playlists makes the playlists in it as it opens.
    #[test]
    fn a_path_is_walked_through_folders_not_made_yet() {
        let mut t = tidal();
        (t.total, t.flags, t.children[1].flags) = (90, 2, 3);
        let albums = |y| Item {
            y,
            ..it("Albums", 2, Openness::Default, vec![])
        };
        t.children[1].children = vec![Item {
            y: 45,
            ..it("Blues", 2, Openness::Open, vec![albums(60)])
        }];
        t.children[1].openness = Openness::Open;
        let to = |t: &Item, path: &[&str]| route(t, path);
        assert_eq!(to(&t, &["Albums"]), Route::Move(2));
        assert_eq!(to(&t, &["My Collection", "Albums"]), Route::Move(3));
        let nye = ["My Collection", "Playlists", "NYE Next"];
        assert_eq!(to(&t, &nye), Route::Move(3));
        // On My Collection: opened. Open, on to Playlists: opened too.
        (t.children[1].flags, t.children[2].flags) = (2, 3);
        assert_eq!(to(&t, &nye), Route::Open);
        t.children[2].openness = Openness::Open;
        assert_eq!(to(&t, &nye), Route::Move(2));
        (t.children[2].flags, t.children[2].children[1].flags) = (2, 3);
        assert_eq!(to(&t, &nye), Route::Open);
        // Its playlists made: at last the one.
        let made = Item {
            y: 120,
            ..it("NYE Next", 2, Openness::Default, vec![])
        };
        t.children[2].children[1].children = vec![made];
        assert_eq!(to(&t, &nye), Route::Move(1));
        // Open, made, and not there: missing.
        assert_eq!(
            to(&t, &["My Collection", "Playlists", "Gone"]),
            Route::Missing
        );
    }

    /// **The roots are the items whose parent is none of them.**
    #[test]
    fn roots_are_the_items_without_a_parent_among_them() {
        let m = image();
        assert_eq!(roots(&m, &[NYE, SPOTIFY, MADE]), [SPOTIFY]);
        assert_eq!(roots(&m, &[NYE, MADE]), [NYE, MADE]);
    }
}
