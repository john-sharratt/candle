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

use std::ptr;

use super::memory::Memory;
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

    /// Whether its children show, `next` the row that follows them, if it
    /// has one: as memory says, open or closed — closed as made — and where
    /// memory holds no openness an item was seen to hold (TIDAL's own item,
    /// BlackWorld, 2026-12-03), as its rows lie: its first child right below
    /// it, and `next` not there instead. Children left of a folder closed
    /// keep the places they had.
    fn shows_children(&self, next: Option<&Item>) -> bool {
        match self.openness {
            Openness::Open => true,
            Openness::Closed | Openness::Default => false,
            Openness::Other(_) => {
                let below = self.y + self.height;
                self.children.first().is_some_and(|c| c.y == below)
                    && !next.is_some_and(|n| n.y == below)
            }
        }
    }

    /// The rows it shows, itself first, each open item's children under it.
    pub fn rows(&self) -> Vec<&Item> {
        let mut out = Vec::new();
        self.rows_into(None, &mut out);
        out
    }

    /// Which of its rows the cursor is on; none when none below its own is
    /// flagged. Its own row is never the cursor's: TIDAL's item holds the
    /// cursor's bit as the cursor moves below it (BlackWorld, 2026-12-03).
    pub fn cursor(&self) -> Option<usize> {
        self.rows()
            .iter()
            .skip(1)
            .position(|r| r.selected())
            .map(|p| p + 1)
    }

    /// Its rows onto `out`, `next` the item after it: its next sibling, or
    /// its parent's.
    fn rows_into<'a>(&'a self, next: Option<&'a Item>, out: &mut Vec<&'a Item>) {
        out.push(self);
        if self.shows_children(next) {
            for (i, c) in self.children.iter().enumerate() {
                c.rows_into(self.children.get(i + 1).or(next), out);
            }
        }
    }

    /// The first item below it named `name`, in the tree's order, with the
    /// items between: from its child down to the item itself.
    pub fn path(&self, name: &str) -> Option<Vec<&Item>> {
        for c in &self.children {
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
    /// or not: its playlists, and the folders whose items are not made yet —
    /// a folder's are made as it is first opened, and its class and openness
    /// are a playlist's (BlackWorld, 2026-12-03), so forward tells them
    /// apart. A tab not showing, its row of no height, is none.
    pub fn leaves(&self) -> Vec<&Item> {
        self.children
            .iter()
            .flat_map(|c| match c.children.is_empty() {
                true if c.height > 0 => vec![c],
                true => vec![],
                false => c.leaves(),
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

/// The way from the tree's cursor to the item named `name` below `root`:
/// to it, or first to the closed folder it is in. With no row selected the
/// cursor is taken for the first.
pub fn route(root: &Item, name: &str) -> Route {
    let Some(path) = root.path(name) else {
        return Route::Missing;
    };
    let rows = root.rows();
    let row = |it: &Item| rows.iter().position(|r| ptr::eq(*r, it));
    let at = root.cursor().unwrap_or(0) as i64;
    let last = path.len() - 1;
    for (i, it) in path.iter().enumerate() {
        let Some(r) = row(it) else {
            return Route::Missing;
        };
        let r = r as i64;
        // A folder on the way whose next item on it is not shown is closed.
        let folder = i < last && row(path[i + 1]).is_none();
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

/// The item at `at`, with its children; none when it cannot be read.
pub fn item(mem: &dyn Memory, at: usize) -> Option<Item> {
    read(mem, at, 0)
}

fn read(mem: &dyn Memory, at: usize, depth: usize) -> Option<Item> {
    let vtable = mem.read_u64(at).ok()?;
    let mut b = [0u8; FIELDS_LEN];
    mem.read_into(at + FIELDS, &mut b).ok()?;
    let list = u64::from_le_bytes(b[..8].try_into().ok()?) as usize;
    let count = usize::try_from(i32_at(&b, 0xC)).ok()?;
    if count > CHILDREN_MAX {
        return None;
    }
    let children = match depth < DEPTH && list != 0 {
        true => (0..count)
            .filter_map(|i| mem.read_u64(list + 8 * i).ok())
            .filter(|&c| c != 0)
            .filter_map(|c| read(mem, c as usize, depth + 1))
            .collect(),
        false => Vec::new(),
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
        let names: Vec<&str> = s.leaves().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Liked Songs",
                "NYE 2027 ",
                "NYE Next",
                "Hip Hop",
                "R&B",
                "Unopened"
            ]
        );
    }

    /// **The way to a playlist is counted in rows from the cursor**, by its
    /// name as shown; a closed folder it is in is reached and opened first.
    #[test]
    fn the_way_is_counted_from_the_cursor() {
        assert_eq!(route(&spotify("NYE Next"), "nye 2027"), Route::Move(-1));
        assert_eq!(route(&spotify("Liked Songs"), "NYE Next"), Route::Move(2));
        assert_eq!(route(&spotify("NYE Next"), "NYE Next"), Route::At);
        assert_eq!(route(&spotify("Liked Songs"), "R&B"), Route::Move(3));
        assert_eq!(route(&spotify("Made to DJ"), "R&B"), Route::Open);
        assert_eq!(route(&spotify("NYE Next"), "Nowhere"), Route::Missing);
        assert_eq!(route(&spotify("none"), "NYE Next"), Route::Move(4));
        let s = spotify("NYE Next");
        assert_eq!(s.find("your library").map(|i| i.children.len()), Some(3));
    }

    /// TIDAL's tree as BlackWorld's memory held it (2026-12-03): its own
    /// item's openness a value no item holds, My Collection closed with the
    /// places its items had while open, Recommend closed as made.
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

    /// **An item memory holds no openness for shows its children as its
    /// rows lie**: TIDAL's do, below it; a closed folder's do not, though
    /// they keep the places they had.
    #[test]
    fn an_item_of_no_openness_shows_its_rows_as_they_lie() {
        let t = tidal();
        let names: Vec<&str> = t.rows().iter().map(|r| r.name.as_str()).collect();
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
        assert_eq!(route(&t, "Downloads"), Route::Move(5));
        assert_eq!(route(&t, "playlists"), Route::Move(3));
        // The cursor below it, its own bit as it was.
        let mut on = tidal();
        on.children[1].flags = 3;
        assert_eq!(on.cursor(), Some(2));
        assert_eq!(route(&on, "Downloads"), Route::Move(3));
        // Its items' places taken by the item after it: closed.
        let mut shut = tidal();
        shut.children[2].openness = Openness::Other(843_738_444);
        shut.children[2].children[0].y = 60;
        assert_eq!(shut.rows().len(), 6);
        // Opened: its items below it, the rest after them.
        let mut open = tidal();
        open.children[2].openness = Openness::Other(843_738_444);
        open.children[2].children[0].y = 60;
        open.children[3].y = 105;
        let rows: Vec<&str> = open.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(rows[4..7], ["Tracks", "Playlists", "Albums"]);
    }

    /// **The roots are the items whose parent is none of them.**
    #[test]
    fn roots_are_the_items_without_a_parent_among_them() {
        let m = image();
        assert_eq!(roots(&m, &[NYE, SPOTIFY, MADE]), [SPOTIFY]);
        assert_eq!(roots(&m, &[NYE, MADE]), [NYE, MADE]);
    }
}
