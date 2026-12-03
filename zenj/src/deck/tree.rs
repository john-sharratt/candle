//! rekordbox's browse tree as its memory holds it: each source, folder and
//! playlist a JUCE `TreeViewItem` (`browse::CategoryTreeViewItem`,
//! `browse::FolderListTreeViewItem`, and the sources' own classes), found by
//! its class's vtable (BlackWorld, 7.2.19, 2026-12-03):
//!
//! ```text
//! +20 the tree view it is in        +28 its parent item (null at a root)
//! +30 its children: a pointer to their item pointers, +3C how many
//! +40 its top, in pixels below its parent's      +44 its own row's height
//! +48 its height with its open children (0 while a parent is closed)
//! +54 its id, counted up as items are made
//! +58 its flags, one bit each               +5C open: 0 as made, 1 closed, 2 open
//! +E0 its name
//! ```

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
    /// Its top, in pixels below its parent's.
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

    /// **The roots are the items whose parent is none of them.**
    #[test]
    fn roots_are_the_items_without_a_parent_among_them() {
        let m = image();
        assert_eq!(roots(&m, &[NYE, SPOTIFY, MADE]), [SPOTIFY]);
        assert_eq!(roots(&m, &[NYE, MADE]), [NYE, MADE]);
    }
}
