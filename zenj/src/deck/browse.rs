//! rekordbox's browser as its memory holds it (§6.2): which of its panes the
//! browse encoder moves — the source strip, the tree of playlists, the list
//! of tracks. What the loader steers by over MIDI, with no picture of the
//! screen: it reads the same while the Windows session is disconnected or
//! locked.
//!
//! Every pane is an object one hop below `browse::BrowseBasicView`, whose
//! global the offsets file names on a block's `#browse` line:
//!
//! ```text
//! #browse 05F38738 238 240 5F8 E8
//!         view     list tree source focus
//! ```
//!
//! A pane's word at `focus` carries [`FOCUS`] while it holds the encoder
//! (BlackWorld, 7.2.19, 2026-12-03: forward on a playlist in the tree moved
//! the bit from the tree's word, 0x102, to the list's, 0x2; back moved it
//! again; the strip's word read 0x122 focused and 0x22 not).

use std::fmt;

use serde::Serialize;

use super::memory::{MemError, Memory};

/// The bit of a pane's focus word set while it holds the encoder.
pub const FOCUS: u32 = 0x100;

/// A browser pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Pane {
    /// The strip of sources: the collection, the streaming services.
    Source,
    /// The tree of folders and playlists.
    Tree,
    /// The list of tracks of the playlist selected in the tree.
    List,
}

impl fmt::Display for Pane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Pane::Source => "the source strip",
            Pane::Tree => "the tree",
            Pane::List => "the track list",
        })
    }
}

/// The browser at one instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Browse {
    /// The pane the encoder moves; none when no pane says it holds it.
    pub pane: Option<Pane>,
}

/// Where a release keeps its browser, from the module's base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrowseChains {
    /// The global holding the `BrowseBasicView`, an RVA.
    pub view: usize,
    pub list: usize,
    pub tree: usize,
    pub source: usize,
    /// A pane's focus word.
    pub focus: usize,
}

impl BrowseChains {
    /// The `#browse` line's values, hex.
    pub fn parse(line: &str) -> Result<BrowseChains, String> {
        let v = line
            .split_whitespace()
            .map(|v| {
                usize::from_str_radix(v, 16)
                    .map_err(|_| format!("`{v}` is not hex in `#browse {line}`"))
            })
            .collect::<Result<Vec<usize>, String>>()?;
        let [view, list, tree, source, focus] = v[..] else {
            return Err(format!("`#browse {line}` is not five offsets"));
        };
        Ok(BrowseChains {
            view,
            list,
            tree,
            source,
            focus,
        })
    }

    /// The same chains with the view's global at `to`.
    pub fn moved(&self, to: usize) -> BrowseChains {
        BrowseChains { view: to, ..*self }
    }
}

impl fmt::Display for BrowseChains {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:08X} {:X} {:X} {:X} {:X}",
            self.view, self.list, self.tree, self.source, self.focus
        )
    }
}

fn u32_at(mem: &dyn Memory, at: usize) -> Result<u32, MemError> {
    let mut b = [0u8; 4];
    mem.read_into(at, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// The focus word of the pane whose object `view` holds at `field`.
fn focus_of(
    mem: &dyn Memory,
    view: usize,
    field: usize,
    chains: &BrowseChains,
) -> Result<u32, MemError> {
    let pane = mem.read_u64(view.wrapping_add(field))? as usize;
    u32_at(mem, pane.wrapping_add(chains.focus))
}

/// The pane holding the encoder, from each pane's focus word. The strip is
/// read first: a back that reached it left the tree's bit set.
pub fn pane(source: u32, tree: u32, list: u32) -> Option<Pane> {
    if source & FOCUS != 0 {
        Some(Pane::Source)
    } else if list & FOCUS != 0 {
        Some(Pane::List)
    } else if tree & FOCUS != 0 {
        Some(Pane::Tree)
    } else {
        None
    }
}

/// The browser as `chains` find it in `mem`.
pub fn read(mem: &dyn Memory, chains: &BrowseChains) -> Result<Browse, MemError> {
    let view = mem.read_u64(mem.base().wrapping_add(chains.view))? as usize;
    Ok(Browse {
        pane: pane(
            focus_of(mem, view, chains.source, chains)?,
            focus_of(mem, view, chains.tree, chains)?,
            focus_of(mem, view, chains.list, chains)?,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;

    const LINE: &str = "05F38738 238 240 5F8 E8";

    fn chains() -> BrowseChains {
        BrowseChains::parse(LINE).unwrap()
    }

    /// **The `#browse` line reads, and writes back as it was read**; a
    /// short or unhexed one is refused.
    #[test]
    fn the_browse_line_reads_and_writes_back() {
        assert_eq!(
            chains(),
            BrowseChains {
                view: 0x05F38738,
                list: 0x238,
                tree: 0x240,
                source: 0x5F8,
                focus: 0xE8,
            }
        );
        assert_eq!(chains().to_string(), LINE);
        assert_eq!(chains().moved(0x06000000).view, 0x06000000);
        assert_eq!(
            BrowseChains::parse("1 2 3").unwrap_err(),
            "`#browse 1 2 3` is not five offsets"
        );
        assert_eq!(
            BrowseChains::parse("1 2 3 4 QQ").unwrap_err(),
            "`QQ` is not hex in `#browse 1 2 3 4 QQ`"
        );
    }

    /// **The pane is the one whose focus word carries the bit**, the words
    /// as BlackWorld's panes read them: the list's 0x102 over the tree's 0x2,
    /// the tree's 0x102 over the list's, the strip's 0x122 over the tree's
    /// 0x102 it was reached from; none when no pane says so.
    #[test]
    fn the_pane_is_the_one_holding_the_bit() {
        assert_eq!(pane(0x22, 0x2, 0x102), Some(Pane::List));
        assert_eq!(pane(0x22, 0x102, 0x2), Some(Pane::Tree));
        assert_eq!(pane(0x122, 0x102, 0x2), Some(Pane::Source));
        assert_eq!(pane(0x22, 0x2, 0x2), None);
    }

    /// **A reading follows the view to each pane's focus word**, through
    /// the same image a running rekordbox presents; a pane that cannot be
    /// reached is the reading's error.
    #[test]
    fn a_reading_follows_the_view_to_each_pane() {
        let base = 0x1000_0000;
        let (view, list, tree, source) = (0x9000, 0xA000, 0xB000, 0xC000);
        let mut m = Image::at(base);
        m.pointer(base + 0x05F38738, view);
        m.pointer(view + 0x238, list);
        m.pointer(view + 0x240, tree);
        m.pointer(view + 0x5F8, source);
        m.write(list + 0xE8, &0x2u32.to_le_bytes());
        m.write(tree + 0xE8, &0x102u32.to_le_bytes());
        m.write(source + 0xE8, &0x22u32.to_le_bytes());
        assert_eq!(
            read(&m, &chains()),
            Ok(Browse {
                pane: Some(Pane::Tree)
            })
        );
        let mut broken = Image::at(base);
        broken.pointer(base + 0x05F38738, view);
        assert_eq!(
            read(&broken, &chains()),
            Err(MemError::Read { at: view + 0x5F8 })
        );
    }
}
