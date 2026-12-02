//! rekordbox's objects found by their class (`zenj offsets find`): every
//! global of the module that points at a live object whose class's name holds
//! a pattern — `BrowseListManager`, `BrowseTreeManager` — the way a reader's
//! chain is started for state no chain reaches yet. Each found is said with
//! its global's offset into the module, so it becomes a chain's first hop.

use std::collections::BTreeSet;

use super::memory::Memory;
use super::rtti::class_of;

/// How much of an area is read at once.
const CHUNK: usize = 0x1_0000;

/// A global pointing at an object of a class looked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// The global's offset into the module.
    pub global: usize,
    pub object: usize,
    pub class: String,
}

/// Every global in `areas` — module offsets, start and end — holding a
/// pointer to an object whose class's name holds `pattern`, each object once,
/// in the order the globals lie.
pub fn find(mem: &dyn Memory, areas: &[(usize, usize)], pattern: &str) -> Vec<Found> {
    let base = mem.base();
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut tried = BTreeSet::new();
    let mut buf = vec![0u8; CHUNK];
    for &(start, end) in areas {
        let mut at = start;
        while at < end {
            // A read across an unmapped page fails whole: halved until it
            // reads, down to a word skipped.
            let mut n = CHUNK.min(end - at);
            while n > 8 && mem.read_into(base + at, &mut buf[..n]).is_err() {
                n /= 2;
            }
            if n <= 8 && mem.read_into(base + at, &mut buf[..8]).is_err() {
                at += 8;
                continue;
            }
            let n = n.max(8);
            for (i, w) in buf[..n].as_chunks::<8>().0.iter().enumerate() {
                let v = u64::from_le_bytes(*w) as usize;
                if v < 0x10000 || !v.is_multiple_of(8) || !tried.insert(v) {
                    continue;
                }
                let Some(class) = class_of(mem, v) else {
                    continue;
                };
                if class.contains(pattern) && seen.insert(v) {
                    out.push(Found {
                        global: at + i * 8,
                        object: v,
                        class,
                    });
                }
            }
            at += n;
        }
    }
    out
}

/// The areas of a module whose sections are `(rva, size, executable)` that
/// hold globals: each section not of code, to the next one's start (its
/// zero-filled tail, where a singleton's pointer often lies, beyond its file
/// bytes).
pub fn data_areas(sections: &[(u32, usize, bool)]) -> Vec<(usize, usize)> {
    let mut s: Vec<&(u32, usize, bool)> = sections.iter().collect();
    s.sort_by_key(|x| x.0);
    s.iter()
        .enumerate()
        .filter(|(_, x)| !x.2)
        .map(|(i, x)| {
            let start = x.0 as usize;
            let end = s
                .get(i + 1)
                .map_or(start + x.1, |n| n.0 as usize)
                .max(start + x.1);
            (start, end)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::object;

    const BASE: usize = 0x1_4000_0000;

    /// **A global pointing at an object of the class is found, once**: the
    /// browser's list manager at global +0x5008, pointed at twice; a deck
    /// beside it is not what was asked for.
    #[test]
    fn a_global_holding_the_class_is_found() {
        let mut m = Image::at(BASE);
        object(
            &mut m,
            ".?AVBrowseListManager@browse@@",
            0x700_0000,
            0x1_4600_0000,
            0x1_4500_0010,
            0x2000_0000,
        );
        object(
            &mut m,
            ".?AVDeck@djplay@@",
            0x700_1000,
            0x1_4600_1000,
            0x1_4500_1010,
            0x2100_0000,
        );
        // The globals: the list manager at +8 and +0x20, a deck at +0x10.
        let mut globals = [0u8; 0x40];
        for (off, to) in [
            (8, 0x2000_0000u64),
            (0x10, 0x2100_0000),
            (0x20, 0x2000_0000),
        ] {
            globals[off..off + 8].copy_from_slice(&to.to_le_bytes());
        }
        m.write(BASE + 0x5000, &globals);
        let found = find(&m, &[(0x5000, 0x5040)], "BrowseList");
        assert_eq!(
            found,
            vec![Found {
                global: 0x5008,
                object: 0x2000_0000,
                class: "browse::BrowseListManager".into()
            }]
        );
        assert!(find(&m, &[(0x5000, 0x5040)], "Tree").is_empty());
    }

    /// **The areas are the data sections, each to the next's start**: code
    /// left out, a zero-filled tail kept.
    #[test]
    fn the_areas_are_the_data_sections_to_the_next() {
        let sections = [
            (0x1000, 0x4000, true),
            (0x5000, 0x2000, false),
            (0x9000, 0x800, false),
        ];
        assert_eq!(
            data_areas(&sections),
            vec![(0x5000, 0x9000), (0x9000, 0x9800)]
        );
    }
}
