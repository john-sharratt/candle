//! rekordbox's heap searched (`zenj offsets instances|text|refs`): the live
//! objects of a class, found by its vtable's address in their first word
//! (`rekordbox::binary::classes`); the places that hold a value — a pointer
//! to an object, who refers to it; and the places a text sits, UTF-8 or
//! UTF-16 as Windows code keeps it — a known title, to find the object
//! holding it. Each hit is said with the object it lies in, the nearest
//! object start before it that names a class, so a field is known by its
//! class and offset rather than by an address that changes every run.

use memchr::memmem::Finder;

use super::memory::Memory;
use super::rtti::class_of;

/// How much of a region is read at once.
const CHUNK: usize = 0x10_0000;
/// How far back from a hit an owning object's start is looked for.
pub const OWNER_SPAN: usize = 0x800;

/// Every `align`-aligned place in the heap where `needle` lies, at most
/// `limit` of them.
fn search(mem: &dyn Memory, needle: &[u8], align: usize, limit: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if limit == 0 {
        return out;
    }
    scan(mem, needle, needle.len(), |_, at| {
        if at % align == 0 {
            out.push(at);
        }
        out.len() < limit
    });
    out
}

/// Every place in the heap where the last bytes of a `len`-byte value are
/// `end`, said with the value's bytes and where it starts, until `hit`
/// answers no: the heap read once, front to back.
fn scan(mem: &dyn Memory, end: &[u8], len: usize, mut hit: impl FnMut(&[u8], usize) -> bool) {
    if end.is_empty() {
        return;
    }
    let before = len - end.len();
    let finder = Finder::new(end);
    let mut buf = vec![0u8; CHUNK + len];
    for (start, size) in mem.regions() {
        let stop = start + size;
        let mut at = start;
        while at < stop {
            // Each chunk overlaps the next by the value, so one across the
            // seam is still found; a region's tail reads short.
            let n = (CHUNK + len).min(stop - at);
            if n < len {
                break;
            }
            if mem.read_into(at, &mut buf[..n]).is_err() {
                at += CHUNK;
                continue;
            }
            let mut from = before;
            while let Some(i) = finder.find(&buf[from..n]) {
                let first = from + i - before;
                if first >= CHUNK {
                    break;
                }
                if !hit(&buf[first..first + len], at + first) {
                    return;
                }
                from += i + 1;
            }
            at += CHUNK;
        }
    }
}

/// The heap's 8-aligned words holding each of `values`, at most `limit` of
/// each, in the values' order: the objects of many classes found in one
/// reading of the heap. Vtables lie in one executable, so their addresses
/// end alike, and only the words that end so are compared.
pub fn of_classes(mem: &dyn Memory, values: &[u64], limit: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); values.len()];
    let Some(&first) = values.first() else {
        return out;
    };
    let alike = values
        .iter()
        .fold(0, |d, v| d | (v ^ first))
        .leading_zeros() as usize
        / 8;
    let bytes = first.to_le_bytes();
    // No byte alike: each is searched for by itself.
    if alike == 0 {
        return values.iter().map(|&v| words(mem, v, limit)).collect();
    }
    scan(mem, &bytes[8 - alike..], 8, |word, at| {
        if at % 8 == 0 {
            for (v, found) in values.iter().zip(&mut out) {
                if v.to_le_bytes() == *word && found.len() < limit {
                    found.push(at);
                }
            }
        }
        out.iter().any(|f| f.len() < limit)
    });
    out
}

/// The heap's 8-aligned words holding `value`: the objects of a class when
/// it is a vtable's address, the referrers of an object when it is one's.
pub fn words(mem: &dyn Memory, value: u64, limit: usize) -> Vec<usize> {
    search(mem, &value.to_le_bytes(), 8, limit)
}

/// The bytes of `values`, each a little-endian `i32`, one after another.
pub fn i32s(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The heap's 4-aligned places holding `needle`, at most `limit` of them:
/// the first look of a narrowing (`narrow`).
pub fn places(mem: &dyn Memory, needle: &[u8], limit: usize) -> Vec<usize> {
    search(mem, needle, 4, limit)
}

/// Of `places`, those that hold `needle` now: each look after a change
/// narrows the places to those that followed it, as a value that moves with
/// what is done on the screen is found.
pub fn narrow(mem: &dyn Memory, places: &[usize], needle: &[u8]) -> Vec<usize> {
    let mut b = vec![0u8; needle.len()];
    places
        .iter()
        .copied()
        .filter(|&at| mem.read_into(at, &mut b).is_ok() && b == needle)
        .collect()
}

/// How a text was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Encoding {
    Utf8,
    Utf16,
}

/// The heap's places holding `text`, UTF-8 or UTF-16 little-endian.
pub fn text(mem: &dyn Memory, text: &str, limit: usize) -> Vec<(usize, Encoding)> {
    let mut out: Vec<(usize, Encoding)> = search(mem, text.as_bytes(), 1, limit)
        .into_iter()
        .map(|a| (a, Encoding::Utf8))
        .collect();
    let wide: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
    out.extend(
        search(mem, &wide, 2, limit)
            .into_iter()
            .map(|a| (a, Encoding::Utf16)),
    );
    out.sort();
    out.truncate(limit);
    out
}

/// The object `at` lies in: the nearest 8-aligned start at or before it,
/// within [`OWNER_SPAN`], whose first word is a vtable naming a class; that
/// start, its class, and `at`'s offset into it.
pub fn owner(mem: &dyn Memory, at: usize) -> Option<(usize, String, usize)> {
    let top = at - at % 8;
    (0..=OWNER_SPAN / 8).find_map(|i| {
        let start = top.checked_sub(i * 8)?;
        class_of(mem, start).map(|c| (start, c, at - start))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::object;

    const BASE: usize = 0x1_4000_0000;
    const VT: usize = 0x1_4500_0010;

    /// Two `db::RowDataTrack` objects on the heap, the second holding the
    /// title "The Pact" in UTF-16 at +0x40, and a third word elsewhere
    /// pointing at the first.
    fn heap() -> Image {
        let mut m = Image::at(BASE);
        object(
            &mut m,
            ".?AVRowDataTrack@db@@",
            0x700_0000,
            0x1_4600_0000,
            VT,
            0x2000_0000,
        );
        let mut second = vec![0u8; 0x80];
        second[..8].copy_from_slice(&(VT as u64).to_le_bytes());
        let title: Vec<u8> = "The Pact"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        second[0x40..0x40 + title.len()].copy_from_slice(&title);
        m.write(0x2000_1000, &second);
        m.pointer(0x2000_2000, 0x2000_0000);
        m
    }

    /// **A class's objects are the words holding its vtable**; an object's
    /// referrers are the words holding its address; a limit stops the walk.
    #[test]
    fn objects_and_referrers_are_words() {
        let m = heap();
        assert_eq!(words(&m, VT as u64, 10), vec![0x2000_0000, 0x2000_1000]);
        assert_eq!(words(&m, VT as u64, 1), vec![0x2000_0000]);
        assert_eq!(words(&m, 0x2000_0000, 10), vec![0x2000_2000]);
    }

    /// **Many classes' objects are found in one reading**: each value's own
    /// words in the values' order, a word across a chunk's seam with them,
    /// one not 8-aligned not, and each held to the limit.
    #[test]
    fn many_classes_are_found_at_once() {
        let (a, b, c) = (0x7ff7_5256_8d38u64, 0x7ff7_5311_0010, 0x7ff7_5000_0000);
        let mut m = Image::at(BASE);
        let mut heap = vec![0u8; CHUNK + 64];
        for (at, v) in [(8, b), (32, a), (52, a), (CHUNK - 8, a), (CHUNK, b)] {
            heap[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        m.write(0x2000_0000, &heap);
        let seam = 0x2000_0000 + CHUNK;
        assert_eq!(
            of_classes(&m, &[a, b, c], 10),
            vec![vec![0x2000_0020, seam - 8], vec![0x2000_0008, seam], vec![]]
        );
        assert_eq!(
            of_classes(&m, &[a, b], 1),
            vec![vec![0x2000_0020], vec![0x2000_0008]]
        );
        assert_eq!(of_classes(&m, &[], 10), Vec::<Vec<usize>>::new());
        assert_eq!(
            of_classes(&m, &[a, u64::MAX], 10),
            vec![vec![0x2000_0020, seam - 8], vec![]]
        );
    }

    /// **Places are narrowed to those that follow a change**: of the two
    /// places holding the range 29..30, only the one that now holds 20..21
    /// is kept.
    #[test]
    fn places_are_narrowed_to_those_that_follow() {
        let mut m = Image::at(BASE);
        m.write(0x3000_0000, &i32s(&[7, 29, 30, 7]));
        m.write(0x3100_0000, &i32s(&[29, 30]));
        let first = places(&m, &i32s(&[29, 30]), 100);
        assert_eq!(first, vec![0x3000_0004, 0x3100_0000]);
        m.write(0x3100_0000, &i32s(&[20, 21]));
        assert_eq!(narrow(&m, &first, &i32s(&[20, 21])), vec![0x3100_0000]);
    }

    /// **A text is found as Windows keeps it, and said with the object it
    /// lies in and where**: "The Pact" in UTF-16 at +0x40 of the second row.
    #[test]
    fn a_text_is_found_in_its_object() {
        let m = heap();
        let hits = text(&m, "The Pact", 10);
        assert_eq!(hits, vec![(0x2000_1040, Encoding::Utf16)]);
        assert_eq!(
            owner(&m, hits[0].0),
            Some((0x2000_1000, "db::RowDataTrack".into(), 0x40))
        );
        assert!(text(&m, "Absent", 10).is_empty());
        assert_eq!(owner(&m, 0x2000_2000), None, "no object before it");
    }
}
