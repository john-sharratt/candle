//! A map of rekordbox's live objects (`zenj offsets map`): each chain of the
//! release's block walked hop by hop with the class of every object it
//! passes through, and the objects of the first deck laid out field by
//! field — a pointer to another object named by its class, a string shown,
//! a value that reads as a tempo marked — so what the reader reads, and
//! what sits beside it, is known rather than guessed.

use std::collections::BTreeSet;

use super::memory::Memory;
use super::offsets::{Chain, Offsets};
use super::rtti::class_of;

/// How far into an object its fields are read.
pub const SPAN: usize = 0x600;
/// How many objects deep the field map goes from a chain's objects.
pub const DEPTH: usize = 1;
/// MSVC's `std::string` keeps up to 15 bytes in place.
const IN_PLACE: u64 = 16;
const TEXT_MAX: u64 = 512;

/// A printable string, if `b` is one of at least four characters.
fn printable(b: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(b).ok()?;
    (s.chars().count() >= 4 && s.chars().all(|c| !c.is_control())).then(|| s.to_string())
}

/// A NUL-terminated string at `at`, if one is there.
fn c_string(mem: &dyn Memory, at: usize) -> Option<String> {
    let mut b = [0u8; 96];
    mem.read_into(at, &mut b).ok()?;
    let end = b.iter().position(|&c| c == 0)?;
    printable(&b[..end])
}

/// The MSVC `std::string` (or `std::wstring`) at `at`, if one is there:
/// sixteen bytes in place or a pointer, its length, its capacity.
pub fn std_string(mem: &dyn Memory, at: usize) -> Option<String> {
    let len = mem.read_u64(at + 16).ok()?;
    let cap = mem.read_u64(at + 24).ok()?;
    if len == 0 || len > cap || !(IN_PLACE - 1..=TEXT_MAX * 2).contains(&cap) {
        return None;
    }
    // A wide string counts characters of two bytes, and keeps 7 in place.
    let narrow = || -> Option<String> {
        let from = if cap >= IN_PLACE {
            mem.read_u64(at).ok()? as usize
        } else {
            at
        };
        let mut b = vec![0u8; len as usize];
        mem.read_into(from, &mut b).ok()?;
        printable(&b)
    };
    let wide = || -> Option<String> {
        let from = if cap >= IN_PLACE / 2 {
            mem.read_u64(at).ok()? as usize
        } else {
            at
        };
        let mut b = vec![0u8; len as usize * 2];
        mem.read_into(from, &mut b).ok()?;
        let units: Vec<u16> = b
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let s = String::from_utf16(&units).ok()?;
        (s.chars().count() >= 4 && s.chars().all(|c| !c.is_control())).then_some(s)
    };
    narrow().or_else(wide)
}

/// The fields of the object at `obj` worth naming, one line each, indented
/// by `indent`; objects it points to are mapped `depth` deeper, once each.
pub fn fields(
    mem: &dyn Memory,
    obj: usize,
    depth: usize,
    indent: usize,
    seen: &mut BTreeSet<usize>,
    out: &mut Vec<String>,
) {
    let pad = "  ".repeat(indent);
    for off in (0..SPAN).step_by(8) {
        let at = obj + off;
        let Ok(v) = mem.read_u64(at) else { break };
        let v = v as usize;
        if off > 0 {
            if let Some(c) = class_of(mem, v) {
                out.push(format!("{pad}+{off:X} → {v:#x} {c}"));
                if depth > 0 && seen.insert(v) {
                    fields(mem, v, depth - 1, indent + 1, seen, out);
                }
                continue;
            }
        }
        if let Some(s) = std_string(mem, at) {
            out.push(format!("{pad}+{off:X} string {s:?}"));
            continue;
        }
        if let Some(s) = c_string(mem, v) {
            out.push(format!("{pad}+{off:X} → {v:#x} {s:?}"));
            continue;
        }
        for half in [0usize, 4] {
            let x = f32::from_bits((v as u64 >> (half * 8)) as u32);
            if (50.0..=220.0).contains(&x) && (x * 100.0).fract() == 0.0 {
                out.push(format!("{pad}+{:X} f32 {x} (a tempo?)", off + half));
            }
        }
        let d = f64::from_bits(v as u64);
        if (50.0..=220.0).contains(&d) && (d * 100.0).fract() == 0.0 {
            out.push(format!("{pad}+{off:X} f64 {d} (a tempo?)"));
        }
    }
}

/// `chain` walked from the module's base: each hop's address and the class
/// of what it holds. The objects it passes through, last first.
fn walk(mem: &dyn Memory, name: &str, chain: &Chain, out: &mut Vec<String>) -> Vec<usize> {
    out.push(format!("{name}: {chain}"));
    let mut objects = Vec::new();
    let mut at = mem.base();
    for hop in &chain.hops {
        let slot = at.wrapping_add(*hop);
        match mem.read_u64(slot) {
            Ok(v) => {
                let v = v as usize;
                let class = class_of(mem, v).unwrap_or_else(|| "-".into());
                out.push(format!("  [{slot:#x}] +{hop:X} → {v:#x} {class}"));
                objects.push(v);
                at = v;
            }
            Err(e) => {
                out.push(format!("  [{slot:#x}] +{hop:X}: {e}"));
                return objects;
            }
        }
    }
    out.push(format!("  value at {:#x}", at.wrapping_add(chain.last)));
    objects.reverse();
    objects
}

/// The map of `offsets` in `mem`: every chain of the master and the first
/// deck walked, then each object they pass through laid out.
pub fn map(mem: &dyn Memory, offsets: &Offsets) -> Vec<String> {
    let mut out = vec![format!(
        "rekordbox {} at {:#x}",
        offsets.version,
        mem.base()
    )];
    let mut objects = walk(mem, "master", &offsets.master, &mut out);
    if let Some(d) = offsets.decks.first() {
        for (name, c) in [
            ("deck 1 bpm", &d.bpm),
            ("deck 1 position", &d.samples),
            ("deck 1 track", &d.info),
            ("deck 1 analysis", &d.anlz),
        ]
        .into_iter()
        .chain(d.uuid.as_ref().map(|u| ("deck 1 uuid", u)))
        {
            objects.extend(walk(mem, name, c, &mut out));
        }
    }
    let mut seen = BTreeSet::new();
    for o in objects {
        if !seen.insert(o) {
            continue;
        }
        let class = class_of(mem, o).unwrap_or_else(|| "-".into());
        out.push(format!("object {o:#x} {class}"));
        fields(mem, o, DEPTH, 1, &mut seen, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::object;

    const BASE: usize = 0x1_4000_0000;

    /// A deck object at 0x2000_0000 of class `djplay::Deck`, holding a
    /// `djplay::Track` at +0x10, a 125.5 BPM at +0x1A0 and a title string at
    /// +0x200; the global at base + 0x40 points at it.
    fn image() -> Image {
        let mut m = Image::at(BASE);
        let deck = 0x2000_0000;
        object(
            &mut m,
            ".?AVDeck@djplay@@",
            0x700_0000,
            0x1_4600_0000,
            0x1_4500_0010,
            deck,
        );
        object(
            &mut m,
            ".?AVTrack@djplay@@",
            0x700_1000,
            0x1_4600_1000,
            0x1_4500_1010,
            0x2100_0000,
        );
        // The deck's whole body, its vtable first, in place of the pointer
        // `object` wrote.
        let mut body = vec![0u8; SPAN];
        body[..8].copy_from_slice(&0x1_4500_0010u64.to_le_bytes());
        body[0x10..0x18].copy_from_slice(&0x2100_0000u64.to_le_bytes());
        body[0x1A0..0x1A4].copy_from_slice(&125.5f32.to_le_bytes());
        body[0x200..0x20A].copy_from_slice(b"Kick Drum\0");
        body[0x210..0x218].copy_from_slice(&9u64.to_le_bytes());
        body[0x218..0x220].copy_from_slice(&15u64.to_le_bytes());
        m.write(deck, &body);
        m.pointer(BASE + 0x40, deck);
        m
    }

    /// **A chain is walked with its classes, and the deck laid out**: the
    /// track it points to by class, the tempo and the title in place.
    #[test]
    fn the_decks_objects_are_mapped() {
        let m = image();
        let deck = Chain {
            hops: vec![0x40],
            last: 0x1A0,
        };
        let mut out = Vec::new();
        let objects = walk(&m, "deck 1 bpm", &deck, &mut out);
        assert_eq!(objects, vec![0x2000_0000]);
        assert_eq!(
            out,
            [
                "deck 1 bpm: 00000040 1A0",
                "  [0x140000040] +40 → 0x20000000 djplay::Deck",
                "  value at 0x200001a0",
            ]
        );
        let mut lines = Vec::new();
        fields(&m, 0x2000_0000, 0, 0, &mut BTreeSet::new(), &mut lines);
        assert_eq!(
            lines,
            [
                "+10 → 0x21000000 djplay::Track",
                "+1A0 f32 125.5 (a tempo?)",
                "+200 string \"Kick Drum\"",
            ]
        );
    }
}
