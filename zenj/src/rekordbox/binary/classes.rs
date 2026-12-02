//! rekordbox's C++ classes as its executable describes them, by name: MSVC's
//! run-time type information names every class with virtual functions, and
//! links each name to the vtables of its objects. A class's vtable is how
//! its live objects are found in memory (`deck::heap`), so what zenj reads is
//! found by the class's name in any release — names survive an update where
//! addresses do not.
//!
//! ```text
//! type descriptor  { vftable, spare, ".?AVRowDataTrack@db@@" }      at td
//! locator          { 1, offset, cd, td, hierarchy, self }           at loc
//! vtable           [ loc ] [ fn0 ] [ fn1 ] …                         at vt - 8
//! ```
//!
//! A locator is told from other data by its signature, 1, and its last
//! field, its own RVA; a vtable by the slot before it holding a locator's
//! address. A class with several bases has a vtable per base, each with the
//! base's `offset` into the object; the object starts with the one whose
//! offset is 0.

use std::collections::HashMap;

use super::pe::Pe;
use crate::deck::rtti::undecorate;

const TYPE_NAME_AT: usize = 0x10;
const LOCATOR: usize = 24;

/// One vtable of a class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Class {
    /// Its name, undecorated: `db::RowDataTrack`.
    pub name: String,
    /// The vtable's RVA.
    pub vtable: u32,
    /// Where in an object this vtable sits: 0 for the object's start.
    pub offset: u32,
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Every type descriptor's RVA and decorated name.
fn type_names(pe: &Pe) -> HashMap<u32, String> {
    let mut out = HashMap::new();
    for s in pe.sections.iter().filter(|s| !s.executable) {
        let b = &s.bytes;
        let mut at = 0;
        while let Some(i) = b[at..]
            .windows(4)
            .position(|w| w == b".?AV" || w == b".?AU")
        {
            let start = at + i;
            at = start + 4;
            let Some(len) = b[start..].iter().take(512).position(|&c| c == 0) else {
                continue;
            };
            let Ok(name) = std::str::from_utf8(&b[start..start + len]) else {
                continue;
            };
            if start >= TYPE_NAME_AT {
                out.insert(s.rva + (start - TYPE_NAME_AT) as u32, name.to_string());
            }
        }
    }
    out
}

/// Every class's vtables, sorted by name; `pattern` keeps those whose
/// undecorated name holds it (all, when empty).
pub fn classes(pe: &Pe, pattern: &str) -> Vec<Class> {
    let names = type_names(pe);
    // Each locator's RVA, with its type's name and its vtable's offset.
    let mut locators: HashMap<u32, (String, u32)> = HashMap::new();
    for s in pe.sections.iter().filter(|s| !s.executable) {
        let b = &s.bytes;
        let mut at = 0;
        while at + LOCATOR <= b.len() {
            let rva = s.rva + at as u32;
            if u32_at(b, at) == Some(1) && u32_at(b, at + 20) == Some(rva) {
                if let Some(name) = u32_at(b, at + 12).and_then(|t| names.get(&t)) {
                    let offset = u32_at(b, at + 4).unwrap_or(0);
                    locators.insert(rva, (undecorate(name), offset));
                }
            }
            at += 4;
        }
    }
    let mut out = Vec::new();
    for s in pe.sections.iter().filter(|s| !s.executable) {
        let b = &s.bytes;
        let mut at = 0;
        while at + 8 <= b.len() {
            if let Some(v) = u64_at(b, at) {
                let loc = v.wrapping_sub(pe.image_base);
                if let Some((name, offset)) = u32::try_from(loc).ok().and_then(|l| locators.get(&l))
                {
                    if name.contains(pattern) {
                        out.push(Class {
                            name: name.clone(),
                            vtable: s.rva + at as u32 + 8,
                            offset: *offset,
                        });
                    }
                }
            }
            at += 8;
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then(a.vtable.cmp(&b.vtable)));
    out
}

#[cfg(test)]
pub mod build {
    //! Run-time type information laid into a test image's data.

    /// A data section at `rva` holding, for each `(decorated, offset)`, its
    /// type descriptor, a locator for it and a one-slot vtable; and each
    /// vtable's RVA, in order. The image's base is `base`.
    pub fn rtti(rva: u32, base: u64, classes: &[(&str, u32)]) -> (Vec<u8>, Vec<u32>) {
        let mut b = Vec::new();
        let mut vtables = Vec::new();
        for (decorated, offset) in classes {
            let td = rva + b.len() as u32;
            b.extend([0u8; 16]);
            b.extend(decorated.as_bytes());
            b.push(0);
            while b.len() % 8 != 0 {
                b.push(0);
            }
            let loc = rva + b.len() as u32;
            for w in [1u32, *offset, 0, td, 0, loc] {
                b.extend(w.to_le_bytes());
            }
            b.extend((base + u64::from(loc)).to_le_bytes());
            vtables.push(rva + b.len() as u32);
            b.extend(0x1_4000_1000u64.to_le_bytes());
        }
        (b, vtables)
    }
}

#[cfg(test)]
mod tests {
    use super::build::rtti;
    use super::*;
    use crate::rekordbox::binary::pe::build::{image, Part};

    const BASE: u64 = 0x1_4000_0000;

    fn pe() -> (Pe, Vec<u32>) {
        let (data, vtables) = rtti(
            0x5000,
            BASE,
            &[
                (".?AVRowDataTrack@db@@", 0),
                (".?AVBrowseListManager@browse@@", 0),
                (".?AVBrowseListManager@browse@@", 0x18),
            ],
        );
        let file = image(
            BASE,
            &[
                Part {
                    name: ".text",
                    rva: 0x1000,
                    executable: true,
                    bytes: b".?AVNotData@x@@\0",
                },
                Part {
                    name: ".rdata",
                    rva: 0x5000,
                    executable: false,
                    bytes: &data,
                },
            ],
        );
        (Pe::parse(&file).unwrap(), vtables)
    }

    /// **Every class's vtables are found by its name**: through its type
    /// descriptor and locator, with the base's offset each vtable sits at; a
    /// name in code is no class.
    #[test]
    fn classes_are_found_by_name() {
        let (pe, vt) = pe();
        assert_eq!(
            classes(&pe, ""),
            vec![
                Class {
                    name: "browse::BrowseListManager".into(),
                    vtable: vt[1],
                    offset: 0
                },
                Class {
                    name: "browse::BrowseListManager".into(),
                    vtable: vt[2],
                    offset: 0x18
                },
                Class {
                    name: "db::RowDataTrack".into(),
                    vtable: vt[0],
                    offset: 0
                },
            ]
        );
        assert_eq!(classes(&pe, "RowData").len(), 1);
        assert!(classes(&pe, "NotData").is_empty());
    }
}
