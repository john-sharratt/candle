//! What an object in rekordbox's memory is, from MSVC's run-time type
//! information: an object with virtual functions starts with its vtable, the
//! slot before the vtable points at its complete object locator, and that
//! names the class's type descriptor, whose decorated name ends the record.
//!
//! ```text
//! object ──► vtable ──► [-1] locator { 1, offset, cd, type RVA, … }
//!                                           └──► base + type RVA + 0x10: ".?AVDeck@djplay@@"
//! ```

use super::memory::Memory;

/// x64's complete object locators carry signature 1 and image-relative
/// addresses.
const LOCATOR_X64: u32 = 1;
const TYPE_NAME_AT: usize = 0x10;
const NAME_MAX: usize = 160;

fn u32_of(mem: &dyn Memory, at: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    mem.read_into(at, &mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

/// `djplay::Deck` from `.?AVDeck@djplay@@`; a template's name is left as it
/// is decorated.
pub fn undecorate(name: &str) -> String {
    let Some(body) = name
        .strip_prefix(".?AV")
        .or_else(|| name.strip_prefix(".?AU"))
        .and_then(|b| b.strip_suffix("@@"))
    else {
        return name.to_string();
    };
    if body.contains('?') {
        return name.to_string();
    }
    let mut parts: Vec<&str> = body.split('@').collect();
    parts.reverse();
    parts.join("::")
}

/// The start of the object a pointer to one of its bases points into: a
/// pointer at a base's vtable less that vtable's offset in the whole object,
/// as its locator records it. None where no locator stands behind it.
pub fn whole(mem: &dyn Memory, at: usize) -> Option<usize> {
    if at < 0x10000 || !at.is_multiple_of(8) {
        return None;
    }
    let vtable = mem.read_u64(at).ok()? as usize;
    if vtable < 0x10000 || !vtable.is_multiple_of(8) {
        return None;
    }
    let locator = mem.read_u64(vtable - 8).ok()? as usize;
    if u32_of(mem, locator)? != LOCATOR_X64 {
        return None;
    }
    at.checked_sub(u32_of(mem, locator + 4)? as usize)
}

/// The class of the object at `obj`, if it is one with a vtable the module
/// describes.
pub fn class_of(mem: &dyn Memory, obj: usize) -> Option<String> {
    if obj < 0x10000 || !obj.is_multiple_of(8) {
        return None;
    }
    let vtable = mem.read_u64(obj).ok()? as usize;
    if vtable < 0x10000 || !vtable.is_multiple_of(8) {
        return None;
    }
    let locator = mem.read_u64(vtable - 8).ok()? as usize;
    if u32_of(mem, locator)? != LOCATOR_X64 {
        return None;
    }
    let ty = u32_of(mem, locator + 12)? as usize;
    let mut raw = [0u8; NAME_MAX];
    let at = mem.base().checked_add(ty)? + TYPE_NAME_AT;
    // A name near the end of a readable region is read in shorter steps.
    let mut len = NAME_MAX;
    while mem.read_into(at, &mut raw[..len]).is_err() {
        len /= 2;
        if len < 8 {
            return None;
        }
    }
    let end = raw[..len].iter().position(|&c| c == 0)?;
    let name = std::str::from_utf8(&raw[..end]).ok()?;
    name.starts_with(".?A").then(|| undecorate(name))
}

#[cfg(test)]
pub mod build {
    //! Objects with run-time type information, written into a fake image.

    use crate::deck::memory::fake::Image;

    /// Write a class named `decorated` into `m`: its type descriptor at
    /// module offset `ty`, its locator at `locator`, its vtable at `vtable`;
    /// an object at `obj` of it.
    pub fn object(
        m: &mut Image,
        decorated: &str,
        ty: usize,
        locator: usize,
        vtable: usize,
        obj: usize,
    ) {
        base_of(m, decorated, ty, locator, vtable, obj, 0);
    }

    /// As [`object`], the vtable a base's `offset` bytes into the object at
    /// `obj - offset`.
    pub fn base_of(
        m: &mut Image,
        decorated: &str,
        ty: usize,
        locator: usize,
        vtable: usize,
        obj: usize,
        offset: u32,
    ) {
        let base = m.base;
        let mut name = vec![0u8; 0x10];
        name.extend_from_slice(decorated.as_bytes());
        name.push(0);
        name.resize(0x10 + 160, 0);
        m.write(base + ty, &name);
        let mut loc = Vec::new();
        for w in [1u32, offset, 0, ty as u32, 0, 0] {
            loc.extend_from_slice(&w.to_le_bytes());
        }
        m.write(locator, &loc);
        m.pointer(vtable - 8, locator);
        m.pointer(obj, vtable);
    }
}

#[cfg(test)]
mod tests {
    use super::build::object;
    use super::*;
    use crate::deck::memory::fake::Image;

    #[test]
    fn decorated_names_read_as_written() {
        assert_eq!(undecorate(".?AVDeck@djplay@@"), "djplay::Deck");
        assert_eq!(undecorate(".?AUState@@"), "State");
        assert_eq!(undecorate(".?AV?$vector@H@std@@"), ".?AV?$vector@H@std@@");
    }

    /// **An object's class is read through its vtable's locator**; a
    /// pointer to anything else names no class.
    #[test]
    fn an_objects_class_is_read() {
        let mut m = Image::at(0x1_4000_0000);
        object(
            &mut m,
            ".?AVPlayer@djplay@@",
            0x700_0000,
            0x1_4600_0000,
            0x1_4500_0010,
            0x2000_0000,
        );
        assert_eq!(class_of(&m, 0x2000_0000).as_deref(), Some("djplay::Player"));
        m.pointer(0x2100_0000, 0x3000_0000);
        assert_eq!(class_of(&m, 0x2100_0000), None);
        assert_eq!(class_of(&m, 0x2000_0004), None);
    }

    /// **A pointer into an object at a base is taken back to the object's
    /// start** by the offset its base's locator records; an object's own
    /// start is itself.
    #[test]
    fn a_base_pointer_finds_its_whole_object() {
        let mut m = Image::at(0x1_4000_0000);
        super::build::base_of(
            &mut m,
            ".?AVBrowseListViewer@browse@@",
            0x700_0000,
            0x1_4600_0000,
            0x1_4500_0010,
            0x2000_0128,
            0x128,
        );
        assert_eq!(whole(&m, 0x2000_0128), Some(0x2000_0000));
        object(
            &mut m,
            ".?AVPlayer@djplay@@",
            0x700_1000,
            0x1_4600_1000,
            0x1_4500_1010,
            0x2100_0000,
        );
        assert_eq!(whole(&m, 0x2100_0000), Some(0x2100_0000));
        assert_eq!(whole(&m, 0x2200_0000), None);
    }
}
