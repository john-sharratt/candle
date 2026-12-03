//! rekordbox's texts as its objects hold them: a JUCE `String` is one
//! pointer to its UTF-8, ended by a NUL.

use super::memory::Memory;

/// The longest text read.
pub const TEXT_MAX: usize = 512;

/// The UTF-8 text the pointer at `at` points to, up to its NUL; empty for a
/// null pointer; none when it cannot be read or is no UTF-8.
pub fn text(mem: &dyn Memory, at: usize) -> Option<String> {
    let p = mem.read_u64(at).ok()? as usize;
    if p == 0 {
        return Some(String::new());
    }
    let mut b = vec![0u8; TEXT_MAX];
    // A text near a region's end reads in shorter steps.
    let mut len = TEXT_MAX;
    while mem.read_into(p, &mut b[..len]).is_err() {
        len /= 2;
        if len < 8 {
            return None;
        }
    }
    let end = b[..len].iter().position(|&c| c == 0)?;
    String::from_utf8(b[..end].to_vec()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;

    /// **A text is read to its NUL through its pointer**; a null pointer is
    /// empty, one into nothing is none.
    #[test]
    fn a_text_is_read_through_its_pointer() {
        let mut m = Image::at(0);
        let mut b = b"Voices In My Head\0junk".to_vec();
        b.resize(TEXT_MAX, 0);
        m.write(0x2000, &b);
        m.pointer(0x1000, 0x2000);
        m.pointer(0x1100, 0);
        m.pointer(0x1200, 0x9000);
        assert_eq!(text(&m, 0x1000).as_deref(), Some("Voices In My Head"));
        assert_eq!(text(&m, 0x1100).as_deref(), Some(""));
        assert_eq!(text(&m, 0x1200), None);
    }
}
