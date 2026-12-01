//! Which release an executable is: the file version in its resources'
//! `VS_FIXEDFILEINFO`, as `major.minor.patch` — what the offsets file names
//! its blocks by (`7.2.19`).

use super::pe::Pe;

/// `VS_FIXEDFILEINFO.dwSignature`.
const FIXED_FILE_INFO: [u8; 4] = 0xFEEF_04BDu32.to_le_bytes();

/// The release `pe` is, from its resources.
pub fn version_of(pe: &Pe) -> Result<String, String> {
    let rsrc = pe
        .sections
        .iter()
        .find(|s| s.name == ".rsrc")
        .ok_or("the executable has no resources")?;
    let b = &rsrc.bytes;
    let at = b
        .windows(4)
        .position(|w| w == FIXED_FILE_INFO)
        .ok_or("the executable's resources hold no version")?;
    let word = |i: usize| -> Result<u32, String> {
        b.get(at + i..at + i + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .ok_or_else(|| "the executable's version is cut short".to_string())
    };
    let (ms, ls) = (word(8)?, word(12)?);
    Ok(format!("{}.{}.{}", ms >> 16, ms & 0xFFFF, ls >> 16))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rekordbox::binary::pe::build::{image, Part};

    /// **The release is read from the fixed file info**: 7.2.19 from its
    /// version words, whatever precedes them in the resources.
    #[test]
    fn the_release_is_read_from_the_resources() {
        let mut rsrc = vec![0xAAu8; 6];
        rsrc.extend_from_slice(&0xFEEF_04BDu32.to_le_bytes());
        rsrc.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        rsrc.extend_from_slice(&0x0007_0002u32.to_le_bytes());
        rsrc.extend_from_slice(&0x0013_0004u32.to_le_bytes());
        let file = image(
            0,
            &[Part {
                name: ".rsrc",
                rva: 0x1000,
                executable: false,
                bytes: &rsrc,
            }],
        );
        let pe = Pe::parse(&file).unwrap();
        assert_eq!(version_of(&pe).unwrap(), "7.2.19");
        let bare = Pe::parse(&image(0, &[])).unwrap();
        assert_eq!(
            version_of(&bare).unwrap_err(),
            "the executable has no resources"
        );
    }
}
