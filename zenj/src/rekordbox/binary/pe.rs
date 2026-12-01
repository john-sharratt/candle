//! A 64-bit Windows executable's sections, read from its file: each one's
//! name, the address it is loaded at relative to the module's base (its RVA),
//! and its bytes — enough to search its code as the running process holds it.

/// `IMAGE_SCN_MEM_EXECUTE`.
const EXECUTE: u32 = 0x2000_0000;
/// `IMAGE_NT_OPTIONAL_HDR64_MAGIC`.
const PE32_PLUS: u16 = 0x20B;
const SECTION_HEADER: usize = 40;

/// One section, as the file holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub rva: u32,
    pub executable: bool,
    pub bytes: Vec<u8>,
}

impl Section {
    /// Whether `rva` falls inside this section's bytes.
    pub fn holds(&self, rva: u32) -> bool {
        rva >= self.rva && ((rva - self.rva) as usize) < self.bytes.len()
    }
}

/// An executable's sections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pe {
    pub image_base: u64,
    pub sections: Vec<Section>,
}

fn u16_at(b: &[u8], at: usize) -> Result<u16, String> {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| format!("the file ends before offset {at:#x}"))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| format!("the file ends before offset {at:#x}"))
}

fn u64_at(b: &[u8], at: usize) -> Result<u64, String> {
    Ok(u64::from(u32_at(b, at)?) | (u64::from(u32_at(b, at + 4)?) << 32))
}

impl Pe {
    /// The sections of the executable whose file is `file`.
    pub fn parse(file: &[u8]) -> Result<Pe, String> {
        if file.get(..2) != Some(b"MZ") {
            return Err("no MZ header: not an executable".into());
        }
        let nt = u32_at(file, 0x3C)? as usize;
        if file.get(nt..nt + 4) != Some(b"PE\0\0") {
            return Err(format!("no PE signature at {nt:#x}"));
        }
        let coff = nt + 4;
        let count = u16_at(file, coff + 2)? as usize;
        let optional_size = u16_at(file, coff + 16)? as usize;
        let optional = coff + 20;
        let magic = u16_at(file, optional)?;
        if magic != PE32_PLUS {
            return Err(format!(
                "optional header magic {magic:#x}: not a 64-bit image"
            ));
        }
        let image_base = u64_at(file, optional + 24)?;
        let table = optional + optional_size;
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let h = table + i * SECTION_HEADER;
            let raw_name = file
                .get(h..h + 8)
                .ok_or_else(|| format!("section header {i} is cut short"))?;
            let end = raw_name.iter().position(|&c| c == 0).unwrap_or(8);
            let virtual_size = u32_at(file, h + 8)? as usize;
            let rva = u32_at(file, h + 12)?;
            let raw_size = u32_at(file, h + 16)? as usize;
            let raw_at = u32_at(file, h + 20)? as usize;
            let flags = u32_at(file, h + 36)?;
            // The file pads a section to its alignment; what is loaded ends at
            // its virtual size.
            let len = match virtual_size {
                0 => raw_size,
                v => raw_size.min(v),
            };
            let bytes = file
                .get(raw_at..raw_at + len)
                .ok_or_else(|| format!("section {i}'s data runs past the file"))?
                .to_vec();
            sections.push(Section {
                name: String::from_utf8_lossy(&raw_name[..end]).into_owned(),
                rva,
                executable: flags & EXECUTE != 0,
                bytes,
            });
        }
        Ok(Pe {
            image_base,
            sections,
        })
    }

    /// The section holding `rva`.
    pub fn section_of(&self, rva: u32) -> Option<&Section> {
        self.sections.iter().find(|s| s.holds(rva))
    }

    /// The executable sections: the code.
    pub fn code(&self) -> impl Iterator<Item = &Section> {
        self.sections.iter().filter(|s| s.executable)
    }
}

#[cfg(test)]
pub mod build {
    //! A minimal PE32+ image, for tests: headers and the given sections.

    use super::{EXECUTE, PE32_PLUS, SECTION_HEADER};

    pub struct Part<'a> {
        pub name: &'a str,
        pub rva: u32,
        pub executable: bool,
        pub bytes: &'a [u8],
    }

    pub fn image(image_base: u64, parts: &[Part]) -> Vec<u8> {
        let nt = 0x40usize;
        let optional_size = 0xF0usize;
        let table = nt + 4 + 20 + optional_size;
        let mut raw_at = table + parts.len() * SECTION_HEADER;
        let mut f = vec![0u8; raw_at];
        f[..2].copy_from_slice(b"MZ");
        f[0x3C..0x40].copy_from_slice(&(nt as u32).to_le_bytes());
        f[nt..nt + 4].copy_from_slice(b"PE\0\0");
        let coff = nt + 4;
        f[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
        f[coff + 2..coff + 4].copy_from_slice(&(parts.len() as u16).to_le_bytes());
        f[coff + 16..coff + 18].copy_from_slice(&(optional_size as u16).to_le_bytes());
        let optional = coff + 20;
        f[optional..optional + 2].copy_from_slice(&PE32_PLUS.to_le_bytes());
        f[optional + 24..optional + 32].copy_from_slice(&image_base.to_le_bytes());
        for (i, p) in parts.iter().enumerate() {
            let h = table + i * SECTION_HEADER;
            let n = p.name.len().min(8);
            f[h..h + n].copy_from_slice(&p.name.as_bytes()[..n]);
            let len = p.bytes.len() as u32;
            f[h + 8..h + 12].copy_from_slice(&len.to_le_bytes());
            f[h + 12..h + 16].copy_from_slice(&p.rva.to_le_bytes());
            f[h + 16..h + 20].copy_from_slice(&len.to_le_bytes());
            f[h + 20..h + 24].copy_from_slice(&(raw_at as u32).to_le_bytes());
            let flags: u32 = if p.executable {
                EXECUTE | 0x20
            } else {
                0x4000_0040
            };
            f[h + 36..h + 40].copy_from_slice(&flags.to_le_bytes());
            raw_at += p.bytes.len();
        }
        for p in parts {
            f.extend_from_slice(p.bytes);
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::build::{image, Part};
    use super::*;

    /// **An image's sections read back as written**: names, RVAs, whether
    /// each is code, and their bytes; an RVA finds its section.
    #[test]
    fn an_images_sections_read_back() {
        let file = image(
            0x1_4000_0000,
            &[
                Part {
                    name: ".text",
                    rva: 0x1000,
                    executable: true,
                    bytes: &[0x90, 0xC3],
                },
                Part {
                    name: ".data",
                    rva: 0x2000,
                    executable: false,
                    bytes: &[1, 2, 3, 4],
                },
            ],
        );
        let pe = Pe::parse(&file).unwrap();
        assert_eq!(pe.image_base, 0x1_4000_0000);
        assert_eq!(
            pe.sections,
            vec![
                Section {
                    name: ".text".into(),
                    rva: 0x1000,
                    executable: true,
                    bytes: vec![0x90, 0xC3],
                },
                Section {
                    name: ".data".into(),
                    rva: 0x2000,
                    executable: false,
                    bytes: vec![1, 2, 3, 4],
                },
            ]
        );
        assert_eq!(
            pe.section_of(0x2003).map(|s| s.name.as_str()),
            Some(".data")
        );
        assert_eq!(pe.section_of(0x2004), None);
        assert_eq!(pe.code().count(), 1);
    }

    #[test]
    fn a_file_that_is_no_image_is_refused() {
        assert_eq!(
            Pe::parse(b"hello").unwrap_err(),
            "no MZ header: not an executable"
        );
        let mut file = image(0, &[]);
        file[0x40] = b'X';
        assert_eq!(Pe::parse(&file).unwrap_err(), "no PE signature at 0x40");
    }
}
