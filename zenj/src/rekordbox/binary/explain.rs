//! `zenj offsets explain`: for each global a release's chains start from,
//! the section it lies in, how much code reaches it, and the first of that
//! code disassembled — what the struct offsets after each load are, read
//! from the code that uses them.

use super::listing::listing;
use super::pe::Pe;
use super::refs::refs_to;
use super::version::version_of;
use crate::deck::offsets::Offsets;

/// How many references of each global are listed.
pub const LISTED: usize = 6;
/// How many instructions each listing runs to.
pub const RUN: usize = 14;

/// The report for `block` in the executable `pe`.
pub fn explain(block: &Offsets, pe: &Pe) -> Vec<String> {
    let mut out = vec![format!(
        "rekordbox {} (image base {:#x}), offsets block {}",
        version_of(pe).unwrap_or_else(|e| format!("of unknown release: {e}")),
        pe.image_base,
        block.version
    )];
    for g in block.globals() {
        let section = pe
            .section_of(g as u32)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| "no section (uninitialised data)".into());
        let refs: Vec<(u32, &[u8], usize)> = pe
            .code()
            .flat_map(|s| {
                refs_to(&s.bytes, s.rva, g as u32)
                    .into_iter()
                    .map(move |r| (s.rva, s.bytes.as_slice(), r.at))
            })
            .collect();
        out.push(String::new());
        out.push(format!(
            "global {g:08X} in {section}: {} instructions reach it",
            refs.len()
        ));
        for (rva, code, at) in refs.iter().take(LISTED) {
            out.push(String::new());
            out.extend(listing(code, *rva, *at, RUN));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::offsets::parse;
    use crate::rekordbox::binary::pe::build::{image, Part};

    /// **Each global is reported with the code that reaches it**, listed
    /// from the reaching instruction.
    #[test]
    fn each_global_is_explained_by_its_code() {
        let code = [
            0xCC, 0x48, 0x8B, 0x05, 0xF8, 0x3F, 0x00, 0x00, 0x48, 0x8B, 0x48, 0x20, 0xC3,
        ];
        let file = image(
            0,
            &[
                Part {
                    name: ".text",
                    rva: 0x1000,
                    executable: true,
                    bytes: &code,
                },
                Part {
                    name: ".data",
                    rva: 0x5000,
                    executable: false,
                    bytes: &[0; 8],
                },
            ],
        );
        let pe = Pe::parse(&file).unwrap();
        let block = &parse("7.0.9\n00005000 20 124\n").unwrap()["7.0.9"];
        let report = explain(block, &pe);
        assert_eq!(
            report[0],
            "rekordbox of unknown release: the executable has no resources (image base 0x0), offsets block 7.0.9"
        );
        assert_eq!(
            &report[1..3],
            ["", "global 00005000 in .data: 1 instructions reach it"]
        );
        assert_eq!(report[4].split_whitespace().last(), Some("rax,[5000h]"));
        assert_eq!(report.len(), 4 + 3);
    }
}
