//! Signatures written from a release whose globals are known: for each
//! instruction reaching a global, its bytes and those of the instructions
//! after it, every displacement and immediate of four bytes or more left
//! open (addresses, struct offsets and constants a rebuild may move) and
//! every branch's offset too, grown an instruction at a time until the
//! pattern matches that one place in the code alone.

use iced_x86::{ConstantOffsets, Decoder, DecoderOptions, FlowControl, Instruction, OpKind};

use super::pe::Pe;
use super::refs::{refs_to, Ref};
use super::signature::Signature;
use crate::deck::offsets::Offsets;

/// The longest signature written.
pub const LONGEST: usize = 64;
/// The shortest worth checking for uniqueness.
const SHORTEST: usize = 8;
/// How many signatures are written for each global.
pub const PER_GLOBAL: usize = 3;
/// How many of a global's references are tried.
const TRIED: usize = 32;

/// The bytes of `ins`, at offset `at` of `code`, with what a rebuild may
/// change left open.
fn masked(code: &[u8], at: usize, ins: &Instruction, offsets: &ConstantOffsets) -> Vec<Option<u8>> {
    let len = ins.len();
    let mut out: Vec<Option<u8>> = code[at..at + len].iter().map(|b| Some(*b)).collect();
    let mut open = |from: usize, size: usize| {
        for b in out.iter_mut().skip(from).take(size) {
            *b = None;
        }
    };
    if offsets.has_displacement() && offsets.displacement_size() >= 4 {
        open(offsets.displacement_offset(), offsets.displacement_size());
    }
    if offsets.has_immediate() && offsets.immediate_size() >= 4 {
        open(offsets.immediate_offset(), offsets.immediate_size());
    }
    if offsets.has_immediate2() && offsets.immediate_size2() >= 4 {
        open(offsets.immediate_offset2(), offsets.immediate_size2());
    }
    if ins.op_kind(0) == OpKind::NearBranch64 {
        // A branch's offset is the instruction's last bytes: four for a near
        // one, one for a short.
        let next = i64::from(ins.next_ip() as u32);
        let to = ins.near_branch64() as i64;
        let near = len >= 5 && {
            let d = len - 4;
            i64::from(i32::from_le_bytes([
                code[at + d],
                code[at + d + 1],
                code[at + d + 2],
                code[at + d + 3],
            ])) == to - next
        };
        if near {
            open(len - 4, 4);
        } else {
            open(len - 1, 1);
        }
    }
    out
}

/// A signature for the reference `r` in `code`, a section loaded at
/// `code_rva`: the shortest that matches only there, if one of at most
/// [`LONGEST`] bytes does.
pub fn sign(code: &[u8], code_rva: u32, r: Ref) -> Option<Signature> {
    let mut d = Decoder::with_ip(
        64,
        &code[r.at..],
        u64::from(code_rva) + r.at as u64,
        DecoderOptions::NONE,
    );
    let mut bytes: Vec<Option<u8>> = Vec::new();
    let (mut disp, mut end) = (0, 0);
    let mut ins = Instruction::default();
    while d.can_decode() {
        let at = r.at + bytes.len();
        d.decode_out(&mut ins);
        if ins.is_invalid() || bytes.len() + ins.len() > LONGEST {
            return None;
        }
        let offsets = d.get_constant_offsets(&ins);
        if bytes.is_empty() {
            disp = offsets.displacement_offset();
            end = ins.len();
        }
        bytes.extend(masked(code, at, &ins, &offsets));
        // The reaching instruction's own displacement is always open.
        for b in bytes.iter_mut().skip(disp).take(4) {
            *b = None;
        }
        if bytes.len() >= SHORTEST {
            let s = Signature {
                bytes: bytes.clone(),
                disp,
                end,
            };
            if s.find(code, 2).len() == 1 {
                return Some(s);
            }
        }
        if matches!(
            ins.flow_control(),
            FlowControl::Return | FlowControl::Interrupt | FlowControl::UnconditionalBranch
        ) {
            // The code that follows is another function's, or padding.
            return None;
        }
    }
    None
}

/// Up to [`PER_GLOBAL`] signatures for the global at `target`, the shortest
/// first, from the code section `code` loaded at `code_rva`.
pub fn sign_global(code: &[u8], code_rva: u32, target: u32) -> Vec<Signature> {
    let mut found: Vec<Signature> = refs_to(code, code_rva, target)
        .into_iter()
        .take(TRIED)
        .filter_map(|r| sign(code, code_rva, r))
        .collect();
    found.sort_by_key(|s| s.bytes.len());
    found.truncate(PER_GLOBAL);
    found
}

/// `block`, read correctly from the release `pe` is, with signatures for
/// every one of its globals in place of those it had.
pub fn sign_block(block: &Offsets, pe: &Pe) -> Result<Offsets, String> {
    let mut sigs = Vec::new();
    for g in block.globals() {
        let found: Vec<Signature> = pe
            .code()
            .flat_map(|s| sign_global(&s.bytes, s.rva, g as u32))
            .take(PER_GLOBAL)
            .collect();
        if found.is_empty() {
            return Err(format!(
                "no code of this release reaches {}'s global {g:08X} in a way a signature can hold",
                block.version
            ));
        }
        sigs.extend(found.into_iter().map(|s| (g, s)));
    }
    let mut signed = block.clone();
    signed.sigs = sigs;
    Ok(signed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two functions loading the same global at 0x5000, followed by
    /// different instructions; the first's opening bytes are also the
    /// second's.
    fn code() -> Vec<u8> {
        let mut c = vec![0xCCu8; 4];
        // 0x1004: mov rax,[rip+d]; mov rcx,[rax+0x20]; ret
        let at = c.len();
        c.extend([0x48, 0x8B, 0x05]);
        c.extend((0x5000i32 - (0x1000 + at as i32 + 7)).to_le_bytes());
        c.extend([0x48, 0x8B, 0x48, 0x20, 0xC3]);
        c.extend([0xCC; 3]);
        // 0x1014: mov rax,[rip+d]; mov rcx,[rax+0x28]; ret
        let at = c.len();
        c.extend([0x48, 0x8B, 0x05]);
        c.extend((0x5000i32 - (0x1000 + at as i32 + 7)).to_le_bytes());
        c.extend([0x48, 0x8B, 0x48, 0x28, 0xC3]);
        c
    }

    /// **Each reference is signed by the instructions that tell it apart**:
    /// the load alone matches both, so each grows to its next instruction.
    #[test]
    fn each_reference_grows_until_it_is_alone() {
        let code = code();
        let sigs = sign_global(&code, 0x1000, 0x5000);
        assert_eq!(
            sigs.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            [
                "48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7",
                "48 8B 05 ?? ?? ?? ?? 48 8B 48 28 @3:7",
            ]
        );
        for s in &sigs {
            let at = s.find(&code, 2);
            assert_eq!(at.len(), 1);
            assert_eq!(s.target(&code, 0x1000, at[0]), 0x5000);
        }
    }

    /// **A block is signed for each of its globals**, and a global no code
    /// reaches is refused.
    #[test]
    fn a_block_is_signed_for_each_global() {
        use crate::deck::offsets::parse;
        use crate::rekordbox::binary::pe::build::{image, Part};

        let code = code();
        let file = image(
            0,
            &[Part {
                name: ".text",
                rva: 0x1000,
                executable: true,
                bytes: &code,
            }],
        );
        let pe = Pe::parse(&file).unwrap();
        let block = &parse("7.0.9\n00005000 20 124\n\n00005000 0 1A0\n00005000 0 130\n00005000 8 0\n00005000 8 0\n")
            .unwrap()["7.0.9"];
        let signed = sign_block(block, &pe).unwrap();
        assert_eq!(
            signed.to_string(),
            "7.0.9\n00005000 20 124\n\n00005000 0 1A0\n00005000 0 130\n00005000 8 0\n00005000 8 0\n\n\
             #sig 00005000 48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7\n\
             #sig 00005000 48 8B 05 ?? ?? ?? ?? 48 8B 48 28 @3:7\n"
        );
        let elsewhere = &parse("7.0.9\n00007000 20 124\n").unwrap()["7.0.9"];
        assert_eq!(
            sign_block(elsewhere, &pe).unwrap_err(),
            "no code of this release reaches 7.0.9's global 00007000 in a way a signature can hold"
        );
    }

    /// **A branch's offset and a 32-bit displacement are left open**; a
    /// one-byte displacement is kept.
    #[test]
    fn what_a_rebuild_moves_is_left_open() {
        // call rel32; mov eax,[rcx+0x12345678]; mov eax,[rcx+0x10]; jmp short
        let code = [
            0xE8, 0x10, 0x00, 0x00, 0x00, //
            0x8B, 0x81, 0x78, 0x56, 0x34, 0x12, //
            0x8B, 0x41, 0x10, //
            0xEB, 0x02,
        ];
        let mut d = Decoder::with_ip(64, &code, 0x1000, DecoderOptions::NONE);
        let mut out = Vec::new();
        let mut at = 0;
        while d.can_decode() {
            let ins = d.decode();
            out.extend(masked(&code, at, &ins, &d.get_constant_offsets(&ins)));
            at += ins.len();
        }
        let shown = Signature {
            bytes: out,
            disp: 0,
            end: 4,
        }
        .to_string();
        assert_eq!(
            shown,
            "E8 ?? ?? ?? ?? 8B 81 ?? ?? ?? ?? 8B 41 10 EB ?? @0:4"
        );
    }
}
