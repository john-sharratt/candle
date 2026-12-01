//! The instructions that reach an address: every RIP-relative operand in a
//! code section whose effective address is a given RVA. A global the deck
//! reader's chains start from is a static pointer, and the code that loads it
//! is what survives a release — the address moves, the instructions around it
//! rarely do.
//!
//! The search does not trust a linear sweep, which data in a code section can
//! knock out of step: it looks for every 32-bit value that would reach the
//! target from where it sits, for each size of immediate that may follow it,
//! and then decodes the instruction that would hold it.

use iced_x86::{Decoder, DecoderOptions, Instruction};

/// The longest x86 instruction: how far back of a displacement its
/// instruction may start.
const LONGEST: usize = 15;
/// The sizes of immediate that may follow a displacement.
const IMMEDIATES: [usize; 4] = [0, 1, 2, 4];

/// An instruction reaching the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ref {
    /// Where it starts.
    pub rva: u32,
    /// Its offset in the code section.
    pub at: usize,
    pub len: usize,
}

/// The instruction at offset `at` of `code`, a section loaded at `code_rva`.
pub fn decode_at(code: &[u8], code_rva: u32, at: usize) -> Instruction {
    let mut d = Decoder::with_ip(
        64,
        &code[at..],
        u64::from(code_rva) + at as u64,
        DecoderOptions::NONE,
    );
    d.decode()
}

/// Every instruction of `code`, a section loaded at `code_rva`, whose
/// RIP-relative operand is `target`, in order.
pub fn refs_to(code: &[u8], code_rva: u32, target: u32) -> Vec<Ref> {
    let mut out: Vec<Ref> = Vec::new();
    if code.len() < 4 {
        return out;
    }
    let target = i64::from(target);
    for i in 0..=code.len() - 4 {
        let disp = i64::from(i32::from_le_bytes([
            code[i],
            code[i + 1],
            code[i + 2],
            code[i + 3],
        ]));
        let after = i64::from(code_rva) + i as i64 + 4;
        if !IMMEDIATES
            .iter()
            .any(|imm| after + *imm as i64 + disp == target)
        {
            continue;
        }
        for start in i.saturating_sub(LONGEST)..i {
            let ins = decode_at(code, code_rva, start);
            if ins.is_invalid()
                || !ins.is_ip_rel_memory_operand()
                || ins.ip_rel_memory_address() != target as u64
                || start + ins.len() <= i
            {
                continue;
            }
            if out.last().map(|r| r.at) != Some(start) {
                out.push(Ref {
                    rva: code_rva + start as u32,
                    at: start,
                    len: ins.len(),
                });
            }
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Code at 0x1000: `nop`; `mov rax,[rip+0x3FF8]` (reaching 0x5000);
    /// `mov rcx,[rax+0x20]`; `cmp byte [rip+0x3FEA],0` (reaching 0x5000 past
    /// its immediate); `mov eax,0x3FF8` (the same bytes, reaching nothing);
    /// `ret`.
    pub const CODE: [u8; 29] = [
        0x90, //
        0x48, 0x8B, 0x05, 0xF8, 0x3F, 0x00, 0x00, //
        0x48, 0x8B, 0x48, 0x20, //
        0x80, 0x3D, 0xED, 0x3F, 0x00, 0x00, 0x00, //
        0xB8, 0xF8, 0x3F, 0x00, 0x00, //
        0x90, 0x90, 0x90, 0x90, //
        0xC3,
    ];

    /// **Both references to the global are found, and nothing else**: the
    /// load, and the compare whose immediate follows its displacement; the
    /// same four bytes in an immediate reach nothing.
    #[test]
    fn the_code_reaching_a_global_is_found() {
        assert_eq!(
            refs_to(&CODE, 0x1000, 0x5000),
            vec![
                Ref {
                    rva: 0x1001,
                    at: 1,
                    len: 7
                },
                Ref {
                    rva: 0x100C,
                    at: 12,
                    len: 7
                },
            ]
        );
        assert_eq!(refs_to(&CODE, 0x1000, 0x5001), vec![]);
        assert_eq!(refs_to(&CODE[..3], 0x1000, 0x5000), vec![]);
    }
}
