//! Code as text: the instructions from an address, each with its RVA, its
//! bytes and its Intel-syntax disassembly — what `zenj offsets explain`
//! prints of the code reaching each global.

use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter};

/// The `count` instructions of `code`, a section loaded at `code_rva`, from
/// its offset `at`, one line each.
pub fn listing(code: &[u8], code_rva: u32, at: usize, count: usize) -> Vec<String> {
    let mut d = Decoder::with_ip(
        64,
        &code[at..],
        u64::from(code_rva) + at as u64,
        DecoderOptions::NONE,
    );
    let mut f = IntelFormatter::new();
    let mut ins = Instruction::default();
    let mut out = Vec::with_capacity(count);
    let mut from = at;
    while d.can_decode() && out.len() < count {
        d.decode_out(&mut ins);
        let bytes: Vec<String> = code[from..from + ins.len()]
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect();
        let mut text = String::new();
        f.format(&ins, &mut text);
        out.push(format!("{:08X}  {:<30} {text}", ins.ip(), bytes.join(" ")));
        from += ins.len();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each instruction is one line**: its RVA, its bytes, its text, the
    /// global it reaches shown as the RVA it is.
    #[test]
    fn code_is_listed_one_instruction_a_line() {
        let code = [
            0x48, 0x8B, 0x05, 0xF9, 0x3F, 0x00, 0x00, 0x48, 0x8B, 0x48, 0x20, 0xC3,
        ];
        assert_eq!(
            listing(&code, 0x1000, 0, 2),
            [
                "00001000  48 8B 05 F9 3F 00 00           mov rax,[5000h]",
                "00001007  48 8B 48 20                    mov rcx,[rax+20h]",
            ]
        );
    }
}
