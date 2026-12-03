//! How moshi.cpp names a tensor whose name does not fit GGML's 64 bytes.
//!
//! A name of 64 bytes or more is replaced by eight hex digits from its CRC-32
//! (the zlib polynomial, reflected): for each of the CRC's four bytes, lowest
//! first, the hex digit of that byte's *low* nibble, and then four `0`s — the
//! converter's loop writes one digit per byte and shifts a whole byte, so the
//! high nibbles never appear, and its four later shifts read a CRC already
//! shifted to zero. The name keeps 16 bits of the CRC; a loader holding the
//! names it expects computes each and checks that none collide.
//!
//! The rule is moshi.cpp's `WeightLoader::tensor_name` (`src/loader.h`) at
//! `f1fabbd1`, with its CRC from `src/crc-bbf.h`.

/// GGML's name buffer, terminator included.
const MAX_NAME: usize = 64;

/// The CRC-32 of `bytes`: zlib's, reflected, initial and final XOR all ones.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// The name moshi.cpp's GGUF stores for the tensor named `name`.
pub fn stored_name(name: &str) -> String {
    if name.len() < MAX_NAME {
        return name.to_string();
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let crc = crc32(name.as_bytes());
    let mut out = String::with_capacity(8);
    for i in 0..8 {
        let byte = if i < 4 { crc >> (8 * i) } else { 0 };
        out.push(HEX[(byte & 0xf) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard check value: CRC-32 of `"123456789"` is `0xcbf43926`.
    #[test]
    fn the_crc_is_zlibs() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }

    /// A name under 64 bytes is kept; a longer one is stored as the names the
    /// pinned Mimi GGUF holds — each computed independently with Python's
    /// `zlib.crc32` and found in that file at the shape the layer has.
    #[test]
    fn a_long_name_is_its_crcs_low_nibbles() {
        let short = "mimi.encoder.model.0.conv.conv.weight";
        assert_eq!(stored_name(short), short);
        assert_eq!(stored_name(&"x".repeat(63)), "x".repeat(63));
        let t = "mimi.encoder_transformer.transformer.layers";
        let d = "mimi.decoder_transformer.transformer.layers";
        for (name, stored) in [
            (format!("{t}.0.self_attn.in_projs.0.weight"), "0bd20000"),
            (format!("{t}.0.self_attn.out_projs.0.weight"), "5ded0000"),
            (format!("{t}.3.layer_scale_1.scale"), "b51f0000"),
            (format!("{d}.7.self_attn.in_projs.0.weight"), "07c80000"),
            (format!("{d}.7.self_attn.out_projs.0.weight"), "5d1d0000"),
            (format!("{d}.5.layer_scale_2.scale"), "69150000"),
        ] {
            assert_eq!(stored_name(&name), stored, "{name}");
        }
    }
}
