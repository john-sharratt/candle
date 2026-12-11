//! Tests that pin the IQ4_NL bytes, the GGUF file code, the codebook decode and
//! the dot product against llama.cpp's behaviour.
//!
//! The 18-byte layout is asserted directly, since `repr(C)` makes the field bytes
//! the on-disk bytes. A hand-built raw block decodes lane by lane through the
//! low/high nibble split against the exact `kvalues_iq4nl` codebook; exact bytes
//! are checked for a block whose values land on codebook entries at `d = 1`; the
//! lower index wins a nearest-index tie; GGUF file code 20 round-trips; and
//! `vec_dot` is compared with a dequantized f32 reference.

use super::*;

#[cfg(test)]
pub(super) mod iq4_nl_tests {
    use super::{best_index_iq4nl, BlockIq4Nl, BlockQ8_0, GgmlType, IQ4NL_KVALUES, QK4_NL};
    use crate::quantized::{GgmlDType, Int8Mode};
    use half::f16;

    /// IQ4_NL is a first-class 4-bit weight format: it is not itself a KO twin (`is_ko` false),
    /// but it repacks to one exactly like every other 4-bit source — the same-width `Q4_KO` in
    /// `Performance`, one notch up to `Q5_KO` in `Precision`. `Int8Mode::Off` has no twin for any
    /// dtype. Pinned so the twin choice stays in step with the `Q4_0`/`Q4_1`/`Q4_K` rows.
    #[test]
    fn iq4_nl_has_a_4bit_ko_twin() {
        assert!(!GgmlDType::Iq4Nl.is_ko());
        assert_eq!(
            GgmlDType::Iq4Nl.to_ko(Int8Mode::Performance).unwrap(),
            GgmlDType::Q4_KO
        );
        assert_eq!(
            GgmlDType::Iq4Nl.to_ko(Int8Mode::Precision).unwrap(),
            GgmlDType::Q5_KO
        );
        // Same twins the other 4-bit sources pick — IQ4_NL must not drift from them.
        assert_eq!(
            GgmlDType::Iq4Nl.to_ko(Int8Mode::Performance).unwrap(),
            GgmlDType::Q4_0.to_ko(Int8Mode::Performance).unwrap()
        );
        assert_eq!(
            GgmlDType::Iq4Nl.to_ko(Int8Mode::Precision).unwrap(),
            GgmlDType::Q4_0.to_ko(Int8Mode::Precision).unwrap()
        );
        assert!(GgmlDType::Iq4Nl.to_ko(Int8Mode::Off).is_err());
    }

    /// The 18-byte block layout `{ d: f16, qs: [u8; 16] }` is what we assert against —
    /// `#[repr(C)]` makes the field bytes the on-disk bytes. Byte-identical to Q4_0.
    #[test]
    fn block_is_18_bytes() {
        assert_eq!(std::mem::size_of::<BlockIq4Nl>(), 18);
        assert_eq!(GgmlDType::Iq4Nl.type_size(), 18);
        assert_eq!(GgmlDType::Iq4Nl.block_size(), 32);
    }

    /// The codebook is verbatim ggml `kvalues_iq4nl`: asymmetric, -127..113.
    #[test]
    fn codebook_is_verbatim_ggml() {
        assert_eq!(
            IQ4NL_KVALUES,
            [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        );
    }

    /// GGUF on-disk file code for IQ4_NL is 20 (matches llama.cpp `GGML_TYPE_IQ4_NL`), and
    /// it round-trips through our translation boundary and the workspace discriminant.
    #[test]
    fn gguf_file_code_is_20() {
        assert_eq!(GgmlDType::Iq4Nl.to_gguf_file_code(), 20);
        assert_eq!(
            GgmlDType::from_gguf_file_code(20).unwrap(),
            GgmlDType::Iq4Nl
        );
        assert_eq!(GgmlDType::from_u32(53).unwrap(), GgmlDType::Iq4Nl);
        assert_eq!(GgmlDType::Iq4Nl.to_u32(), 53);
    }

    /// Decode a hand-built raw block and check every touched lane, exercising the low/high
    /// nibble split (low → position j, high → position j+16) and the codebook lookup under a
    /// non-trivial f16 scale (`d = 0.5`). Codebook values are integers, so `d * kv` is exact.
    #[test]
    fn decode_known_raw_block() {
        let mut blk = BlockIq4Nl::zeros();
        blk.d = f16::from_f32(0.5);
        blk.qs[0] = 15 << 4; // low idx 0 -> -127, high idx 15 -> 113
        blk.qs[5] = 8 | (7 << 4); // low idx 8 -> 1,  high idx 7 -> -10
        let mut ys = vec![0f32; QK4_NL];
        BlockIq4Nl::to_float(std::slice::from_ref(&blk), &mut ys);
        assert_eq!(ys[0], -127.0 * 0.5); // -63.5
        assert_eq!(ys[16], 113.0 * 0.5); // 56.5
        assert_eq!(ys[5], 1.0 * 0.5); // 0.5
        assert_eq!(ys[21], -10.0 * 0.5); // -5.0
                                         // Every untouched lane is codebook[0] * d (both nibbles zero -> -127).
        assert_eq!(ys[1], -127.0 * 0.5);
    }

    /// Encode a block whose values land exactly on codebook entries at `d = 1` (amax pinned to
    /// 127), assert the exact bytes produced, then that dequant recovers the inputs bit-for-bit.
    #[test]
    fn exact_bytes_and_roundtrip() {
        let mut xs = vec![0f32; QK4_NL];
        // Low nibbles come from positions 0..16, high nibbles from 16..32.
        xs[0] = 113.0; // idx 15
        xs[1] = 1.0; // idx 8
        xs[16] = -127.0; // idx 0  (pins amax = 127 -> d = 1.0)
        xs[17] = -10.0; // idx 7

        let mut blk = [BlockIq4Nl::zeros()];
        BlockIq4Nl::from_float(&xs, &mut blk);

        assert_eq!(blk[0].d.to_f32(), 1.0);
        assert_eq!(blk[0].qs[0], 15); // low idx 15, high idx 0
        assert_eq!(blk[0].qs[1], 8 | (7 << 4));
        // Positions 2..16 are zero inputs -> nearest codebook index to 0.0 is idx 8 (value 1),
        // in both nibbles.
        for (j, &byte) in blk[0].qs.iter().enumerate().take(16).skip(2) {
            assert_eq!(byte, 8 | (8 << 4), "qs[{j}]");
        }

        let mut ys = vec![0f32; QK4_NL];
        BlockIq4Nl::to_float(&blk, &mut ys);
        assert_eq!(ys[0], 113.0);
        assert_eq!(ys[1], 1.0);
        assert_eq!(ys[16], -127.0);
        assert_eq!(ys[17], -10.0);
    }

    /// Ties in `best_index_iq4nl` resolve to the lower index (ascending scan, strictly-smaller
    /// error). At `d = 1`, `7.0` is equidistant from idx 8 (value 1) and idx 9 (value 13) ⇒ idx 8.
    #[test]
    fn quant_tie_breaks_low() {
        assert_eq!(best_index_iq4nl(7.0, 1.0), 8);
    }

    /// `vec_dot` against Q8_0 activations equals the exact integer-table dot scaled by the two
    /// per-block scales — verified against a from-scratch f32 reference on the dequantized
    /// operands.
    #[test]
    fn vec_dot_matches_dequant_reference() {
        let mut wq = vec![0f32; QK4_NL];
        let mut aq = vec![0f32; QK4_NL];
        for i in 0..QK4_NL {
            wq[i] = IQ4NL_KVALUES[i % 16] as f32; // exactly representable at d = 1
            aq[i] = ((i as f32) - 16.0) * 0.03;
        }
        let mut wblk = [BlockIq4Nl::zeros()];
        BlockIq4Nl::from_float(&wq, &mut wblk);
        let mut ablk = [BlockQ8_0::zeros()];
        BlockQ8_0::from_float(&aq, &mut ablk);

        let got = BlockIq4Nl::vec_dot(QK4_NL, &wblk, &ablk);

        let mut wdq = vec![0f32; QK4_NL];
        let mut adq = vec![0f32; QK4_NL];
        BlockIq4Nl::to_float(&wblk, &mut wdq);
        BlockQ8_0::to_float(&ablk, &mut adq);
        let want: f32 = wdq.iter().zip(adq.iter()).map(|(a, b)| a * b).sum();
        assert!((got - want).abs() < 1e-3, "got {got} want {want}");
    }
}
