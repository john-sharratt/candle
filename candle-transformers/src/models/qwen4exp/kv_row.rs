//! Which KV threshold row an engine runs under, by its release and its experts'
//! format.
//!
//! A row is placed just inside one checkpoint's C10 edge, so each release has
//! its own ([`Release`]). Within Flash-Next the rows are also calibrated per
//! expert format (`docs/qwen38_flash_next.md`, Phase 6): narrower experts leave
//! the model less margin for K/V error, so the edge moves with them.

use super::release::Release;
use candle::quantized::GgmlDType;
use candle_nn::kv_cache::{
    KvErrorThresholdFactors, QWEN4EXP_KV_FACTORS, QWEN4EXP_Q2KO_KV_FACTORS, QWEN4_35B_KV_FACTORS,
};

/// The threshold row for `release` with experts stored as `format`.
///
/// Flash-Next at `Q3_KO` — the floor rung, every card under 64 GiB — runs the
/// narrow row, which was measured on `Q2_KO` experts when that was the 16 and
/// 24 GiB cards' rung. Narrower experts have less margin, so a row placed
/// against `Q2_KO`'s edge costs `Q3_KO` some ratio and cannot cost it validity;
/// `Q2_KO` keeps it too. Every wider format runs the row derived on `Q4_KO`.
///
/// Qwen4-35B is published at one quantization, whose 4-bit experts take
/// `Q4_KO` in Performance and `Q5_KO` in Precision; its row is placed against
/// the narrower twin's edge, so it holds on every card.
pub fn kv_factors_for(release: Release, format: GgmlDType) -> KvErrorThresholdFactors {
    match (release, format) {
        (Release::Qwen4_35B, _) => QWEN4_35B_KV_FACTORS,
        (Release::FlashNext, GgmlDType::Q2_KO | GgmlDType::Q3_KO) => QWEN4EXP_Q2KO_KV_FACTORS,
        (Release::FlashNext, _) => QWEN4EXP_KV_FACTORS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(f: KvErrorThresholdFactors) -> [f32; 4] {
        [f.k_hi, f.k_low, f.v_hi, f.v_low]
    }

    #[test]
    fn each_flash_next_format_takes_its_row() {
        for f in [GgmlDType::Q2_KO, GgmlDType::Q3_KO] {
            assert_eq!(
                row(kv_factors_for(Release::FlashNext, f)),
                row(QWEN4EXP_Q2KO_KV_FACTORS),
                "{f:?}"
            );
        }
        for f in [GgmlDType::Q4_KO, GgmlDType::Q8_0] {
            assert_eq!(
                row(kv_factors_for(Release::FlashNext, f)),
                row(QWEN4EXP_KV_FACTORS),
                "{f:?}"
            );
        }
    }

    /// Qwen4-35B runs its own row at either twin of its experts — never
    /// Flash-Next's, whichever format the card picks.
    #[test]
    fn qwen4_35b_takes_its_own_row_at_every_format() {
        for f in [GgmlDType::Q4_KO, GgmlDType::Q5_KO] {
            assert_eq!(
                row(kv_factors_for(Release::Qwen4_35B, f)),
                row(QWEN4_35B_KV_FACTORS),
                "{f:?}"
            );
        }
    }

    /// The narrow rung's row is never looser than the wide one on any axis —
    /// narrower experts have less margin, not more.
    #[test]
    fn the_narrow_row_is_no_looser() {
        let (narrow, wide) = (row(QWEN4EXP_Q2KO_KV_FACTORS), row(QWEN4EXP_KV_FACTORS));
        for (n, w) in narrow.iter().zip(wide) {
            assert!(*n <= w, "{narrow:?} is looser than {wide:?}");
        }
    }
}
