//! The signature's scale bytes: a positive magnitude as `log₂` in 1/16 octave,
//! offset by 128, one byte (`docs/provenance_signature_v2.md` §3).
//!
//! A byte `e` stands for `2^((e − 128) / 16)`: 0 is `2^-8`, 255 is just under
//! `2^8`, and a step is about 4.4%. A magnitude of zero, or one below the
//! range, encodes as 0; one above it as 255.

/// Steps per octave.
const STEPS: f32 = 16.0;

/// The byte for magnitude 1.
const ONE: f32 = 128.0;

/// `x`'s byte. Zero, negative and NaN encode as 0.
pub fn encode_scale(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let e = (STEPS * x.log2()).round() + ONE;
    e.clamp(0.0, 255.0) as u8
}

/// The magnitude a byte stands for.
pub fn decode_scale(e: u8) -> f32 {
    ((e as f32 - ONE) / STEPS).exp2()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Powers of two are exact**, and the ends saturate.
    #[test]
    fn powers_of_two_are_exact_and_the_ends_saturate() {
        assert_eq!(encode_scale(1.0), 128);
        assert_eq!(encode_scale(2.0), 144);
        assert_eq!(encode_scale(0.5), 112);
        assert_eq!(decode_scale(144), 2.0);
        assert_eq!(decode_scale(112), 0.5);
        assert_eq!(decode_scale(0), 2f32.powi(-8));
        assert_eq!(encode_scale(0.0), 0);
        assert_eq!(encode_scale(-3.0), 0);
        assert_eq!(encode_scale(f32::NAN), 0);
        assert_eq!(encode_scale(1e-9), 0);
        assert_eq!(encode_scale(1e9), 255);
    }

    /// **A value rounds to the nearest 1/16 octave**: √2 is 8 steps up.
    #[test]
    fn a_value_rounds_to_the_nearest_step() {
        assert_eq!(encode_scale(std::f32::consts::SQRT_2), 136);
        assert_eq!(encode_scale(1.02), 128);
        assert_eq!(encode_scale(1.03), 129);
    }
}
