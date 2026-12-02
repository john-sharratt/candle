//! One token's signature from its Q at the three signed layers — the CPU
//! reference of the capture kernel (`docs/provenance_signature_v2.md` §3,
//! `docs/provenance_selection_v2.md` §9.1).
//!
//! Capture runs in two steps, as the device does:
//! 1. **A layer part** ([`layer_part`]), from one layer's Q: the signs at their
//!    places, the level bits, and each head's RMS. The kernel writes one per
//!    token of every (block, signed layer) it reads, and the gap writes the
//!    same for a block before it converts it.
//! 2. **The record** ([`assemble`]), from the three layers' parts and the
//!    token id: the token scale and the head scales.
//!
//! Each layer's Q is `[head][dim]`, `n_kv_head × head_dim` values in the
//! kernels' dim order, un-rotated, as the R16 capture holds it.
//!
//! **The arithmetic is the kernel's, so the two agree bit for bit.**
//! - A level compares integer sums: each |q| is rounded to a multiple of
//!   2⁻¹² ([`fixed`]), and `τ` is held in quarters, so the order the device
//!   adds in cannot move a bit.
//! - A head's sum of squares is taken a palette band at a time, each band in
//!   dim order, and the bands added in order — the device's own order — with
//!   no fused multiply-add on either side.

use super::params::{SigParams, SIG_LAYERS};
use super::record::{SigRecord, HEAD_SIGN_BYTES, LEVELS_AT, SIGNS_AT};
use super::scale::encode_scale;

/// Palette bands a head is stored in (`candle_nn::kv_cache::N_PALETTE`).
pub const N_PALETTE: usize = 4;

/// Bytes of a layer part: 64 of signs, 16 of levels, two f32 RMS.
pub const PART_BYTES: usize = 88;

/// |q| as a fixed-point integer: `round(|q| · 2¹²)`, ties to even.
pub fn fixed(q: f32) -> u64 {
    (q.abs() * 4096.0).round_ties_even() as u64
}

/// One layer's part of a token's signature.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerPart {
    /// Each head's signs at their places: head `h`'s place `p` at byte
    /// `32·h + p / 8`, bit `p % 8`.
    pub signs: [u8; 64],
    /// The layer's level bits, group `g` at byte `g / 8`, bit `g % 8`.
    pub levels: [u8; 16],
    /// Each head's RMS.
    pub rms: [f32; 2],
}

impl LayerPart {
    /// The part's bytes, as the kernel writes them.
    pub fn to_bytes(&self) -> [u8; PART_BYTES] {
        let mut b = [0u8; PART_BYTES];
        b[..64].copy_from_slice(&self.signs);
        b[64..80].copy_from_slice(&self.levels);
        b[80..84].copy_from_slice(&self.rms[0].to_le_bytes());
        b[84..88].copy_from_slice(&self.rms[1].to_le_bytes());
        b
    }

    /// A part from its bytes.
    pub fn from_bytes(b: &[u8; PART_BYTES]) -> Self {
        let f = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().expect("4 bytes"));
        Self {
            signs: b[..64].try_into().expect("64 bytes"),
            levels: b[64..80].try_into().expect("16 bytes"),
            rms: [f(80), f(84)],
        }
    }
}

/// Layer `l`'s part, from its Q `q` (`[head][dim]`, kernel order).
pub fn layer_part(params: &SigParams, l: usize, q: &[f32]) -> LayerPart {
    let (hd, nh) = (params.head_dim, params.n_kv_head);
    let layout = params.layout;
    let order = &params.order[l];
    let groups = layout.pairs + layout.singles + layout.fours;
    let mut part = LayerPart {
        signs: [0; 64],
        levels: [0; 16],
        rms: [0.0; 2],
    };

    let layer_sum: u64 = q.iter().map(|&x| fixed(x)).sum();
    let mut group_sum = vec![0u64; groups];
    for h in 0..nh {
        for (p, &d) in order.iter().enumerate() {
            let x = q[h * hd + d as usize];
            group_sum[layout.group_of(p)] += fixed(x);
            if x >= 0.0 {
                part.signs[HEAD_SIGN_BYTES * h + p / 8] |= 1 << (p % 8);
            }
        }
    }
    let tau_q = (params.tau * 4.0).round() as u64;
    for (g, &s) in group_sum.iter().enumerate() {
        // mean_g ≥ τ · mean_layer, both over the two heads:
        // s / (nh · size) ≥ (τ_q / 4) · layer_sum / (nh · hd).
        if s * hd as u64 * 4 >= tau_q * layer_sum * layout.group_size(g) as u64 {
            part.levels[g / 8] |= 1 << (g % 8);
        }
    }

    let sub = hd / N_PALETTE;
    for (h, rms) in part.rms.iter_mut().enumerate().take(nh) {
        let mut total = 0.0f32;
        for band in 0..N_PALETTE {
            let mut s = 0.0f32;
            for d in band * sub..(band + 1) * sub {
                let x = q[h * hd + d];
                s += x * x;
            }
            total += s;
        }
        *rms = (total / hd as f32).sqrt();
    }
    part
}

/// A token's record from its three layers' parts, taken at token id `token`.
pub fn assemble(parts: &[LayerPart; SIG_LAYERS], token: u32) -> SigRecord {
    let mut r = SigRecord::default();
    let heads: Vec<f32> = parts.iter().flat_map(|p| p.rms).collect();
    let g = (heads.iter().map(|s| s * s).sum::<f32>() / heads.len() as f32).sqrt();
    r.0[0] = encode_scale(g);
    for (i, s) in heads.iter().enumerate() {
        r.0[1 + i] = encode_scale(if g > 0.0 { s / g } else { 0.0 });
    }
    r.0[8..12].copy_from_slice(&token.to_le_bytes());
    for (l, p) in parts.iter().enumerate() {
        r.0[LEVELS_AT + 16 * l..LEVELS_AT + 16 * (l + 1)].copy_from_slice(&p.levels);
        r.0[SIGNS_AT + 64 * l..SIGNS_AT + 64 * (l + 1)].copy_from_slice(&p.signs);
    }
    r
}

/// The signature of a token whose Q at the signed layers is `q`, taken at
/// token id `token`.
pub fn sign_token(params: &SigParams, q: [&[f32]; SIG_LAYERS], token: u32) -> SigRecord {
    let parts = [0, 1, 2].map(|l| layer_part(params, l, q[l]));
    assemble(&parts, token)
}

#[cfg(test)]
mod tests {
    use super::super::params::GroupLayout;
    use super::*;

    fn params(order: Vec<u16>) -> SigParams {
        SigParams {
            layers: [15, 43, 47],
            capture: [3, 10, 11],
            n_kv_head: 2,
            head_dim: 256,
            layout: GroupLayout::of(256, 32).unwrap(),
            order: [order.clone(), order.clone(), order],
            massive: [vec![], vec![], vec![]],
            tau: 1.5,
        }
    }

    /// **The scales**: layers of 1, 1 and 2 put G at √2, so each head of the
    /// first two layers sits half an octave below it and the third's half
    /// above; the token id lands in the header.
    #[test]
    fn the_scales_and_the_token() {
        let p = params((0..256).collect());
        let (one, two) = (vec![1.0f32; 512], vec![2.0f32; 512]);
        let r = sign_token(&p, [&one, &one, &two], 9_001);
        assert_eq!(
            &r.0[0..16],
            &[136, 120, 120, 120, 120, 136, 136, 0, 0x29, 0x23, 0, 0, 0, 0, 0, 0]
        );
        // Every value is positive, and none stands out: all signs set, no level.
        assert!(r.0[16..64].iter().all(|&b| b == 0));
        assert!(r.0[64..256].iter().all(|&b| b == 0xFF));
    }

    /// **Levels mark the groups past τ × the layer's mean |q|, signs the
    /// non-negative dims, each at its place in the order.**
    #[test]
    fn levels_and_signs_land_at_their_places() {
        // The order swaps kernel dims 70 and 200: place 70 holds dim 200 (a
        // single's place) and place 200 holds dim 70 (a four's).
        let mut order: Vec<u16> = (0..256).collect();
        order.swap(70, 200);
        let p = params(order);
        let mut l0 = vec![1.0f32; 512];
        // Kernel dim 200 of both heads at 4: place 70, single group 38. The
        // layer's mean is 518 / 512, so 1.5 × it is about 1.518 and only
        // that group clears it.
        l0[200] = 4.0;
        l0[256 + 200] = -4.0;
        // Kernel dim 3 of head 0 negative: place 3, a rotary pair's half.
        l0[3] = -1.0;
        let ones = vec![1.0f32; 512];
        let r = sign_token(&p, [&l0, &ones, &ones], 0);
        let levels: Vec<usize> = (0..128).filter(|&g| r.level(0, g)).collect();
        assert_eq!(levels, vec![38]);
        assert!((0..128).all(|g| !r.level(1, g) && !r.level(2, g)));
        assert!(!r.sign(0, 0, 3) && r.sign(0, 1, 3));
        assert!(r.sign(0, 0, 70) && !r.sign(0, 1, 70));
        assert_eq!(r.value(&p, 0, 0, 70), 2);
        assert_eq!(r.value(&p, 0, 1, 70), -2);
        assert_eq!(r.value(&p, 0, 0, 3), -1);
        // Place 200 holds kernel dim 70, an ordinary 1.
        assert_eq!(r.value(&p, 0, 0, 200), 1);
    }

    /// **A level sits exactly on its threshold when its integer sums say so**:
    /// a group at exactly 1.5 × the layer's mean is large.
    #[test]
    fn a_level_on_its_threshold_is_large() {
        let p = params((0..256).collect());
        // Layer: 510 dims at 1 and kernel dim 64 of both heads at x. The
        // single group 32 is large when x ≥ 1.5 · (510 + 2x) / 512, that is
        // x ≥ 3060 / 2036 ≈ 1.50295 — in 2⁻¹² steps, from 6157 / 4096 up.
        let at = |x: f32| {
            let mut q = vec![1.0f32; 512];
            q[64] = x;
            q[256 + 64] = x;
            layer_part(&p, 0, &q).levels[4] & 1 == 1
        };
        assert!(!at(1.5));
        assert!(!at(6156.0 / 4096.0));
        assert!(at(6157.0 / 4096.0));
    }

    /// **A part round-trips through its bytes**, and its RMS is each head's.
    #[test]
    fn a_part_round_trips() {
        let p = params((0..256).collect());
        let mut q = vec![2.0f32; 512];
        q[256..].iter_mut().for_each(|x| *x = 0.5);
        let part = layer_part(&p, 1, &q);
        assert_eq!(part.rms, [2.0, 0.5]);
        assert_eq!(LayerPart::from_bytes(&part.to_bytes()), part);
    }
}
