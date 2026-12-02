//! One token's signature from its Q at the three signed layers — the CPU
//! reference of the capture kernel (`docs/provenance_signature_v2.md` §3).
//!
//! Each layer's Q is `[head][dim]`, `n_kv_head × head_dim` values in the
//! kernels' dim order, un-rotated, as the R16 capture holds it. The record
//! stores each head's dims at their places in the model's order.

use super::params::{SigParams, SIG_LAYERS};
use super::record::{SigRecord, HEAD_SIGN_BYTES, LEVELS_AT, SIGNS_AT};
use super::scale::encode_scale;

/// Root mean square of `v`; 0 when empty.
fn rms(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
}

/// The signature of a token whose Q at the signed layers is `q`, taken at
/// token id `token`.
pub fn sign_token(params: &SigParams, q: [&[f32]; SIG_LAYERS], token: u32) -> SigRecord {
    let (hd, nh) = (params.head_dim, params.n_kv_head);
    let mut r = SigRecord::default();

    // Scales: G over every value, each head's RMS relative to it.
    let all: Vec<f32> = q.iter().flat_map(|l| l.iter().copied()).collect();
    let g = rms(&all);
    r.0[0] = encode_scale(g);
    for (l, layer) in q.iter().enumerate() {
        for h in 0..nh {
            let s = rms(&layer[h * hd..(h + 1) * hd]);
            r.0[1 + nh * l + h] = encode_scale(if g > 0.0 { s / g } else { 0.0 });
        }
    }
    r.0[8..12].copy_from_slice(&token.to_le_bytes());

    let layout = params.layout;
    let groups = layout.pairs + layout.singles + layout.fours;
    for (l, layer) in q.iter().enumerate() {
        let order = &params.order[l];
        // Levels: a group's mean |q| over both heads against the layer's.
        let mean = layer.iter().map(|x| x.abs()).sum::<f32>() / layer.len().max(1) as f32;
        let mut sum = vec![0.0f32; groups];
        for h in 0..nh {
            for (p, &d) in order.iter().enumerate() {
                sum[layout.group_of(p)] += layer[h * hd + d as usize].abs();
            }
        }
        for (gi, s) in sum.iter().enumerate() {
            let n = (nh * layout.group_size(gi)) as f32;
            if s / n >= params.tau * mean {
                r.0[LEVELS_AT + 16 * l + gi / 8] |= 1 << (gi % 8);
            }
        }
        // Signs, each dim at its place.
        for h in 0..nh {
            let base = SIGNS_AT + 64 * l + HEAD_SIGN_BYTES * h;
            for (p, &d) in order.iter().enumerate() {
                if layer[h * hd + d as usize] >= 0.0 {
                    r.0[base + p / 8] |= 1 << (p % 8);
                }
            }
        }
    }
    r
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
        // four's place) and place 200 holds dim 70 (a single's).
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
}
