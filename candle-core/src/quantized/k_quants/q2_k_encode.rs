//! What a Q2_K block's encoder searches for: each 16-value group's scale and
//! minimum, and each value's 2-bit code.
//!
//! Both run in AVX2 where the CPU has it (`quantized::avx_q2k`) and in the
//! portable loops elsewhere, and answer the same bits either way.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::{avx::available, avx_q2k};
use super::*;

/// Values a group: one scale and one minimum.
const GROUP: usize = 16;
/// Groups a block.
const GROUPS: usize = QK_K / GROUP;
/// The largest code.
const TOP: i32 = 3;
/// Rounds of least squares a group's scale gets at most.
const ROUNDS: usize = 5;

/// Each group's scale and negated minimum.
pub(super) fn scales_and_mins(x: &[f32]) -> ([f32; GROUPS], [f32; GROUPS]) {
    let (mut scales, mut mins) = ([0f32; GROUPS], [0f32; GROUPS]);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        for (h, half) in x.as_chunks::<{ QK_K / 2 }>().0.iter().enumerate() {
            // SAFETY: the CPU reported AVX2.
            let (s, m) = unsafe { avx_q2k::scales_and_mins(TOP, ROUNDS, half) };
            scales[h * GROUPS / 2..][..GROUPS / 2].copy_from_slice(&s);
            mins[h * GROUPS / 2..][..GROUPS / 2].copy_from_slice(&m);
        }
        return (scales, mins);
    }
    for (j, group) in x.chunks(GROUP).enumerate() {
        (scales[j], mins[j]) = make_qkx1_quants(TOP, ROUNDS, group);
    }
    (scales, mins)
}

/// The code of every value, `scales` the block's packed scale bytes; a group
/// of scale 0 is all zeros.
pub(super) fn codes(x: &[f32], scales: &[u8; GROUPS], d: f32, dmin: f32) -> [u8; QK_K] {
    let mut out = [0u8; QK_K];
    for ((group, codes), &s) in x
        .as_chunks::<GROUP>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GROUP>().0)
        .zip(scales)
    {
        let d = d * (s & 0xF) as f32;
        if d == 0.0 {
            continue;
        }
        let dm = dmin * (s >> 4) as f32;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if available() {
            // SAFETY: the CPU reported AVX2.
            unsafe { avx_q2k::group_codes(group, d, dm, codes) };
            continue;
        }
        portable_codes(group, d, dm, codes);
    }
    out
}

/// One group's codes, a value at a time.
fn portable_codes(group: &[f32; GROUP], d: f32, dm: f32, codes: &mut [u8; GROUP]) {
    for (&v, code) in group.iter().zip(codes) {
        *code = nearest_int((v + dm) / d).clamp(0, TOP) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Groups of every shape the search meets: a spread at several sizes, all
    /// above or all below zero, one value repeated, zeros of both signs, one
    /// value far out, and values on the halves the rounding decides.
    fn block(seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        (0..GROUPS)
            .flat_map(|g| {
                let kind = (g as u64 + seed) % 8;
                (0..GROUP)
                    .map(|i| {
                        let r = next();
                        match kind {
                            0 => r,
                            1 => r * 1e-6,
                            2 => r * 1e6,
                            3 => 5.0 + r,
                            4 => -5.0 + r,
                            5 => 0.25,
                            6 => [0.0, -0.0, 0.5, 1.0, 1.5, 2.5, 3.0, -0.5][i % 8],
                            _ => r * if i == 7 { 1000.0 } else { 0.01 },
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// **The searches answer the portable loops' bits**: over 4,096 blocks,
    /// every group's scale, minimum and codes.
    #[test]
    fn the_searches_answer_the_portable_loops_bits() {
        for seed in 0..4096 {
            let x = block(seed);
            let (scales, mins) = scales_and_mins(&x);
            for (j, group) in x.as_chunks::<GROUP>().0.iter().enumerate() {
                let (s, m) = make_qkx1_quants(TOP, ROUNDS, group);
                // A minimum of zero is zero whichever its sign.
                assert_eq!(
                    (scales[j].to_bits(), (mins[j] + 0.0).to_bits()),
                    (s.to_bits(), (m + 0.0).to_bits()),
                    "block {seed} group {j}: {group:?}"
                );
                if s == 0.0 {
                    continue;
                }
                let mut want = [0u8; GROUP];
                portable_codes(group, s, m, &mut want);
                let packed = [1u8 | 1 << 4; GROUPS];
                let got = codes(&x, &packed, s, m);
                assert_eq!(got[j * GROUP..][..GROUP], want, "block {seed} group {j}");
            }
        }
    }

    /// **A block's bytes are what they were**: 16 values of each group a ramp
    /// from `-j` up by a half, encoded; the scale bytes, the first codes and
    /// the two halves.
    #[test]
    fn a_ramp_encodes_to_its_bytes() {
        let x: Vec<f32> = (0..QK_K)
            .map(|i| (i % GROUP) as f32 * 0.5 - (i / GROUP) as f32)
            .collect();
        let mut got = [BlockQ2_K::zeros()];
        BlockQ2_K::from_float(&x, &mut got);
        // The portable search, assembled by hand.
        let found: Vec<(f32, f32)> = x
            .chunks(GROUP)
            .map(|g| make_qkx1_quants(TOP, ROUNDS, g))
            .collect();
        let top_scale = found.iter().map(|f| f.0).fold(0.0, f32::max);
        let top_min = found.iter().map(|f| f.1).fold(0.0, f32::max);
        let d = f16::from_f32(top_scale / 15.0);
        let dmin = f16::from_f32(top_min / 15.0);
        let scales: Vec<u8> = found
            .iter()
            .map(|(s, m)| {
                nearest_int(15.0 / top_scale * s) as u8
                    | (nearest_int(15.0 / top_min * m) as u8) << 4
            })
            .collect();
        assert_eq!(got[0].scales.to_vec(), scales);
        assert_eq!((got[0].d, got[0].dmin), (d, dmin));
        let mut l = [[0u8; GROUP]; GROUPS];
        for (j, codes) in l.iter_mut().enumerate() {
            let group: &[f32; GROUP] = x[j * GROUP..][..GROUP].try_into().unwrap();
            let step = d.to_f32() * (scales[j] & 0xF) as f32;
            let low = dmin.to_f32() * (scales[j] >> 4) as f32;
            portable_codes(group, step, low, codes);
        }
        let l = l.concat();
        let qs: Vec<u8> = (0..QK_K / 4)
            .map(|b| {
                let at = b / 32 * 128 + b % 32;
                (0..4).fold(0, |byte, k| byte | l[at + 32 * k] << (2 * k))
            })
            .collect();
        assert_eq!(got[0].qs.to_vec(), qs);
    }
}
