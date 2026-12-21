//! Reverse attention against the CPU reference (`sig_v2::dot::reverse_logit`):
//! the turns staged by the call, each key's largest logit and exp-sums read
//! from the staged pages.

#[cfg(test)]
mod tests {
    use super::super::tests_arena::tests::gallery_pool;
    use super::super::{GalleryArena, LockTurn, ReverseStage, TurnSigs};
    use crate::card_alone::cuda_alone;
    use crate::persistence::content_hash::turn_stream_id;
    use crate::provenance::sig_v2::capture::sign_token;
    use crate::provenance::sig_v2::dot::reverse_logit;
    use crate::provenance::sig_v2::models::qwen4exp;
    use crate::provenance::sig_v2::{live_rows, ProbeRows, SigParams, SigRecord, SIG_LAYERS};

    /// A value in multiples of ⅛ from −8 to 8, from a hash.
    fn value(a: usize, b: usize, c: usize) -> f32 {
        let mut x = (a * 1_000_003 + b * 7_919 + c * 104_729) as u64;
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        ((x % 129) as f32 - 64.0) / 8.0
    }

    fn q_of(s: usize) -> [Vec<f32>; 3] {
        [0, 1, 2].map(|l| (0..512).map(|d| value(s, l, d)).collect())
    }

    /// `n` records from seeds `seed ..`, each a token's Q at the three layers.
    fn records(params: &SigParams, seed: usize, n: usize) -> Vec<SigRecord> {
        (seed..seed + n)
            .map(|s| {
                let q = q_of(s);
                sign_token(params, [&q[0], &q[1], &q[2]], s as u32)
            })
            .collect()
    }

    /// **The reverse passes over staged turns are the reference's.** Nine
    /// keys (live rows, as a question's K is read) against three turns of 40,
    /// 70 and 5 tokens: every (key, layer, turn, head)'s largest logit is the
    /// reference's to the bit, and its exp-sum at ×1 and ×4 the reference's to
    /// 10⁻⁴. The gallery holds none of them after; a second call stages them
    /// again and reads the same maxima, and the same exp-sums to rounding:
    /// they are float atomics, added in whatever order the threads reach them.
    #[test]
    fn reverse_passes_over_staged_turns_are_the_references() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let turns = [
            records(&params, 80_000, 40),
            records(&params, 81_000, 70),
            records(&params, 82_000, 5),
        ];
        let keys: Vec<ProbeRows> = (0..9)
            .map(|s| {
                let k = q_of(90_000 + s);
                live_rows(&params, [&k[0], &k[1], &k[2]])
            })
            .collect();
        let pool: Vec<LockTurn<'_>> = turns
            .iter()
            .enumerate()
            .map(|(i, t)| LockTurn {
                sid: turn_stream_id(11, i as u32),
                fingerprint: 300 + i as u64,
                sigs: TurnSigs::from(t),
            })
            .collect();
        let temps = [1.0f32, 4.0];
        // Laid once, as a caller on another thread lays them, and read twice.
        let stage = ReverseStage::lay(&pool);
        let first = arena.reverse_scan(&pool, &keys, &temps, &stage).unwrap();
        assert_eq!(first.uploaded_turns, 3, "every turn is staged");
        assert_eq!(first.tokens, 115);
        assert_eq!(arena.resident_turns(), 0, "the gallery holds none of them");
        let again = arena.reverse_scan(&pool, &keys, &temps, &stage).unwrap();
        assert!(
            arena
                .reverse_scan(&pool[..2], &keys, &temps, &stage)
                .is_err(),
            "pages laid for three turns are refused for two"
        );
        assert_eq!(again.uploaded_turns, 3, "staged again, for these passes");
        assert_eq!(again.max, first.max, "the maxima are exact");
        // The exp-sums follow the atomics' order, so agree to rounding.
        for (a, b) in again.sums.iter().zip(&first.sums) {
            assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "{a} against {b}");
        }

        let heads = 2;
        let width = keys.len() * SIG_LAYERS * turns.len() * heads;
        for (j, key) in keys.iter().enumerate() {
            for l in 0..SIG_LAYERS {
                for (c, turn) in turns.iter().enumerate() {
                    for h in 0..heads {
                        let at = ((j * SIG_LAYERS + l) * turns.len() + c) * heads + h;
                        let ys: Vec<f32> = turn
                            .iter()
                            .map(|r| reverse_logit(&params, r, key, l, h))
                            .collect();
                        let m = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        assert_eq!(first.max[at], m, "key {j} layer {l} turn {c} head {h}");
                        for (k, &t) in temps.iter().enumerate() {
                            let want: f64 = ys.iter().map(|&y| ((t * (y - m)) as f64).exp()).sum();
                            let got = first.sums[k * width + at] as f64;
                            assert!(
                                (got - want).abs() <= 1e-4 * want.max(1.0),
                                "key {j} layer {l} turn {c} head {h} ×{t}: {got} against {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}
