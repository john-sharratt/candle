//! Phase 3 over K pages staged for the launch against the CPU reference: each
//! pair's largest logit and exp-sums from the Q2_K blocks decoded on the host
//! (`three_phase::kstrip::dequant_block`) and dotted with the queries.

#[cfg(test)]
mod tests {
    use super::super::tests_arena::tests::gallery_pool;
    use super::super::{GalleryArena, LockTurn, TurnSigs, FORWARD_TEMP_VALUES};
    use crate::card_alone::cuda_alone;
    use crate::persistence::content_hash::turn_stream_id;
    use crate::provenance::sig_v2::capture::sign_token;
    use crate::provenance::sig_v2::models::qwen4exp;
    use crate::provenance::sig_v2::{SigParams, SigRecord};
    use crate::provenance::three_phase::kstrip::{dequant_block, kstrip, K_BLOCK, K_DIM};

    /// A value in about ±4 from a hash.
    fn value(a: usize, b: usize) -> f32 {
        let mut x = (a * 1_000_003 + b * 7_919) as u64;
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        ((x % 2001) as f32 - 1000.0) / 250.0
    }

    fn records(params: &SigParams, seed: usize, n: usize) -> Vec<SigRecord> {
        (seed..seed + n)
            .map(|s| {
                let q = [0, 1, 2].map(|l| {
                    (0..512)
                        .map(|d| value(s, l * 512 + d))
                        .collect::<Vec<f32>>()
                });
                sign_token(params, [&q[0], &q[1], &q[2]], s as u32)
            })
            .collect()
    }

    /// **Phase 3 over staged K pages is the reference's.** Three turns of 40,
    /// 1,100 (two segments of 32 pages and one more) and 7 tokens; two
    /// questions of 20 and 3 rows; four pairs. Every pair's largest logit, and
    /// its log-sum-exp `m + ln(Σ) / T` at ×1 to ×16, match the host's within
    /// what rounding the query to half precision can move a logit,
    /// `2⁻¹¹ Σ |q| |k|` scaled (logits here reach ±40, the bound a few 10⁻³).
    /// The gallery holds nothing after it; a second call stages the K pages
    /// again and reads the same.
    #[test]
    fn phase_three_over_k_pages_is_the_references() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let lens = [40usize, 1_100, 7];
        let sigs: Vec<Vec<SigRecord>> = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| records(&params, 10_000 * (i + 1), n))
            .collect();
        // Each turn's K, `[head][token][256]`, and its K pages.
        let keys: Vec<Vec<f32>> = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| (0..2 * n * K_DIM).map(|j| value(i + 50, j)).collect())
            .collect();
        let strips: Vec<Vec<u8>> = keys
            .iter()
            .zip(&lens)
            .map(|(k, &n)| kstrip(k, n, 2).unwrap())
            .collect();
        let pool: Vec<LockTurn<'_>> = sigs
            .iter()
            .enumerate()
            .map(|(i, s)| LockTurn {
                sid: turn_stream_id(13, i as u32),
                fingerprint: 500 + i as u64,
                sigs: TurnSigs::from(s),
            })
            .collect();
        let q_rows = [20usize, 3];
        let queries: Vec<f32> = (0..q_rows.iter().sum::<usize>() * 2 * K_DIM)
            .map(|j| value(99, j))
            .collect();
        let pairs = [(0usize, 0usize), (0, 1), (1, 1), (1, 2)];
        let strip_refs: Vec<&[u8]> = strips.iter().map(Vec::as_slice).collect();
        let first = arena
            .forward_scan(&pool, &strip_refs, &queries, &q_rows, &pairs)
            .unwrap();
        assert_eq!(first.k_written, 3, "every turn's K pages are staged");
        assert_eq!(first.segments, 1 + 2 + 2 + 1);
        assert_eq!(
            arena.resident_turns(),
            0,
            "the gallery holds nothing for it"
        );
        let again = arena
            .forward_scan(&pool, &strip_refs, &queries, &q_rows, &pairs)
            .unwrap();
        assert_eq!(again.k_written, 3, "staged again, for this launch");

        let scale = 1.0 / 16.0;
        let row0 = [0usize, 20];
        for (pi, &(q, t)) in pairs.iter().enumerate() {
            let got = &first.pairs[pi];
            let n = q_rows[q];
            for h in 0..2 {
                // The turn's keys as the pages hold them.
                let ks: Vec<[f32; K_DIM]> = (0..lens[t])
                    .map(|tok| {
                        let (p, s) = (tok / 32, tok % 32);
                        let at = p * 5_376 + (h * 32 + s) * K_BLOCK;
                        dequant_block(&strips[t][at..at + K_BLOCK])
                    })
                    .collect();
                for r in 0..n {
                    let qv = &queries[((row0[q] + r) * 2 + h) * K_DIM..][..K_DIM];
                    let xs: Vec<f32> = ks
                        .iter()
                        .map(|k| k.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * scale)
                        .collect();
                    // The query's rounding to half moves a logit by at most
                    // 2⁻¹¹ Σ |q| |k| (scaled); the f32 sums add 10⁻⁴ more.
                    let bound = ks
                        .iter()
                        .map(|k| k.iter().zip(qv).map(|(a, b)| (a * b).abs()).sum::<f32>())
                        .fold(0f32, f32::max)
                        * scale
                        / 2048.0
                        + 1e-4;
                    let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let cell = h * n + r;
                    assert!(
                        (got.max[cell] - m).abs() <= bound,
                        "pair {pi} head {h} row {r}: max {} against {m}",
                        got.max[cell]
                    );
                    for (k, &temp) in FORWARD_TEMP_VALUES.iter().enumerate() {
                        let want: f64 = xs.iter().map(|&x| ((temp * (x - m)) as f64).exp()).sum();
                        let have = got.sums[k * 2 * n + cell] as f64;
                        let want_lse = m as f64 + want.ln() / temp as f64;
                        let have_lse = got.max[cell] as f64 + have.ln() / temp as f64;
                        assert!(
                            (have_lse - want_lse).abs() <= bound as f64,
                            "pair {pi} head {h} row {r} ×{temp}: {have_lse} against {want_lse}"
                        );
                    }
                }
            }
        }
        assert_eq!(again.pairs, first.pairs);
    }

    /// **A turn of no tokens attends nothing and fails nothing**: beside a turn
    /// of 40 tokens it answers an empty max and zero sums, writes no K pages,
    /// and the other pair is read as ever; alone it launches nothing.
    #[test]
    fn an_empty_turn_attends_nothing() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let sigs = records(&params, 70_000, 40);
        let keys: Vec<f32> = (0..2 * 40 * K_DIM).map(|j| value(3, j)).collect();
        let strip = kstrip(&keys, 40, 2).unwrap();
        let none: Vec<SigRecord> = Vec::new();
        let pool = [
            LockTurn {
                sid: turn_stream_id(19, 0),
                fingerprint: 1,
                sigs: TurnSigs::from(&sigs),
            },
            LockTurn {
                sid: turn_stream_id(19, 1),
                fingerprint: 2,
                sigs: TurnSigs::from(&none),
            },
        ];
        let queries: Vec<f32> = (0..2 * 2 * K_DIM).map(|j| value(5, j)).collect();
        let both = arena
            .forward_scan(
                &pool,
                &[strip.as_slice(), &[]],
                &queries,
                &[2],
                &[(0, 0), (0, 1)],
            )
            .unwrap();
        assert_eq!(both.k_written, 1);
        assert!(both.pairs[0].max.iter().all(|m| m.is_finite()));
        assert_eq!(both.pairs[1].max, vec![f32::NEG_INFINITY; 4]);
        assert_eq!(both.pairs[1].sums, vec![0.0; 5 * 4]);
        let alone = arena
            .forward_scan(&pool[1..], &[&[]], &queries, &[2], &[(0, 0)])
            .unwrap();
        assert_eq!((alone.segments, alone.k_written), (0, 0));
        assert_eq!(alone.pairs[0], both.pairs[1]);
    }

    /// **Only the turns a pair reads are staged, and each pair reads as it
    /// would among all of them.** Three turns of 40, 300 and 70 tokens; pairs
    /// read the first and the last. Two turns' K pages are staged, and each
    /// pair's answer is the one the same pair gets when every turn is read.
    #[test]
    fn only_the_turns_a_pair_reads_are_staged() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let lens = [40usize, 300, 70];
        let sigs: Vec<Vec<SigRecord>> = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| records(&params, 20_000 * (i + 1), n))
            .collect();
        let strips: Vec<Vec<u8>> = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let keys: Vec<f32> = (0..2 * n * K_DIM).map(|j| value(i + 300, j)).collect();
                kstrip(&keys, n, 2).unwrap()
            })
            .collect();
        let pool: Vec<LockTurn<'_>> = sigs
            .iter()
            .enumerate()
            .map(|(i, s)| LockTurn {
                sid: turn_stream_id(17, i as u32),
                fingerprint: 900 + i as u64,
                sigs: TurnSigs::from(s),
            })
            .collect();
        let strip_refs: Vec<&[u8]> = strips.iter().map(Vec::as_slice).collect();
        let queries: Vec<f32> = (0..3 * 2 * K_DIM).map(|j| value(7, j)).collect();
        let some = arena
            .forward_scan(&pool, &strip_refs, &queries, &[3], &[(0, 0), (0, 2)])
            .unwrap();
        assert_eq!(some.k_written, 2, "the middle turn is not staged");
        let every = arena
            .forward_scan(
                &pool,
                &strip_refs,
                &queries,
                &[3],
                &[(0, 0), (0, 1), (0, 2)],
            )
            .unwrap();
        assert_eq!(some.pairs[0], every.pairs[0]);
        assert_eq!(some.pairs[1], every.pairs[2]);
    }
}
