//! Phase 3 over the arena's own K pages against the CPU reference: each pair's
//! largest logit and exp-sums from the Q2_K blocks decoded on the host
//! (`three_phase::kstrip::dequant_block`) and dotted with the queries.

#[cfg(test)]
mod tests {
    use super::super::tests_arena::tests::gallery_pool;
    use super::super::{GalleryArena, LockTurn, TurnSigs, FORWARD_TEMP_VALUES};
    use crate::card_alone::cuda_alone;
    use crate::persistence::content_hash::turn_stream_id;
    use crate::persistence::streams::StreamId;
    use crate::provenance::sig_v2::capture::sign_token;
    use crate::provenance::sig_v2::models::qwen4exp;
    use crate::provenance::sig_v2::{SigParams, SigRecord, SIG_BYTES};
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

    /// **Phase 3 over the resident turns' K pages is the reference's.** Three
    /// turns of 40, 1,100 (two segments of 32 pages and one more) and 7
    /// tokens; two questions of 20 and 3 rows; four pairs. Every pair's
    /// largest logit, and its log-sum-exp `m + ln(Σ) / T` at ×1 to ×16, match
    /// the host's within what rounding the query to half precision can move a
    /// logit, `2⁻¹¹ Σ |q| |k|` scaled (logits here reach ±40, the bound a few
    /// 10⁻³). A second call finds the K pages written and reads the same.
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
        assert_eq!(first.k_written, 3, "every turn's K pages go up");
        assert_eq!(first.segments, 1 + 2 + 2 + 1);
        let again = arena
            .forward_scan(&pool, &strip_refs, &queries, &q_rows, &pairs)
            .unwrap();
        assert_eq!(again.k_written, 0, "the K pages are found written");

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

    /// **Compaction moves K pages without changing what phase 3 reads.** 51
    /// turns of 64 pages, each its own keys: their K pages fill one arena
    /// (3,120 pages of 5,376 B in 16 MiB) and spill into a second. Four turns
    /// dropped leave holes the spilled pages fit, so the pass moves K pages; a
    /// survivor's K page addresses change, and every survivor's answer is the
    /// one it gave before, bit for bit, with no K page written again.
    #[test]
    fn compaction_moves_k_pages_without_changing_them() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let (n_turns, tokens) = (51usize, 64 * 32);
        let sigs: Vec<Vec<SigRecord>> = (0..n_turns)
            .map(|t| {
                (0..tokens)
                    .map(|k| {
                        let mut r = [0u8; SIG_BYTES];
                        r[..8].copy_from_slice(&((t << 32) as u64 + k as u64).to_le_bytes());
                        SigRecord(r)
                    })
                    .collect()
            })
            .collect();
        let strips: Vec<Vec<u8>> = (0..n_turns)
            .map(|t| {
                let keys: Vec<f32> = (0..2 * tokens * K_DIM).map(|j| value(t + 200, j)).collect();
                kstrip(&keys, tokens, 2).unwrap()
            })
            .collect();
        fn pool_of<'a>(sigs: &'a [Vec<SigRecord>], turns: &[usize]) -> Vec<LockTurn<'a>> {
            turns
                .iter()
                .map(|&t| LockTurn {
                    sid: turn_stream_id(17, t as u32),
                    fingerprint: 900 + t as u64,
                    sigs: TurnSigs::from(&sigs[t]),
                })
                .collect()
        }
        let queries: Vec<f32> = (0..3 * 2 * K_DIM).map(|j| value(7, j)).collect();
        let all: Vec<usize> = (0..n_turns).collect();
        let strip_refs: Vec<&[u8]> = strips.iter().map(Vec::as_slice).collect();
        let pairs: Vec<(usize, usize)> = all.iter().map(|&t| (0, t)).collect();
        let before = arena
            .forward_scan(&pool_of(&sigs, &all), &strip_refs, &queries, &[3], &pairs)
            .unwrap();
        assert_eq!(before.k_written, n_turns);
        let k_addrs = |t: usize| -> Vec<u64> {
            let res = arena.residency.lock().unwrap();
            res[&turn_stream_id(17, t as u32)]
                .k_run
                .as_ref()
                .unwrap()
                .addrs()
        };
        let survivors: Vec<usize> = (4..n_turns).collect();
        let addrs_before: Vec<Vec<u64>> = survivors.iter().map(|&t| k_addrs(t)).collect();
        let dropped: Vec<StreamId> = (0..4).map(|t| turn_stream_id(17, t as u32)).collect();
        arena.drop_turns(&dropped);

        let report = arena.compact(0).unwrap();
        assert!(report.moved > 0, "{report:?}");
        let addrs_after: Vec<Vec<u64>> = survivors.iter().map(|&t| k_addrs(t)).collect();
        assert_ne!(addrs_after, addrs_before, "some K page moved");

        let refs: Vec<&[u8]> = survivors.iter().map(|&t| strip_refs[t]).collect();
        let pairs: Vec<(usize, usize)> = (0..survivors.len()).map(|i| (0, i)).collect();
        let after = arena
            .forward_scan(&pool_of(&sigs, &survivors), &refs, &queries, &[3], &pairs)
            .unwrap();
        assert_eq!(after.k_written, 0, "the K pages moved, not rewritten");
        for (i, &t) in survivors.iter().enumerate() {
            assert_eq!(after.pairs[i], before.pairs[t], "turn {t}");
        }
    }
}
