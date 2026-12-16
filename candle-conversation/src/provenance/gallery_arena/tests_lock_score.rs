//! The phase-lock score over the arena's own pages against the CPU reference
//! (`sig_v2::lock_score`), exactly: the turns are made resident by the call,
//! the scores read from where the pages stand.

#[cfg(test)]
mod tests {
    use super::super::tests_arena::tests::gallery_pool;
    use super::super::{GalleryArena, Keep, LockScores, LockTurn, TurnSigs, LOCK_QUESTION_ROWS};
    use crate::card_alone::cuda_alone;
    use crate::persistence::content_hash::turn_stream_id;
    use crate::provenance::sig_v2::capture::sign_token;
    use crate::provenance::sig_v2::dot::scaled;
    use crate::provenance::sig_v2::lock_score::{
        row_hits, section_locks, section_score, RowStats, THETA,
    };
    use crate::provenance::sig_v2::lock_weights::row_weights;
    use crate::provenance::sig_v2::models::qwen4exp;
    use crate::provenance::sig_v2::{stored_rows, ProbeRows, SigParams, SigRecord};

    /// A value in multiples of ⅛ from −8 to 8, from a hash.
    fn value(a: usize, b: usize, c: usize) -> f32 {
        let mut x = (a * 1_000_003 + b * 7_919 + c * 104_729) as u64;
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        ((x % 129) as f32 - 64.0) / 8.0
    }

    /// `n` records from seeds `seed ..`, each a token's Q at the three layers.
    fn records(params: &SigParams, seed: usize, n: usize) -> Vec<SigRecord> {
        (seed..seed + n)
            .map(|s| {
                let q = [0, 1, 2].map(|l| (0..512).map(|d| value(s, l, d)).collect::<Vec<f32>>());
                sign_token(params, [&q[0], &q[1], &q[2]], s as u32)
            })
            .collect()
    }

    /// **Scores over the resident gallery are the reference's, exactly.** Two
    /// questions (20 and 12 tokens, their rows their records' stored values)
    /// against four turns: one echoing question A across a chunk's edge, one
    /// of 700 tokens echoing question B and then A, one of other tokens, and
    /// one too short for the filter. The spreads match the reference's to f32
    /// rounding over the whole pool; each row's hits are the turns (the whole
    /// pool is the sample) where the reference's summed locks reach θ in its
    /// row; the weights at β 1 follow from them; every score matches
    /// `section_score` given the spreads and weights. A second call finds every
    /// turn resident and scores the same.
    #[test]
    fn lock_scores_over_resident_turns_are_the_references() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let qa = records(&params, 50_000, 20);
        let qb = records(&params, 51_000, 12);
        let mut echo_a = records(&params, 60_000, 110);
        echo_a.extend(qa.iter().cloned());
        echo_a.extend(records(&params, 61_000, 170));
        let mut long = records(&params, 62_000, 250);
        long.extend(qb.iter().cloned());
        long.extend(records(&params, 63_000, 400));
        long.extend(qa.iter().cloned());
        long.extend(records(&params, 64_000, 18));
        let turns = [
            echo_a,
            long,
            records(&params, 65_000, 41),
            records(&params, 66_000, 6),
        ];
        let questions = [qa, qb];
        let pool: Vec<LockTurn<'_>> = turns
            .iter()
            .enumerate()
            .map(|(i, t)| LockTurn {
                sid: turn_stream_id(9, i as u32),
                fingerprint: 100 + i as u64,
                sigs: TurnSigs::from(t),
            })
            .collect();
        let rows: Vec<ProbeRows> = questions
            .iter()
            .flatten()
            .map(|r| stored_rows(&params, r))
            .collect();
        let q_rows: Vec<usize> = questions.iter().map(Vec::len).collect();

        let first = arena
            .lock_scores(&pool, &rows, &q_rows, THETA, 1.0, Keep::All)
            .unwrap();
        assert_eq!(first.uploaded_turns, 4, "every turn goes up");
        assert_eq!(first.tokens, 300 + 700 + 41 + 6);
        assert_eq!(first.pages, 10 + 22 + 2 + 1);
        let again = arena
            .lock_scores(&pool, &rows, &q_rows, THETA, 1.0, Keep::All)
            .unwrap();
        assert_eq!(again.uploaded_turns, 0, "every turn is found resident");
        assert_eq!(
            (&again.sd, &again.counts, &again.scores),
            (&first.sd, &first.counts, &first.scores),
            "the same pool scores the same"
        );
        assert_eq!(first.weights, row_weights(&first.counts, &q_rows, 1.0));

        let (sd, score) = (&first.sd, &first.scores);
        let p = &params;
        let mut row0 = 0usize;
        for (qi, q) in questions.iter().enumerate() {
            let qr = &rows[row0..row0 + q.len()];
            // Each turn's readings, `[layer][t × rows + i]`.
            let maps: Vec<Vec<Vec<f32>>> = turns
                .iter()
                .map(|turn| {
                    (0..3)
                        .map(|l| {
                            turn.iter()
                                .flat_map(|r| qr.iter().map(move |row| scaled(p, row, r, l)))
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let got_sd: Vec<Vec<f32>> = (0..3)
                .map(|l| (0..q.len()).map(|i| sd[(row0 + i) * 3 + l]).collect())
                .collect();
            for l in 0..3 {
                for i in 0..q.len() {
                    let mut st = RowStats::default();
                    for m in &maps {
                        for t in 0..m[l].len() / q.len() {
                            st.add(m[l][t * q.len() + i]);
                        }
                    }
                    let want = st.mean_sd().1;
                    assert!(
                        (got_sd[l][i] - want).abs() <= 1e-5 * want,
                        "question {qi} row {i} layer {l}: spread {} against {want}",
                        got_sd[l][i]
                    );
                }
            }
            let mut hits = vec![0u32; q.len()];
            for m in &maps {
                let locks = section_locks(
                    [&m[0], &m[1], &m[2]],
                    q.len(),
                    [&got_sd[0], &got_sd[1], &got_sd[2]],
                );
                for (h, hit) in hits.iter_mut().zip(row_hits(&locks, q.len(), THETA)) {
                    *h += u32::from(hit);
                }
            }
            assert_eq!(
                &first.counts[row0..row0 + q.len()],
                &hits[..],
                "question {qi}"
            );
            let weights = &first.weights[row0..row0 + q.len()];
            for (s, m) in maps.iter().enumerate() {
                let want = section_score(
                    [&m[0], &m[1], &m[2]],
                    q.len(),
                    [&got_sd[0], &got_sd[1], &got_sd[2]],
                    THETA,
                    weights,
                );
                assert_eq!(score[qi * turns.len() + s], want, "question {qi} turn {s}");
            }
            row0 += q.len();
        }
        let at = |q: usize, s: usize| score[q * turns.len() + s];
        assert!(at(0, 0) > at(0, 2), "question A: its echo over the other");
        assert!(at(1, 1) > at(1, 2), "question B: its echo over the other");
        assert_eq!((at(0, 3), at(1, 3)), (0, 0), "no interior, no lock");
    }

    /// **A question of the kernel's full rows launches and scores as the
    /// reference does**: 72 rows against a turn echoing it and a turn of
    /// other tokens. The score pass holds every row in shared memory, so this
    /// is the shape that would not launch were the bound past what fits.
    #[test]
    fn a_question_of_the_kernels_full_rows_scores() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let q = records(&params, 80_000, LOCK_QUESTION_ROWS);
        let mut echo = records(&params, 81_000, 90);
        echo.extend(q.iter().cloned());
        echo.extend(records(&params, 82_000, 60));
        let turns = [echo, records(&params, 83_000, 300)];
        let pool: Vec<LockTurn<'_>> = turns
            .iter()
            .enumerate()
            .map(|(i, t)| LockTurn {
                sid: turn_stream_id(11, i as u32),
                fingerprint: 300 + i as u64,
                sigs: TurnSigs::from(t),
            })
            .collect();
        let rows: Vec<ProbeRows> = q.iter().map(|r| stored_rows(&params, r)).collect();
        let got = arena
            .lock_scores(&pool, &rows, &[LOCK_QUESTION_ROWS], THETA, 0.0, Keep::All)
            .unwrap();
        assert_eq!(
            got.weights,
            vec![1.0f32; LOCK_QUESTION_ROWS],
            "β 0 is unweighted"
        );
        let n = LOCK_QUESTION_ROWS;
        let sd: Vec<Vec<f32>> = (0..3)
            .map(|l| (0..n).map(|i| got.sd[i * 3 + l]).collect())
            .collect();
        let p = &params;
        for (s, turn) in turns.iter().enumerate() {
            let m: Vec<Vec<f32>> = (0..3)
                .map(|l| {
                    turn.iter()
                        .flat_map(|r| rows.iter().map(move |row| scaled(p, row, r, l)))
                        .collect()
                })
                .collect();
            let want = section_score(
                [&m[0], &m[1], &m[2]],
                n,
                [&sd[0], &sd[1], &sd[2]],
                THETA,
                &got.weights,
            );
            assert_eq!(got.scores[s], want, "turn {s}");
        }
        assert!(got.scores[0] > got.scores[1], "the echo over the other");
    }

    /// **A deduped lock is the lock of the kept tokens, wherever they stand.**
    /// Two turns that repeat their tokens — a run of 30 three times over, and
    /// 50 others twice over — and one of 60 others once, against a question
    /// echoed in the first. Locked at one per code, each repeating turn keeps
    /// fewer tokens than it has, and the spreads, hits and scores are exactly
    /// those of a pool whose turns are just their kept tokens, locked whole.
    /// Read whole once (so each turn stands wider than one per code) and then
    /// at one per code again, the turns are staged under the lock's keep and
    /// score the same.
    #[test]
    fn a_deduped_lock_is_the_lock_of_the_kept_tokens() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let q = records(&params, 90_000, 20);
        let run = {
            let mut r = records(&params, 91_000, 5);
            r.extend(q.iter().cloned());
            r.extend(records(&params, 92_000, 5));
            r
        };
        let other = records(&params, 93_000, 50);
        let turns = [
            [run.clone(), run.clone(), run].concat(),
            [other.clone(), other].concat(),
            records(&params, 94_000, 60),
        ];
        let pool_of = |turns: &[Vec<SigRecord>], ns: u32| -> Vec<(u32, Vec<SigRecord>)> {
            turns
                .iter()
                .enumerate()
                .map(|(i, t)| (ns * 100 + i as u32, t.clone()))
                .collect()
        };
        let lock = |held: &[(u32, Vec<SigRecord>)], keep: Keep| {
            let pool: Vec<LockTurn<'_>> = held
                .iter()
                .map(|(id, t)| LockTurn {
                    sid: turn_stream_id(21, *id),
                    fingerprint: 700 + *id as u64,
                    sigs: TurnSigs::from(t),
                })
                .collect();
            let rows: Vec<ProbeRows> = q.iter().map(|r| stored_rows(&params, r)).collect();
            arena
                .lock_scores(&pool, &rows, &[q.len()], THETA, 1.0, keep)
                .unwrap()
        };
        let held = pool_of(&turns, 1);
        let deduped = lock(&held, Keep::FirstPerCode(1));
        let kept: Vec<usize> = deduped.kept.iter().map(|m| m.kept()).collect();
        assert!(kept[0] < 90 && kept[1] < 100, "the repeats go: {kept:?}");
        assert_eq!(deduped.tokens, kept.iter().sum::<usize>());

        let just_kept: Vec<Vec<SigRecord>> = turns
            .iter()
            .zip(&deduped.kept)
            .map(|(t, m)| {
                t.iter()
                    .enumerate()
                    .filter(|&(i, _)| m.keeps(i))
                    .map(|(_, r)| r.clone())
                    .collect()
            })
            .collect();
        let whole = lock(&pool_of(&just_kept, 2), Keep::All);
        let read = |s: &LockScores| (s.sd.clone(), s.counts.clone(), s.scores.clone());
        assert_eq!(read(&deduped), read(&whole));

        lock(&held, Keep::All);
        let staged = lock(&held, Keep::FirstPerCode(1));
        assert_eq!(read(&staged), read(&deduped));
    }

    /// **A question past the kernel's rows is refused before anything goes
    /// up**, and so is a row count that disagrees with the questions'.
    #[test]
    fn a_question_past_the_kernels_rows_is_refused() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let params = qwen4exp::params();
        let past = LOCK_QUESTION_ROWS + 1;
        let long = records(&params, 70_000, past);
        let rows: Vec<ProbeRows> = long.iter().map(|r| stored_rows(&params, r)).collect();
        let err = arena
            .lock_scores(&[], &rows, &[past], THETA, 0.0, Keep::All)
            .unwrap_err();
        assert!(err.to_string().contains("73 rows"), "{err}");
        let err = arena
            .lock_scores(&[], &rows, &[12], THETA, 0.0, Keep::All)
            .unwrap_err();
        assert!(
            err.to_string().contains("73 rows for questions of 12"),
            "{err}"
        );
    }
}
