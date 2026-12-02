//! Tests that the paged scan's votes are the reference's, and that batching and
//! row reuse change none of them.
//!
//! Probes batched into one launch vote as they do alone, and a rescan that reuses
//! earlier rows votes as a fresh scan does. Every raw vote equals the CPU
//! reference's over a corpus that covers page tails, seams, descending and
//! out-of-range cases, mixed vote laws and probe counts on either side of the
//! kernel's tiles; a segment whose cases tie throughout votes for the lowest
//! cases first, as the reference ranks them; and a gallery too wide for one
//! pass votes as its probe's halves do alone.

use super::*;

#[cfg(test)]
pub(super) mod tests {

    use super::super::super::tests::gallery_pool;

    use super::*;

    use crate::card_alone::cuda_alone;
    use crate::persistence::content_hash::turn_stream_id;
    use crate::provenance::sig_v2::fixtures::seeded_rows;
    use crate::provenance::SigRecord;

    use super::super::tests_support::tests::{host_votes, probe, turn, xorshift};

    fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
        v.iter()
            .map(|p| p.iter().map(|x| x.to_bits()).collect())
            .collect()
    }

    /// Every raw vote of `got` against [`host_votes`]: each row's cases
    /// exactly, each vote to the kernel's float tolerance.
    fn assert_votes_are_the_reference(
        got: &TokenVotes,
        segs: &[PagedSegment],
        probes: &[&[ProbeRows]],
    ) {
        let all: Vec<&ProbeRows> = probes.iter().flat_map(|p| p.iter()).collect();
        assert_eq!(
            got.per_probe,
            probes.iter().map(|p| p.len()).collect::<Vec<_>>()
        );
        for (t, q) in all.iter().enumerate() {
            for l in 0..3 {
                let mut base = 0i32;
                for (s, seg) in segs.iter().enumerate() {
                    let want = host_votes(q, l, seg, base);
                    let row: Vec<(usize, f32)> = got.votes_at(t, l, s).collect();
                    assert_eq!(
                        row.iter().map(|&(c, _)| c as i32).collect::<Vec<_>>(),
                        want.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
                        "token {t} layer {l} segment {s}: cases"
                    );
                    for (&(_, g), &(_, h)) in row.iter().zip(&want) {
                        assert!(
                            (g - h).abs() <= 1e-3 * h.abs().max(1.0),
                            "token {t} layer {l} segment {s}: {g} against {h}"
                        );
                    }
                    base += seg.n_cases as i32;
                }
            }
        }
    }

    /// **Probes scanned in one launch vote exactly as they do scanned alone.**
    /// The kernel writes one result per probe token and the tally splits them
    /// back by each request's token count, so batching a turn's tail and
    /// question windows into one launch — one gallery pass, one sync — must not
    /// move a single bit of either probe's votes.
    #[test]
    fn probes_batched_into_one_launch_vote_as_they_do_alone() {
        let device = match cuda_alone(0) {
            Some(d) => d,
            None => return,
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let a = turn(0x5000, 40);
        let b = turn(0x6000, 9);
        let segs = vec![
            PagedSegment {
                windows: vec![
                    PagedWindow {
                        sid: turn_stream_id(7, 0),
                        fingerprint: 70,
                        turn: (&a).into(),
                        start: 0,
                        end: 40,
                        case: 0,
                    },
                    PagedWindow {
                        sid: turn_stream_id(7, 1),
                        fingerprint: 71,
                        turn: (&b).into(),
                        start: 0,
                        end: 9,
                        case: 1,
                    },
                ],
                n_cases: 2,
                holder: Holder::Shared,
                groups: GroupSet::all(3),
                keep: Keep::All,
                law: VoteLaw::SINGLE,
            },
            PagedSegment {
                windows: vec![PagedWindow {
                    sid: turn_stream_id(8, 0),
                    fingerprint: 80,
                    turn: (&a).into(),
                    start: 5,
                    end: 30,
                    case: 0,
                }],
                n_cases: 1,
                holder: Holder::Shared,
                groups: GroupSet::all(3),
                keep: Keep::All,
                law: VoteLaw::SINGLE,
            },
        ];
        let tail = probe(&[0x5000 + 3, 0xBEEF, 0x6000 + 2, 0x5000 + 31]);
        let question = probe(&[0x6000 + 7, 0xF00D]);
        let weights = [0.5f32, 1.0, 2.0];

        let alone_tail = arena
            .scan_weighted(&segs, &[tail.as_slice()], &weights)
            .unwrap();
        let alone_q = arena
            .scan_weighted(&segs, &[question.as_slice()], &weights)
            .unwrap();
        let both = arena
            .scan_weighted(&segs, &[tail.as_slice(), question.as_slice()], &weights)
            .unwrap();
        assert_eq!(both.len(), 2);
        assert_eq!(
            bits(&both[..1]),
            bits(&alone_tail),
            "the tail's votes moved"
        );
        assert_eq!(
            bits(&both[1..]),
            bits(&alone_q),
            "the question's votes moved"
        );
        assert!(
            both[0].iter().any(|&v| v != 0.0),
            "the tail scored nothing — the comparison proves nothing"
        );
    }

    /// **A rescan that reuses earlier rows votes exactly as a fresh scan.**
    /// The second probe shares most of its tokens with the first — a decode's
    /// next reprojection — so only its new tokens reach the kernel, and every
    /// vote must still match an arena that never saw the first probe.
    #[test]
    fn a_rescan_reusing_rows_votes_as_a_fresh_scan() {
        let device = match cuda_alone(0) {
            Some(d) => d,
            None => return,
        };
        let a = turn(0x7000, 40);
        let b = turn(0x8000, 12);
        let segs = || {
            vec![
                PagedSegment {
                    windows: vec![PagedWindow {
                        sid: turn_stream_id(9, 0),
                        fingerprint: 90,
                        turn: (&a).into(),
                        start: 0,
                        end: 40,
                        case: 0,
                    }],
                    n_cases: 1,
                    holder: Holder::Shared,
                    groups: GroupSet::all(3),
                    keep: Keep::All,
                    law: VoteLaw::SINGLE,
                },
                PagedSegment {
                    windows: vec![
                        PagedWindow {
                            sid: turn_stream_id(10, 0),
                            fingerprint: 100,
                            turn: (&b).into(),
                            start: 0,
                            end: 6,
                            case: 0,
                        },
                        PagedWindow {
                            sid: turn_stream_id(10, 0),
                            fingerprint: 100,
                            turn: (&b).into(),
                            start: 6,
                            end: 12,
                            case: 1,
                        },
                    ],
                    n_cases: 2,
                    holder: Holder::Shared,
                    groups: GroupSet::all(3),
                    keep: Keep::All,
                    law: VoteLaw::SINGLE,
                },
            ]
        };
        let first = probe(&[0x7003, 0x7009, 0x7011, 0x8002, 0x7019]);
        let mut second: Vec<ProbeRows> = first[1..].to_vec();
        second.extend(probe(&[0x7021, 0x8009, 0xCAFE, 0x7009]));
        let question = probe(&[0x8002, 0x7003]);
        let weights = [1.0f32, 0.5, 2.0];

        let _pool = gallery_pool();
        let warm = GalleryArena::new(&device).unwrap();
        warm.scan_weighted(&segs(), &[first.as_slice()], &weights)
            .unwrap();
        let reused = warm
            .scan_weighted(&segs(), &[second.as_slice(), question.as_slice()], &weights)
            .unwrap();
        let fresh = GalleryArena::new(&device)
            .unwrap()
            .scan_weighted(&segs(), &[second.as_slice(), question.as_slice()], &weights)
            .unwrap();
        assert_eq!(bits(&reused), bits(&fresh));
        assert!(
            reused[0].iter().any(|&v| v != 0.0),
            "the probe scored nothing — the comparison proves nothing"
        );
    }

    /// **Every raw vote is the reference's** over a corpus that hits every
    /// structural edge at once: 1-token exchanges, case-id gaps (empty cases),
    /// windows supplied in descending case order (the index sorts them),
    /// out-of-range cases (dropped), seam sub-windows of one multi-page turn
    /// split across cases, turns on either side of page boundaries; segments
    /// at one vote, at top-8 power 0.5 and at top-3 (more votes than some
    /// segments have cases); and probes of 1, 9, 16, 17, 20, 100 and 161
    /// tokens, on either side of the kernel's query tiles.
    #[test]
    fn every_raw_vote_is_the_reference() {
        let device = match cuda_alone(0) {
            Some(d) => d,
            None => return,
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();

        let lens = [1usize, 3, 7, 8, 31, 32, 33, 40, 63, 64, 65, 100, 129, 200];
        let turns: Vec<Vec<SigRecord>> = (0..40)
            .map(|i| turn(0x9E37_0000 + i as u64 * 1_000, lens[i % lens.len()]))
            .collect();
        let laws = [
            VoteLaw::SINGLE,
            VoteLaw {
                top_k: 8,
                power: 0.5,
            },
            VoteLaw {
                top_k: 3,
                power: 1.0,
            },
        ];

        let mut segs: Vec<PagedSegment> = Vec::new();
        let mut next_turn = 0usize;
        for si in 0..14usize {
            let n_cases = 2 + (si % 7);
            let mut windows = Vec::new();
            for wi in 0..(2 + si % 3) {
                let ti = (next_turn + wi) % turns.len();
                let t = &turns[ti];
                // Descending case ids, with deliberate gaps.
                let case = (n_cases - 1).saturating_sub(wi * 2 % n_cases);
                let sid = turn_stream_id(500 + si as u64, ti as u32);
                let fingerprint = (si * 100 + ti) as u64;
                if t.len() > 8 {
                    // Seam split: two sub-windows of one turn, different cases.
                    let mid = t.len() / 2;
                    windows.push(PagedWindow {
                        sid,
                        fingerprint,
                        turn: t.into(),
                        start: 0,
                        end: mid,
                        case,
                    });
                    windows.push(PagedWindow {
                        sid,
                        fingerprint,
                        turn: t.into(),
                        start: mid,
                        end: t.len(),
                        case: case.saturating_sub(1),
                    });
                } else {
                    windows.push(PagedWindow {
                        sid,
                        fingerprint,
                        turn: t.into(),
                        start: 0,
                        end: t.len(),
                        case,
                    });
                }
            }
            // An out-of-range case, dropped.
            let td = next_turn % turns.len();
            windows.push(PagedWindow {
                sid: turn_stream_id(500 + si as u64, td as u32),
                fingerprint: (si * 100 + td) as u64,
                turn: (&turns[td]).into(),
                start: 0,
                end: turns[td].len().min(4),
                case: n_cases + 3,
            });
            next_turn += 3;
            segs.push(PagedSegment {
                windows,
                n_cases,
                holder: Holder::Shared,
                groups: GroupSet::all(3),
                keep: Keep::All,
                law: laws[si % laws.len()],
            });
        }

        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        // Some tokens drawn from the gallery's own seeds, so leaders are
        // decided by more than noise.
        let probes: Vec<Vec<ProbeRows>> = [1usize, 9, 16, 17, 20, 100, 161]
            .iter()
            .map(|&n| {
                (0..n)
                    .map(|i| {
                        let r = xorshift(&mut rng);
                        if i % 3 == 0 {
                            let ti = r % 40;
                            seeded_rows(0x9E37_0000 + ti * 1_000 + (r >> 32) % 3)
                        } else {
                            seeded_rows(r >> 16)
                        }
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[ProbeRows]> = probes.iter().map(Vec::as_slice).collect();
        let got = arena.scan_votes(&segs, &refs).unwrap();
        assert_votes_are_the_reference(&got, &segs, &refs);
        assert!(got.vote.iter().any(|&v| v > 0.0), "the scan voted");
    }

    /// **A gallery too wide for one pass is scanned in probe chunks, bit for
    /// bit.** The launcher bounds its accumulators to `BDP_SCRATCH_BYTES`
    /// (`bdp_chunk.cuh`): at 18,000 cases over three layers a probe token
    /// needs 1.08 MB, so 96 MiB holds 93 of this probe's 120 and the launch
    /// runs two passes. Its votes are the two halves' scanned in launches of
    /// their own, each one pass.
    #[test]
    fn a_wide_gallery_is_scanned_in_probe_chunks_bit_identically() {
        let device = match cuda_alone(0) {
            Some(d) => d,
            None => return,
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let turns: Vec<Vec<SigRecord>> =
            (0..64u64).map(|i| turn(0x5EED_0000 + i * 100, 8)).collect();
        const SEGMENTS: usize = 4_500;
        const CASES: usize = 4;
        let segs: Vec<PagedSegment> = (0..SEGMENTS)
            .map(|si| {
                let windows = (0..CASES)
                    .map(|case| {
                        let ti = (si * CASES + case) % turns.len();
                        let start = (si + case) % 6;
                        PagedWindow {
                            sid: turn_stream_id(9_000, ti as u32),
                            fingerprint: ti as u64,
                            turn: (&turns[ti]).into(),
                            start,
                            end: start + 2,
                            case,
                        }
                    })
                    .collect();
                PagedSegment {
                    windows,
                    n_cases: CASES,
                    holder: Holder::Shared,
                    groups: GroupSet::all(3),
                    keep: Keep::All,
                    law: VoteLaw::SINGLE,
                }
            })
            .collect();
        let probe: Vec<ProbeRows> = (0..120u64)
            .map(|i| seeded_rows(0x5EED_0000 + (i % 64) * 100 + i % 8))
            .collect();
        let whole = arena.scan_votes(&segs, &[probe.as_slice()]).unwrap();
        let first = arena.scan_votes(&segs, &[&probe[..60]]).unwrap();
        let second = arena.scan_votes(&segs, &[&probe[60..]]).unwrap();
        assert!(whole.vote.iter().any(|v| *v != 0.0), "the scan voted");
        let row = whole.case.len() / 120;
        assert_eq!(&whole.case[..60 * row], &first.case[..]);
        assert_eq!(&whole.case[60 * row..], &second.case[..]);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&whole.vote[..60 * row]), bits(&first.vote));
        assert_eq!(bits(&whole.vote[60 * row..]), bits(&second.vote));
    }

    /// **A segment of hundreds of cases, its readings tied across them, votes
    /// for the lowest cases first.** The finalize reads a segment's cases a
    /// warp at a time, each lane every 32nd, and merges the lanes' best cases;
    /// the 700 cases here are five turns repeated, so every reading is shared
    /// by ~140 cases spread over every lane, and only the tie order — the
    /// lowest case first — picks the leader, the runner-up and the top-8. A
    /// sixth turn, held by case 613 alone, leads the probe drawn from it.
    #[test]
    fn a_wide_segment_with_tied_cases_votes_for_the_lowest_first() {
        let device = match cuda_alone(0) {
            Some(d) => d,
            None => return,
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let mut turns: Vec<Vec<SigRecord>> = (0..5u64)
            .map(|i| turn(0x71ED_0000 + i * 1_000, 3 + 9 * i as usize))
            .collect();
        turns.push(turn(0x71EE_0000, 4));
        const CASES: usize = 700;
        const PLANTED: usize = 613;
        let top_8 = VoteLaw {
            top_k: 8,
            power: 0.5,
        };
        let mut rng = 0x71ED_CA5E_u64;
        let noise: Vec<ProbeRows> = (0..41)
            .map(|_| seeded_rows(xorshift(&mut rng) >> 16))
            .collect();
        let exact = probe(&[0x71EE_0000, 0x71EE_0001, 0x71EE_0002, 0x71EE_0003]);
        for law in [VoteLaw::SINGLE, top_8] {
            let segs = [PagedSegment {
                windows: (0..CASES)
                    .map(|case| {
                        let ti = if case == PLANTED { 5 } else { (case * 7) % 5 };
                        PagedWindow {
                            sid: turn_stream_id(9_100, ti as u32),
                            fingerprint: ti as u64,
                            turn: (&turns[ti]).into(),
                            start: 0,
                            end: turns[ti].len(),
                            case,
                        }
                    })
                    .collect(),
                n_cases: CASES,
                holder: Holder::Shared,
                groups: GroupSet::all(3),
                keep: Keep::All,
                law,
            }];
            let probes = [noise.as_slice(), exact.as_slice()];
            let raw = arena.scan_votes(&segs, &probes).unwrap();
            assert_votes_are_the_reference(&raw, &segs, &probes);
            let first = raw.first_token(1);
            assert_eq!(
                raw.at(first, 2, 0).map(|(c, _)| c),
                Some(PLANTED),
                "{law:?}: the planted case leads its probe"
            );
        }
    }
}
