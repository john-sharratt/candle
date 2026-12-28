//! The host tally of a scan's votes: per segment, the needle gate over the
//! probe's tokens, then each kept token's votes summed into the segment's
//! cases (`docs/provenance_selection_v2.md` §4.3).
//!
//! The scan kernel writes each probe token's best `k` cases and votes per
//! (signed layer, segment); this turns them into one score a case.

use candle::step_pool;
use rayon::prelude::*;

use super::sig_v2::SIG_LAYERS;
use super::vote_law::VoteLaw;

/// One probe token's vote at one signed layer: the gallery token that won it,
/// the file that holds it, and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vote {
    pub token: usize,
    pub file: usize,
    pub weight: f32,
}

/// Per-token votes, one a signed layer, weighed by `layer_weights` (empty:
/// uniform) and gated: the probe tokens whose summed vote is in the top `keep`
/// fraction keep their votes, the rest are dropped — the needle gate at
/// [`NEEDLE_KEEP_FRAC`].
pub fn gate(
    per_token: &[[Option<Vote>; SIG_LAYERS]],
    layer_weights: &[f32],
    keep: f32,
) -> Vec<Vote> {
    let weighed: Vec<Vec<Vote>> = per_token
        .iter()
        .map(|votes| {
            votes
                .iter()
                .enumerate()
                .filter_map(|(g, v)| {
                    let w = layer_weights.get(g).copied().unwrap_or(1.0);
                    v.map(|v| Vote {
                        weight: v.weight * w,
                        ..v
                    })
                })
                .collect()
        })
        .collect();
    let mags: Vec<f32> = weighed
        .iter()
        .map(|v| v.iter().map(|x| x.weight).sum())
        .collect();
    if mags.is_empty() {
        return Vec::new();
    }
    let n_keep = ((keep * mags.len() as f32).ceil() as usize).clamp(1, mags.len());
    let mut sorted = mags.clone();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let thresh = sorted[n_keep - 1];
    weighed
        .into_iter()
        .zip(mags)
        .filter(|(_, m)| *m >= thresh)
        .flat_map(|(v, _)| v)
        .collect()
}

/// Needle-gate keep-fraction: a segment's score is summed over only the top
/// `NEEDLE_KEEP_FRAC` of probe tokens by vote magnitude — the sparse
/// discriminative tokens carry the signal, and being keyed on magnitude, not
/// position, the gate holds for content windows where the relevant reference
/// is a sparse needle among boilerplate.
pub(crate) const NEEDLE_KEEP_FRAC: f32 = 0.25;

/// The host per-segment needle gate and tally over a scan's
/// `(out_case, out_vote)` rows.
///
/// Each segment (file) needle-gates its own probe tokens (the top
/// [`NEEDLE_KEEP_FRAC`] by vote magnitude) and tallies into that segment's
/// cases. Parallel over segments, each writing only its own contiguous case
/// range `[case0, case0 + seg_nc)` — the kernel emits a global case within the
/// segment, and the ranges partition `0..n_cases` — so the results are
/// disjoint, order-independent and bit-identical to a serial fold.
/// `seg_case` is the `n_segments + 1` case-prefix array.
///
/// `segment_weights[s]` weighs segment `s`'s signed layers, in its gate and its
/// tally alike, so competitions that carry their identity in different layers
/// are each weighed by their own.
///
/// Each output row holds `k` votes, best first, ended early by a negative case;
/// every one counts toward its token's magnitude, and each kept vote, weighed,
/// is raised by `laws[s]` before it is summed — at [`VoteLaw::SINGLE`] the
/// arithmetic of one weighed vote a row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn needle_tally_segments(
    out_case: &[i32],
    out_vote: &[f32],
    per_req_tokens: &[usize],
    seg_case: &[i32],
    n_groups: usize,
    n_segments: usize,
    n_cases: usize,
    k: usize,
    segment_weights: &[&[f32]],
    laws: &[VoteLaw],
) -> Vec<Vec<f32>> {
    assert_eq!(
        segment_weights.len(),
        n_segments,
        "one layer weighting per segment"
    );
    assert_eq!(laws.len(), n_segments, "one vote law per segment");
    let mut results = Vec::with_capacity(per_req_tokens.len());
    let mut tok_base = 0usize;
    for &cnt in per_req_tokens {
        let base = tok_base;
        let locals: Vec<(usize, Vec<f32>)> = step_pool::run(|| {
            (0..n_segments)
                .into_par_iter()
                .map(|s| {
                    let case0 = seg_case[s] as usize;
                    let seg_nc = seg_case[s + 1] as usize - case0;
                    let mut local = vec![0f32; seg_nc];
                    if cnt == 0 {
                        return (case0, local);
                    }
                    let group_weights = segment_weights[s];
                    let law = laws[s];
                    let wof = |g: usize| group_weights.get(g).copied().unwrap_or(1.0);
                    // Pass 1: per-token magnitude (sum of weighted votes over layers).
                    let mut mags = vec![0f32; cnt];
                    for (qt, m) in mags.iter_mut().enumerate() {
                        let gqt = base + qt;
                        let mut acc = 0f32;
                        for g in 0..n_groups {
                            let row = ((gqt * n_groups + g) * n_segments + s) * k;
                            for idx in row..row + k {
                                if out_case[idx] < 0 {
                                    break;
                                }
                                acc += out_vote[idx] * wof(g);
                            }
                        }
                        *m = acc;
                    }
                    // Needle gate: keep the top NEEDLE_KEEP_FRAC tokens by magnitude.
                    let keep_n = ((NEEDLE_KEEP_FRAC * cnt as f32).ceil() as usize).clamp(1, cnt);
                    // The `keep_n`-th largest magnitude: a selection, not a sort —
                    // the same value under `total_cmp`'s total order, in O(cnt).
                    let mut ranked = mags.clone();
                    let (_, &mut thresh, _) =
                        ranked.select_nth_unstable_by(keep_n - 1, |a, b| b.total_cmp(a));
                    // Pass 2: tally the kept tokens' votes into this segment's cases.
                    for (qt, &mag) in mags.iter().enumerate() {
                        if mag < thresh {
                            continue;
                        }
                        let gqt = base + qt;
                        for g in 0..n_groups {
                            let row = ((gqt * n_groups + g) * n_segments + s) * k;
                            for idx in row..row + k {
                                let c = out_case[idx];
                                if c < 0 {
                                    break;
                                }
                                local[c as usize - case0] += law.raise(out_vote[idx] * wof(g));
                            }
                        }
                    }
                    (case0, local)
                })
                .collect()
        });
        let mut votes = vec![0f32; n_cases];
        for (case0, local) in locals {
            votes[case0..case0 + local.len()].copy_from_slice(&local);
        }
        results.push(votes);
        tok_base += cnt;
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vote(file: usize, weight: f32) -> Option<Vote> {
        Some(Vote {
            token: file * 10,
            file,
            weight,
        })
    }

    /// **The gate weighs each layer's vote, then keeps the top fraction of
    /// tokens by summed vote.** Four tokens; layer 1 weighed ×2. Their sums are
    /// 3, 2 + 2·4 = 10, 1 and 0 + 2·3 = 6: at keep ¼ only token 1 keeps its
    /// votes, at ½ tokens 1 and 3, each vote carrying its weight.
    #[test]
    fn the_gate_weighs_then_keeps_the_top_fraction() {
        let per_token = [
            [vote(0, 3.0), None, None],
            [vote(1, 2.0), vote(2, 4.0), None],
            [None, None, vote(3, 1.0)],
            [None, vote(4, 3.0), None],
        ];
        let w = [1.0, 2.0, 1.0];
        let files = |keep| {
            gate(&per_token, &w, keep)
                .iter()
                .map(|v| (v.file, v.weight))
                .collect::<Vec<_>>()
        };
        assert_eq!(files(0.25), vec![(1, 2.0), (2, 8.0)]);
        assert_eq!(files(0.5), vec![(1, 2.0), (2, 8.0), (4, 6.0)]);
        assert!(gate(&[], &w, 0.25).is_empty());
    }

    /// Each segment is gated and tallied under its own layer weights: two
    /// segments seeing the same votes keep different tokens and tally
    /// different sums when weighed apart.
    #[test]
    fn each_segment_is_gated_and_tallied_by_its_own_weights() {
        // One probe of two tokens, two layers, two segments of one case
        // each; `(token × layers + layer) × segments + segment`.
        let out_vote = [1.0f32, 1.0, 4.0, 4.0, 3.0, 3.0, 1.0, 1.0];
        let out_case = [0i32, 1, 0, 1, 0, 1, 0, 1];
        let single = [VoteLaw::SINGLE; 2];
        let tally = |w: &[&[f32]]| {
            needle_tally_segments(
                &out_case,
                &out_vote,
                &[2],
                &[0, 1, 2],
                2,
                2,
                2,
                1,
                w,
                &single,
            )
        };
        // Alike: both segments keep token 0 (magnitude 5 against 4).
        assert_eq!(tally(&[&[1.0, 1.0], &[1.0, 1.0]]), vec![vec![5.0, 5.0]]);
        // Apart: segment 0 weighs layer 0 alone and keeps token 1 (3 > 1);
        // segment 1 weighs layer 1 alone and keeps token 0 (4 > 1).
        assert_eq!(tally(&[&[1.0, 0.0], &[0.0, 1.0]]), vec![vec![3.0, 4.0]]);
    }

    /// **A row of k votes tallies every vote, raised by its segment's law.**
    /// One layer, one segment of three cases, two votes a row. Token 0 votes
    /// 9 for case 0 and 4 for case 2 (magnitude 13); token 1 votes 1 for case
    /// 1 and nothing more (magnitude 1). The gate keeps token 0 alone; at
    /// power 0.5 its votes sum as 3 and 2.
    #[test]
    fn a_row_of_k_votes_tallies_each_vote_raised() {
        let out_case = [0i32, 2, 1, -1];
        let out_vote = [9.0f32, 4.0, 1.0, 0.0];
        let tally = |law: VoteLaw| {
            needle_tally_segments(
                &out_case,
                &out_vote,
                &[2],
                &[0, 3],
                1,
                1,
                3,
                2,
                &[&[]],
                &[law],
            )
        };
        assert_eq!(tally(VoteLaw::SINGLE), vec![vec![9.0, 0.0, 4.0]]);
        let root = VoteLaw {
            top_k: 2,
            power: 0.5,
        };
        assert_eq!(tally(root), vec![vec![3.0, 0.0, 2.0]]);
    }
}
