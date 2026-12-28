//! The production formulas of the three phases
//! (`docs/provenance_selection_v2.md` §9.10), each a function of the data a
//! [`super::dump::QuestionDump`] holds, so the daemon's answer and an offline
//! evaluation of the same data are one computation. The constants are the
//! sweep's best on the tuning questions (§10.1: 102 questions none of the
//! battery's 128 asks), each question read by the last tokens of its user
//! half and phase 1 at its θ of 2: under the sweep's budget of 57,344 tokens
//! an answer file placed for 72 of the 102, and for 85 of the held-out 128.
//!
//! 1. **Shortlist**: a file's lock is its best section's; the lock's
//!    candidates ranked by it and their exact matches with the question
//!    ([`super::exact`]), the best [`SHORTLIST`] files, a tie by file order.
//! 2. **Cut**: each shortlisted file's reverse score — per layer-head its best
//!    section's density `(lse_T − ln tokens) / T` at [`REVERSE_TEMP`], averaged
//!    over the question's keys, then averaged over [`REVERSE_LAYERS`]'
//!    layer-heads — and its phase-1 joined score are each standardised
//!    across the shortlist, the joined score weighted [`CUT_PRIOR`], and the
//!    files whose sum, standardised again, stands at [`CUT_TAU`] or above are
//!    kept ([`cut_scores`]), and phase 1's best [`CUT_SPARES`] beside them.
//! 3. **Second cut, order and budget**: a kept file's index score is what the
//!    model's own selection makes of it — the share of its best section's
//!    blocks the question's index queries choose, ranked among all the kept
//!    files' ([`index_scores`]). Joined with its cut score weighted
//!    [`ORDER_PRIOR`] and less its size weighted [`ORDER_SIZE`], each
//!    standardised over the kept files ([`order_scores`]), and standardised
//!    again, the files at [`ORDER_TAU`] or above stay. Phase 1's best
//!    [`LOCK_RESERVE`] files go first, then those by that score, placed into
//!    [`BUDGET`] tokens in rounds: each file in order gives its best section
//!    not yet placed, by the sections' own index scores, that fits in what is
//!    left, until a round places nothing ([`fill_sections`]).

use super::attn::{Attn, TEMPS};
use super::index_reading::IndexReading;
use super::readings::{aggregate, Agg};
use crate::provenance::gallery_arena::Keep;

/// The tokens of each section phase 1's lock reads: the first two of each
/// dedup code within the section (`docs/gallery_dedup.md`), the keep the
/// knowledge base's scans read under, so the gallery holds one copy of each
/// section at the keep every reader asks for.
pub const LOCK_KEEP: Keep = Keep::FirstPerCode(2);
/// Files phase 1 keeps a question.
pub const SHORTLIST: usize = 50;
/// Phase 2's temperature, ×8 (an index into [`TEMPS`]).
pub const REVERSE_TEMP: usize = 3;
/// The signed layers phase 2 averages over: L47 alone.
pub const REVERSE_LAYERS: [usize; 1] = [2];
/// Phase 2's cut, in standard deviations across the shortlist.
pub const CUT_TAU: f32 = 0.0;
/// Phase 1's best this many files are kept whatever phase 2 reads of them. None:
/// 30 placed more of the files calibration conversations went on to open, and the
/// battery's answers were no better for it (`docs/provenance_selection_v2.md`
/// §6.6).
pub const CUT_SPARES: usize = 0;
/// Phase 1's joined score's weight beside the reverse score in phase 2's
/// cut. The reverse score alone keeps an answer for 61 of the 102 tuning
/// questions and places one for 58; joined at 0.5 and cut at 0 it keeps 72
/// and places 65, and on the held-out 128 keeps 88 against 77 and places 74
/// against 64.
pub const CUT_PRIOR: f32 = 0.5;
/// Phase 2's cut score's weight beside the index score in phase 3: it carries
/// phase 1's evidence into the order, which the index score alone discards.
pub const ORDER_PRIOR: f32 = 0.5;
/// The weight of a kept file's size (its tokens' log) taken from phase 3's
/// score: of two files read alike, the smaller leaves more of the budget.
pub const ORDER_SIZE: f32 = 0.5;
/// Phase 3's cut, in standard deviations across the files phase 2 kept.
pub const ORDER_TAU: f32 = 0.0;
/// Phase 3's joined scores closer than this, in the terms' own standard
/// deviations, are level.
const LEVEL: f32 = 1e-4;
/// Tokens the files range places: what is left of the range's 360,448 past
/// the seed's half. zend's schema test holds the two together.
pub const BUDGET: usize = 180_224;
/// Phase 1's best this many files are placed first, whether phase 2's cut
/// kept them or not; phase 3's order fills what they leave of the budget.
/// None: phase 3's order reads phase 1's evidence through [`ORDER_PRIOR`].
pub const LOCK_RESERVE: usize = 0;

/// Each file's lock, its best section's: `section_file[s]` is section `s`'s
/// file.
pub fn file_locks(section_locks: &[u32], section_file: &[u32], n_files: usize) -> Vec<u32> {
    let mut out = vec![0u32; n_files];
    for (&s, &f) in section_locks.iter().zip(section_file) {
        out[f as usize] = out[f as usize].max(s);
    }
    out
}

/// Each file's lock corrected for how many sections it takes its best of: a
/// file of `n` sections whose best scores `s` scores `−ln(1 − F(s)^(n^α))`,
/// where `F` is the question's background — the share of every pool
/// section scoring below `s`, half of those tied with it counted — so a file
/// is ranked by how unlikely its best would be among `n^α` sections that do
/// not answer. `alpha` 0 ranks as [`file_locks`]; 1 is the full correction for
/// a maximum of `n`. A file with no section scores negative infinity.
pub fn file_locks_corrected(
    section_locks: &[u32],
    section_file: &[u32],
    n_files: usize,
    alpha: f64,
) -> Vec<f64> {
    let mut sorted = section_locks.to_vec();
    sorted.sort_unstable();
    let total = sorted.len().max(1) as f64;
    let background = |s: u32| {
        let below = sorted.partition_point(|&x| x < s);
        let tied = sorted.partition_point(|&x| x <= s) - below;
        (below as f64 + 0.5 * tied as f64) / total
    };
    let best = file_locks(section_locks, section_file, n_files);
    let mut sections = vec![0usize; n_files];
    for &f in section_file {
        sections[f as usize] += 1;
    }
    best.iter()
        .zip(&sections)
        .map(|(&s, &n)| {
            if n == 0 {
                return f64::NEG_INFINITY;
            }
            let draws = (n as f64).powf(alpha);
            -(1.0 - background(s).powf(draws)).ln()
        })
        .collect()
}

/// The indices of `scores` best first, a tie by index.
pub fn best_first<T: PartialOrd + Copy>(scores: &[T]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx
}

/// A section's phase-2 density at temperature `temp`, layer-head `lh`, for
/// each of its question keys: `(lse_T − ln tokens) / T`.
pub fn densities(section: &Attn, temp: usize, lh: usize) -> Vec<f32> {
    let ln_t = (section.tokens.max(1) as f32).ln();
    (0..section.n)
        .map(|j| (section.lse_at(temp, lh, j) - ln_t) / TEMPS[temp])
        .collect()
}

/// Each file's reverse score: per layer-head of `lhs` its best section's
/// densities at `temp` averaged over the keys, then averaged over `lhs`.
/// `files[f]` is file `f`'s sections' phase-2 summaries.
pub fn reverse_scores(files: &[Vec<&Attn>], temp: usize, lhs: &[usize]) -> Vec<f32> {
    files
        .iter()
        .map(|sections| {
            if sections.is_empty() || lhs.is_empty() {
                return f32::NEG_INFINITY;
            }
            lhs.iter()
                .map(|&h| {
                    sections
                        .iter()
                        .map(|s| aggregate(&densities(s, temp, h), Agg::Mean))
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .sum::<f32>()
                / lhs.len() as f32
        })
        .collect()
}

/// `scores` standardised: each less their mean, over their standard
/// deviation (the population's, never below `f32::EPSILON`). A score that is
/// not finite — a file with no reading — takes no part in the mean or the
/// deviation and reads negative infinity, below every file that has one, so
/// the others read exactly as they do without it.
pub fn standardised(scores: &[f32]) -> Vec<f32> {
    let finite = || scores.iter().filter(|s| s.is_finite()).map(|&s| s as f64);
    let n = finite().count().max(1) as f64;
    let mean = finite().sum::<f64>() / n;
    let var = (finite().map(|s| s * s).sum::<f64>() / n - mean * mean).max(0.0);
    let sd = (var.sqrt() as f32).max(f32::EPSILON);
    scores
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s - mean as f32) / sd
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

/// `scores` of the files `read` has a finite reading of, negative infinity
/// for every other: what a term joined to `read` is standardised over.
fn of_the_read(scores: &[f32], read: &[f32]) -> Vec<f32> {
    scores
        .iter()
        .zip(read)
        .map(|(&s, r)| if r.is_finite() { s } else { f32::NEG_INFINITY })
        .collect()
}

/// Phase 2's cut scores: the reverse scores and phase 1's joined scores
/// (`prior`), each standardised over the shortlist, the joined weighted `w`,
/// and the sum standardised again so a cut means the same spread at every
/// weight. At `w` 0 they are the reverse scores standardised. A file with no
/// finite reverse score scores negative infinity and takes part in neither
/// term's mean or deviation, so it alone is cut.
pub fn cut_scores(reverse: &[f32], prior: &[f32], w: f32) -> Vec<f32> {
    let zr = standardised(reverse);
    if w == 0.0 {
        return zr;
    }
    let zp = standardised(&of_the_read(prior, reverse));
    let sum: Vec<f32> = zr
        .iter()
        .zip(&zp)
        .map(|(&r, &p)| {
            if r.is_finite() && p.is_finite() {
                r + w * p
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    standardised(&sum)
}

/// Phase 3's scores over the kept files: the index score, plus the cut score
/// weighted `prior`, less the tokens' log weighted `size`, each standardised
/// over the kept files, and the sum standardised again so a cut means the same
/// spread at every weight. A file with no finite index score — one phase 3 did
/// not read — scores negative infinity and takes part in no term's mean or
/// deviation, so it is ordered last and the others as without it. Where no
/// file has one — a question the model kept no index queries of — the cut
/// score stands in the index score's place, weighted whole.
pub fn order_scores(
    index: &[f32],
    cut: &[f32],
    ln_tokens: &[f32],
    prior: f32,
    size: f32,
) -> Vec<f32> {
    let unread = index.iter().all(|s| !s.is_finite());
    let (read, prior) = if unread { (cut, 0.0) } else { (index, prior) };
    let (zi, zc, zt) = (
        standardised(read),
        standardised(&of_the_read(cut, read)),
        standardised(&of_the_read(ln_tokens, read)),
    );
    let sum: Vec<f32> = (0..read.len())
        .map(|i| {
            if zi[i].is_finite() && zc[i].is_finite() && zt[i].is_finite() {
                zi[i] + prior * zc[i] - size * zt[i]
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    // Files that stand level differ by their terms' rounding alone, which
    // standardising again would make a whole spread: they stay level.
    let read = || sum.iter().copied().filter(|s| s.is_finite());
    let (low, high) = read().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), s| {
        (l.min(s), h.max(s))
    });
    if high - low < LEVEL {
        return sum
            .iter()
            .map(|s| if s.is_finite() { 0.0 } else { *s })
            .collect();
    }
    standardised(&sum)
}

/// The indices whose standardised score is at `tau` or above.
pub fn cut(z: &[f32], tau: f32) -> Vec<usize> {
    (0..z.len()).filter(|&i| z[i] >= tau).collect()
}

/// The signed layers' layer-heads, `l · n_kv_head + h`.
pub fn layer_heads(layers: &[usize], n_kv_head: usize) -> Vec<usize> {
    layers
        .iter()
        .flat_map(|&l| (0..n_kv_head).map(move |h| l * n_kv_head + h))
        .collect()
}

/// Each file's index score: its best section's rate, as its lock and its reverse
/// score are its best section's. `files[f]` is file `f`'s sections' readings; one
/// phase 3 read nothing of scores negative infinity.
pub fn index_scores(files: &[Vec<IndexReading>]) -> Vec<f32> {
    files
        .iter()
        .map(|sections| {
            sections
                .iter()
                .map(IndexReading::rate)
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect()
}

/// The placing order over shortlist positions: the first `reserve` of a
/// shortlist of `n` files, best lock first, then `forward` — the kept
/// positions in phase 3's order — less those already placed first.
pub fn lock_first(forward: &[usize], reserve: usize, n: usize) -> Vec<usize> {
    let reserve = reserve.min(n);
    (0..reserve)
        .chain(forward.iter().copied().filter(|&i| i >= reserve))
        .collect()
}

/// The files of `order` (indices into `tokens`, best first) a budget of
/// `files` files and `limit` tokens takes: in order, a file too large for
/// what remains passed over.
pub fn fill(order: &[usize], tokens: &[usize], files: usize, limit: usize) -> Vec<usize> {
    let mut taken = Vec::new();
    let mut used = 0usize;
    for &i in order {
        if taken.len() == files {
            break;
        }
        if used + tokens[i] <= limit {
            used += tokens[i];
            taken.push(i);
        }
    }
    taken
}

/// The most of a budget each type of file may hold: `lane[f]` is file `f`'s
/// type (an index into `tokens`), `None` for a file of no type, which is
/// unbounded; `tokens[t]` is what type `t` may hold.
#[derive(Debug, Clone, Copy)]
pub struct TypeCaps<'a> {
    pub lane: &'a [Option<usize>],
    pub tokens: &'a [usize],
}

impl TypeCaps<'_> {
    /// No file typed: every file unbounded.
    pub const NONE: TypeCaps<'static> = TypeCaps {
        lane: &[],
        tokens: &[],
    };

    fn of(&self, f: usize) -> Option<usize> {
        self.lane.get(f).copied().flatten()
    }
}

/// The sections of `order`'s files (indices into `sections`, best first) a
/// budget of `limit` tokens takes, `sections[f]` being file `f`'s sections
/// as (tokens, score) in line order. In rounds, each file in order gives the
/// best of its sections by score not yet taken that fits in what is left of
/// the budget and of its type's cap (`caps`), until a round takes nothing:
/// every file is read by its best section before any is read by its second,
/// so a large file early in the order cannot take the budget from the files
/// after it, and no type of file holds more than its cap. Each taken file is
/// answered with its taken sections in line order, files in `order`'s.
pub fn fill_sections(
    order: &[usize],
    sections: &[Vec<(usize, f32)>],
    limit: usize,
    caps: TypeCaps<'_>,
) -> Vec<(usize, Vec<usize>)> {
    // Each file's sections best first, and how far down them it has taken
    // or passed over.
    let best: Vec<Vec<usize>> = order
        .iter()
        .map(|&f| best_first(&sections[f].iter().map(|&(_, v)| v).collect::<Vec<f32>>()))
        .collect();
    let mut taken: Vec<Vec<bool>> = order
        .iter()
        .map(|&f| vec![false; sections[f].len()])
        .collect();
    let mut left = limit;
    let mut type_left: Vec<usize> = caps.tokens.to_vec();
    loop {
        let mut any = false;
        for (k, &f) in order.iter().enumerate() {
            let s = &sections[f];
            let room = match caps.of(f) {
                Some(t) => left.min(type_left[t]),
                None => left,
            };
            if let Some(&i) = best[k].iter().find(|&&i| !taken[k][i] && s[i].0 <= room) {
                left -= s[i].0;
                if let Some(t) = caps.of(f) {
                    type_left[t] -= s[i].0;
                }
                taken[k][i] = true;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    order
        .iter()
        .zip(taken)
        .filter(|(_, t)| t.contains(&true))
        .map(|(&f, t)| (f, (0..t.len()).filter(|&i| t[i]).collect()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each file gives its best section a round**: under 100 tokens the
    /// first round takes file 0's best (20), file 1's best (the second, 0.9,
    /// 40) and file 2's 5, leaving 35; the second takes file 0's 30, leaving
    /// 5, which neither of file 1's others fits. Files answer in order, each
    /// file's sections in line order.
    #[test]
    fn each_file_gives_its_best_section_a_round() {
        let sections = vec![
            vec![(30, 0.1), (20, 0.2)],
            vec![(40, 0.5), (40, 0.9), (10, 0.1)],
            vec![(5, 1.0)],
        ];
        assert_eq!(
            fill_sections(&[0, 1, 2], &sections, 100, TypeCaps::NONE),
            vec![(0, vec![0, 1]), (1, vec![1]), (2, vec![0])]
        );
        // With 135 the second round also takes file 1's first (40), leaving
        // nothing for its third (10).
        assert_eq!(
            fill_sections(&[0, 1, 2], &sections, 135, TypeCaps::NONE),
            vec![(0, vec![0, 1]), (1, vec![0, 1]), (2, vec![0])]
        );
        // File 1 first is not taken whole: its 40, file 2's 5 and file 0's
        // 20 in the first round leave 35, and the second round gives file 1
        // the best of its others that fits (the 10), file 0 nothing (30 >
        // 25).
        assert_eq!(
            fill_sections(&[1, 2, 0], &sections, 100, TypeCaps::NONE),
            vec![(1, vec![1, 2]), (2, vec![0]), (0, vec![1])]
        );
    }

    /// **No type holds more than its cap; an untyped file is unbounded**:
    /// files 0 and 2 of type 0, capped at 30 of 135. The first round takes
    /// file 0's best (20), file 1's best (40) and file 2's 5, leaving type 0
    /// with 5 and the budget 70; the rounds after take the rest of untyped
    /// file 1 (40, then 10) and nothing of file 0's 30, which the cap refuses
    /// though the budget has room for it.
    #[test]
    fn no_type_holds_more_than_its_cap() {
        let sections = vec![
            vec![(30, 0.1), (20, 0.2)],
            vec![(40, 0.5), (40, 0.9), (10, 0.1)],
            vec![(5, 1.0)],
        ];
        let caps = TypeCaps {
            lane: &[Some(0), None, Some(0)],
            tokens: &[30],
        };
        assert_eq!(
            fill_sections(&[0, 1, 2], &sections, 135, caps),
            vec![(0, vec![1]), (1, vec![0, 1, 2]), (2, vec![0])]
        );
        // A cap of 0 places nothing of the type, and the untyped file takes
        // the rest.
        let shut = TypeCaps {
            lane: &[Some(0), None, Some(0)],
            tokens: &[0],
        };
        assert_eq!(
            fill_sections(&[0, 1, 2], &sections, 135, shut),
            vec![(1, vec![0, 1, 2])]
        );
    }

    /// **The prior joins the reverse score in the cut**: reverse 0, 0, 3 and
    /// prior 3, 0, 0. At weight 0 the scores are the reverse's standardised;
    /// at weight 1 the standardised (−1, −1, 2)/√2 and (2, −1, −1)/√2 sum to
    /// (1, −2, 1)/√2, already standardised: files 0 and 2 tie above file 1.
    #[test]
    fn the_prior_joins_the_reverse_score() {
        let (rev, prior) = ([0.0, 0.0, 3.0], [3.0, 0.0, 0.0]);
        assert_eq!(cut_scores(&rev, &prior, 0.0), standardised(&rev));
        let r = 1.0 / 2f32.sqrt();
        let got = cut_scores(&rev, &prior, 1.0);
        let want = [r, -2.0 * r, r];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{got:?} against {want:?}");
        }
    }

    /// **Phase 3's score joins the cut score and the size**: at both weights
    /// 0 it is the index scores standardised, 0, 0, 3 to (−1, −1, 2)/√2. The
    /// cut scores 3, 0, 0 standardise to (2, −1, −1)/√2: at prior 1 the sum is
    /// (1, −2, 1)/√2, of spread 1. Sizes 0, 1, 2 standardise to
    /// (−1, 0, 1)·√1.5, so size 1 takes the index scores alone to
    /// (−1/√2 + √1.5, −1/√2, √2 − √1.5), standardised again.
    #[test]
    fn phase_3_joins_the_cut_and_the_size() {
        let (read, cut, size) = ([0.0, 0.0, 3.0], [3.0, 0.0, 0.0], [0.0, 1.0, 2.0]);
        let r = 1.0 / 2f32.sqrt();
        let s = 1.5f32.sqrt();
        let close = |got: Vec<f32>, want: Vec<f32>| {
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{got:?} against {want:?}");
            }
        };
        let score = |prior, by_size| order_scores(&read, &cut, &size, prior, by_size);
        close(score(0.0, 0.0), vec![-r, -r, 2.0 * r]);
        close(score(1.0, 0.0), vec![r, -2.0 * r, r]);
        close(score(0.0, 1.0), standardised(&[-r + s, -r, 2.0 * r - s]));
    }

    /// **Files that stand level stay level**: read at 0.1 and 0.2, with the cut
    /// score and the size half each the other way, two files sum to 0 but for
    /// rounding, and both score 0 rather than one a spread above the other. A
    /// file phase 3 did not read is still below them.
    #[test]
    fn files_that_stand_level_stay_level() {
        let (cut, size) = ([1.44, 1.33], [20_000f32.ln(), 40_000f32.ln()]);
        let level = order_scores(&[0.1, 0.2], &cut, &size, 0.5, 0.5);
        assert_eq!(level, vec![0.0, 0.0]);
        let none = f32::NEG_INFINITY;
        let with = order_scores(
            &[0.1, none, 0.2],
            &[cut[0], 9.0, cut[1]],
            &[size[0], 1.0, size[1]],
            0.5,
            0.5,
        );
        assert_eq!(with, vec![0.0, none, 0.0]);
    }

    /// **A question the model kept no index queries of is ordered by the cut
    /// score**, less the size: with no file read, 3, 0, 0 stands as
    /// (2, −1, −1)/√2 at any prior, and every file is still scored.
    #[test]
    fn an_unread_question_is_ordered_by_the_cut_score() {
        let none = [f32::NEG_INFINITY; 3];
        let r = 1.0 / 2f32.sqrt();
        let got = order_scores(&none, &[3.0, 0.0, 0.0], &[1.0; 3], 0.5, 0.5);
        for (g, w) in got.iter().zip([2.0 * r, -r, -r]) {
            assert!((g - w).abs() < 1e-5, "{got:?}");
        }
        assert!(order_scores(&[], &[], &[], 0.5, 0.5).is_empty());
    }

    /// **A file's index score is its best section's rate**: sections read 1 of
    /// 10 and 4 of 20 score 0.2; a file nothing was read of is below all.
    #[test]
    fn a_files_index_score_is_its_best_sections() {
        let read = |hits, offered| IndexReading { hits, offered };
        assert_eq!(
            index_scores(&[vec![read(1, 10), read(4, 20)], Vec::new()]),
            vec![0.2, f32::NEG_INFINITY]
        );
    }

    /// **A file with no reverse reading is cut alone.** Read files only, as
    /// before: reverse 1, 3 with an even prior standardise to −1 and 1 (mean
    /// 2, spread 1) and the cut at 0 keeps the second. A file of reverse −∞
    /// ahead of them reads −∞ and leaves those two at −1 and 1 and the cut
    /// the same file. With unequal priors at weight 1, the read files' scores
    /// are to the bit what they are without the unread file, whatever its
    /// prior.
    #[test]
    fn a_file_with_no_reverse_reading_is_cut_alone() {
        let read = cut_scores(&[1.0, 3.0], &[0.0, 0.0], 0.5);
        assert_eq!(read, vec![-1.0, 1.0]);
        assert_eq!(cut(&read, 0.0), vec![1]);

        let z = cut_scores(&[f32::NEG_INFINITY, 1.0, 3.0], &[0.0, 0.0, 0.0], 0.5);
        assert_eq!(z, vec![f32::NEG_INFINITY, -1.0, 1.0]);
        assert_eq!(cut(&z, 0.0), vec![2]);

        let without = cut_scores(&[0.0, 0.0, 3.0], &[3.0, 0.0, 0.0], 1.0);
        let with = cut_scores(
            &[f32::NEG_INFINITY, 0.0, 0.0, 3.0],
            &[7.0, 3.0, 0.0, 0.0],
            1.0,
        );
        assert_eq!(with[0], f32::NEG_INFINITY);
        assert_eq!(with[1..], without[..]);
        assert_eq!(cut(&with, 0.0), vec![1, 3]);
        assert_eq!(cut(&without, 0.0), vec![0, 2]);
    }

    /// **A kept file phase 3 did not read is ordered last.** Read files
    /// only, as before: forward 0, 2 with even cut scores and sizes
    /// standardise to −1 and 1. A file of forward −∞ ahead of them reads −∞,
    /// leaves those two at −1 and 1 and goes last. With unequal cut scores
    /// and sizes at weights 1, the read files' scores are to the bit what
    /// they are without the unread file, whatever its cut score and size; at
    /// both weights 0 the scores are the forward scores, and it is last too.
    #[test]
    fn an_unread_file_is_ordered_last() {
        let read = order_scores(&[0.0, 2.0], &[0.0; 2], &[0.0; 2], 0.5, 0.5);
        assert_eq!(read, vec![-1.0, 1.0]);
        assert_eq!(best_first(&read), vec![1, 0]);

        let s = order_scores(
            &[f32::NEG_INFINITY, 0.0, 2.0],
            &[0.0; 3],
            &[0.0; 3],
            0.5,
            0.5,
        );
        assert_eq!(s, vec![f32::NEG_INFINITY, -1.0, 1.0]);
        assert_eq!(best_first(&s), vec![2, 1, 0]);

        let without = order_scores(
            &[0.0, 0.0, 3.0],
            &[3.0, 0.0, 0.0],
            &[0.0, 1.0, 2.0],
            1.0,
            1.0,
        );
        let with = order_scores(
            &[f32::NEG_INFINITY, 0.0, 0.0, 3.0],
            &[9.0, 3.0, 0.0, 0.0],
            &[5.0, 0.0, 1.0, 2.0],
            1.0,
            1.0,
        );
        assert_eq!(with[0], f32::NEG_INFINITY);
        assert_eq!(with[1..], without[..]);
        assert_eq!(best_first(&without), vec![0, 2, 1]);
        assert_eq!(best_first(&with), vec![1, 3, 2, 0]);

        let raw = order_scores(
            &[f32::NEG_INFINITY, 0.0, 2.0],
            &[0.0; 3],
            &[0.0; 3],
            0.0,
            0.0,
        );
        assert_eq!(best_first(&raw), vec![2, 1, 0]);
    }

    /// A section summary of one layer-head over `n` keys, every key's lse
    /// `lse` at every temperature.
    fn section(n: usize, lse: f32, tokens: usize) -> Attn {
        let mut a = Attn::empty(n, 1);
        a.lse.fill(lse);
        a.max.fill(0.0);
        a.tokens = tokens;
        a
    }

    /// **A file's lock is its best section's.**
    #[test]
    fn a_files_lock_is_its_best_sections() {
        assert_eq!(file_locks(&[3, 9, 0, 4], &[0, 0, 2, 1], 3), vec![9, 4, 0]);
    }

    /// **A file's lock is corrected for its sections**: sections score 1, 2,
    /// 3, 3 and 0; file 0 holds four of them, its best 3, file 1 one, also 3,
    /// and file 2 none. Three sections score below 3 and two tie it, so
    /// `F(3)` is 4/5. Uncorrected the two files tie; fully corrected file 0
    /// scores −ln(1 − 0.8⁴) and file 1 −ln(1 − 0.8), and file 1 ranks first.
    #[test]
    fn a_files_lock_is_corrected_for_its_sections() {
        let locks = [1, 2, 3, 3, 0];
        let files = [0, 0, 0, 1, 0];
        let raw = file_locks_corrected(&locks, &files, 3, 0.0);
        assert_eq!(raw[0], raw[1]);
        assert_eq!(raw[0], -(1.0 - 0.8f64).ln());
        let full = file_locks_corrected(&locks, &files, 3, 1.0);
        assert_eq!(full[0], -(1.0 - 0.8f64.powf(4.0)).ln());
        assert_eq!(full[1], -(1.0 - 0.8f64).ln());
        assert_eq!(full[2], f64::NEG_INFINITY);
        assert_eq!(best_first(&full), vec![1, 0, 2]);
    }

    /// **Best first, a tie by index.**
    #[test]
    fn best_first_breaks_a_tie_by_index() {
        assert_eq!(best_first(&[2u32, 5, 2, 7]), vec![3, 1, 0, 2]);
        assert_eq!(best_first(&[0.5f32, 0.5]), vec![0, 1]);
    }

    /// **A density is the lse less ln tokens, over the temperature**: lse 3
    /// over 4 tokens at ×8 is (3 − ln 4) / 8.
    #[test]
    fn a_density_is_free_of_length_and_temperature() {
        let d = densities(&section(2, 3.0, 4), REVERSE_TEMP, 0);
        assert_eq!(d, vec![(3.0 - 4f32.ln()) / 8.0; 2]);
    }

    /// **A file's reverse score is its best section's**: sections of lse 1
    /// and 5 over 1 token each read (5 − 0) / 8 at ×8.
    #[test]
    fn a_files_reverse_score_is_its_best_sections() {
        let (a, b) = (section(3, 1.0, 1), section(3, 5.0, 1));
        assert_eq!(
            reverse_scores(&[vec![&a, &b]], REVERSE_TEMP, &[0]),
            vec![0.625]
        );
        assert_eq!(
            reverse_scores(&[Vec::new()], REVERSE_TEMP, &[0]),
            vec![f32::NEG_INFINITY]
        );
    }

    /// **Standardised scores and the cut**: 1, 2, 3, 6 have mean 3 and spread
    /// √3.5; only 6 stands above the mean, so a cut at 0.25 keeps it alone,
    /// and one at 0 keeps 3 too, standing at the mean.
    #[test]
    fn the_cut_keeps_what_stands_a_spread_above() {
        let z = standardised(&[1.0, 2.0, 3.0, 6.0]);
        let sd = 3.5f32.sqrt();
        assert!((z[3] - 3.0 / sd).abs() < 1e-6);
        assert_eq!(cut(&z, 0.25), vec![3]);
        assert_eq!(cut(&z, 0.0), vec![2, 3]);
    }

    /// **A layer set's heads read in order.**
    #[test]
    fn a_layer_sets_heads_read_in_order() {
        assert_eq!(layer_heads(&[1, 2], 2), vec![2, 3, 4, 5]);
    }

    /// **The lock's best go first**: with 6 shortlisted and phase 3's order
    /// 4, 1, 3 over the kept, a reserve of 2 places 0 and 1 first — 0 though
    /// the cut dropped it — then 4 and 3; a reserve of none is phase 3's
    /// order; a reserve past the shortlist is the whole shortlist.
    #[test]
    fn the_locks_best_go_first() {
        assert_eq!(lock_first(&[4, 1, 3], 2, 6), vec![0, 1, 4, 3]);
        assert_eq!(lock_first(&[4, 1, 3], 0, 6), vec![4, 1, 3]);
        assert_eq!(lock_first(&[1], 9, 3), vec![0, 1, 2]);
    }

    /// **A budget takes files in order, passing over one too large for what
    /// remains**: files of 10, 55, 20 and 30 tokens, best first, into 60
    /// tokens take the 10, pass the 55, take the 20 and the 30.
    #[test]
    fn a_budget_passes_over_a_file_too_large() {
        let tokens = [10, 55, 20, 30];
        assert_eq!(fill(&[0, 1, 2, 3], &tokens, usize::MAX, 60), vec![0, 2, 3]);
        assert_eq!(fill(&[0, 1, 2, 3], &tokens, 2, usize::MAX), vec![0, 1]);
        assert_eq!(fill(&[1, 0], &tokens, usize::MAX, 40), vec![0]);
        assert!(fill(&[], &tokens, 3, 100).is_empty());
    }
}
