//! End-to-end hit rates of a selection formula over a cut's candidates.
//!
//! Each question has candidates — the files phase 1 ranked inside the cut —
//! and answer files. A formula orders the candidates; the question is a hit
//! at `n` when an answer file is among the first `n`. An answer the cut left
//! out cannot be selected, so the rates are over every question, cut or not
//! (`docs/results/provenance_rerank_2026-12-01.md` §3).
//!
//! Formulas combine features by reciprocal rank fusion: each feature ranks
//! the candidates on its own, and a candidate scores Σ 1 / (k + rank).

/// One candidate file of one question.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub answer: bool,
    /// Each feature's value, higher better.
    pub features: Vec<f32>,
}

/// The reciprocal-rank-fusion constant.
pub const RRF_K: f32 = 60.0;

/// Each candidate's 1-based rank by feature `f`, ties in candidate order.
pub fn ranks_by(cands: &[Candidate], f: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|&a, &b| cands[b].features[f].total_cmp(&cands[a].features[f]));
    let mut out = vec![0; cands.len()];
    for (r, i) in order.into_iter().enumerate() {
        out[i] = r + 1;
    }
    out
}

/// Each candidate's fused score over `features`.
pub fn fused(cands: &[Candidate], features: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; cands.len()];
    for &f in features {
        for (o, r) in out.iter_mut().zip(ranks_by(cands, f)) {
            *o += 1.0 / (RRF_K + r as f32);
        }
    }
    out
}

/// The share of `questions` with an answer in the fused top `n`, for each
/// `n` of `at`.
pub fn hit_rates(questions: &[Vec<Candidate>], features: &[usize], at: &[usize]) -> Vec<f32> {
    let mut hits = vec![0usize; at.len()];
    for cands in questions {
        let scores = fused(cands, features);
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let first = order.iter().position(|&i| cands[i].answer);
        for (h, &n) in hits.iter_mut().zip(at) {
            if first.is_some_and(|p| p < n) {
                *h += 1;
            }
        }
    }
    hits.iter()
        .map(|&h| h as f32 / questions.len().max(1) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(answer: bool, features: &[f32]) -> Candidate {
        Candidate {
            answer,
            features: features.to_vec(),
        }
    }

    /// **Ranks are 1-based, best first, ties in candidate order.**
    #[test]
    fn ranks_are_best_first() {
        let cands = [c(false, &[0.5]), c(false, &[0.9]), c(false, &[0.5])];
        assert_eq!(ranks_by(&cands, 0), vec![2, 1, 3]);
    }

    /// **Fusion sums reciprocal ranks**, which are convex: a candidate first
    /// on one feature and third on the other edges out one second on both
    /// (1/61 + 1/63 > 2/62).
    #[test]
    fn fusion_sums_reciprocal_ranks() {
        let cands = [
            c(false, &[3.0, 1.0]),
            c(true, &[2.0, 2.0]),
            c(false, &[1.0, 3.0]),
        ];
        let s = fused(&cands, &[0, 1]);
        assert_eq!(s[1], 2.0 / 62.0);
        assert_eq!(s[0], 1.0 / 61.0 + 1.0 / 63.0);
        assert!(s[0] > s[1]);
        // Over three questions: this one (its answer third, behind the two
        // that tie at 1/61 + 1/63), one with its answer first, one whose
        // answer the cut left out.
        let first = vec![c(true, &[3.0, 3.0]), c(false, &[1.0, 1.0])];
        let cut = vec![c(false, &[1.0, 1.0])];
        let q = vec![cands.to_vec(), first, cut];
        assert_eq!(
            hit_rates(&q, &[0, 1], &[1, 2, 3]),
            vec![1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0]
        );
    }
}
