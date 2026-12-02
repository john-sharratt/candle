//! A reading's record over a set of questions: how many put the answer first,
//! in the top 5 and in the top 10, and the mean reciprocal rank.

/// One reading's ranks over the questions, summed up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Record {
    pub top1: usize,
    pub top5: usize,
    pub top10: usize,
    /// The mean of `1 / rank`.
    pub mrr: f64,
}

impl Record {
    /// The record of `ranks`, one a question, each from 1.
    pub fn of(ranks: &[usize]) -> Record {
        let within = |k: usize| ranks.iter().filter(|&&r| r <= k).count();
        Record {
            top1: within(1),
            top5: within(5),
            top10: within(10),
            mrr: ranks.iter().map(|&r| 1.0 / r as f64).sum::<f64>() / ranks.len().max(1) as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Ranks 1, 3, 7 and 20 are one first, two in the top 5, three in the
    /// top 10**, and a mean reciprocal rank of (1 + ⅓ + 1/7 + 1/20) / 4.
    #[test]
    fn a_record_counts_each_cut_and_the_mean_reciprocal_rank() {
        let r = Record::of(&[1, 3, 7, 20]);
        assert_eq!((r.top1, r.top5, r.top10), (1, 2, 3));
        assert_eq!(r.mrr, (1.0 + 1.0 / 3.0 + 1.0 / 7.0 + 1.0 / 20.0) / 4.0);
        assert_eq!(Record::of(&[]).mrr, 0.0);
    }
}
