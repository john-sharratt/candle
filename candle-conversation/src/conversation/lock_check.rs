//! A section's phase-lock score recomputed on the host, from the same rows and
//! records the kernel scored and the spreads it measured — what the lock-score
//! route checks its launches against (`sig_v2::lock_score`, the reference the
//! kernel is held to exactly).
//!
//! The readings are the kernel's arithmetic: each head's integer dot product,
//! times the probe's and the record's scales for that head, the heads added
//! ([`scaled`]). Given the kernel's spreads, every later step is integer
//! arithmetic, so a score that differs by one level is a fault, not rounding.
//!
//! The spreads themselves are checked apart ([`host_spread`]): one row's
//! standard deviation at each layer over the whole pool, measured on the host,
//! beside the kernel's. A spread the kernel overstates shrinks every level and
//! drops locks below θ while every score still agrees with the reference.

use rayon::prelude::*;

use crate::provenance::sig_v2::dot::scaled;
use crate::provenance::sig_v2::lock_score::{section_score, RowStats, THETA};
use crate::provenance::sig_v2::{ProbeRows, SigParams, SigRecord, SIG_LAYERS};

/// `row`'s spread at each signed layer over every record of `pool`, as
/// [`RowStats::mean_sd`] measures it.
pub fn host_spread(params: &SigParams, row: &ProbeRows, pool: &[Vec<SigRecord>]) -> [f32; 3] {
    let empty = || [RowStats::default(); SIG_LAYERS];
    let stats = pool
        .par_iter()
        .map(|recs| {
            let mut s = empty();
            for rec in recs {
                for (l, st) in s.iter_mut().enumerate() {
                    st.add(scaled(params, row, rec, l));
                }
            }
            s
        })
        .reduce(empty, |mut a, b| {
            for (x, y) in a.iter_mut().zip(&b) {
                x.merge(y);
            }
            a
        });
    stats.map(|s| s.mean_sd().1)
}

/// The score of `recs`, one section's records, for a question of `rows`,
/// levelled by `sd` — the kernel's spreads for these rows, `[row × 3 +
/// layer]`.
pub fn reference_score(
    params: &SigParams,
    rows: &[ProbeRows],
    recs: &[SigRecord],
    sd: &[f32],
) -> u32 {
    let n_q = rows.len();
    let x: Vec<Vec<f32>> = (0..SIG_LAYERS)
        .map(|l| {
            recs.iter()
                .flat_map(|rec| rows.iter().map(move |row| scaled(params, row, rec, l)))
                .collect()
        })
        .collect();
    let sds: Vec<Vec<f32>> = (0..SIG_LAYERS)
        .map(|l| (0..n_q).map(|i| sd[i * SIG_LAYERS + l]).collect())
        .collect();
    section_score(
        [&x[0], &x[1], &x[2]],
        n_q,
        [&sds[0], &sds[1], &sds[2]],
        THETA,
    )
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::*;
    use crate::provenance::sig_v2::models::qwen4exp;
    use crate::provenance::sig_v2::record::LEVELS_AT;
    use crate::provenance::sig_v2::stored_rows;

    /// A record whose signs and levels are a pseudo-random pattern of `seed`,
    /// scales 1.
    fn record(seed: u64) -> SigRecord {
        let mut r = SigRecord::default();
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for b in &mut r.0[LEVELS_AT..] {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = s as u8;
        }
        // The levels and signs are the pattern; the header's scale bytes
        // are one value for every token.
        r.0[0] = 128;
        r.0[1..7].fill(128);
        r
    }

    /// **The question read in its own order locks; read backwards it does
    /// not**: a section of the question's own records, in order, holds the
    /// diagonal the filter keeps, and the same records reversed put it on the
    /// anti-diagonal, which the filter takes away — so the readings are laid
    /// out section token by question token, as the kernel lays them.
    #[test]
    fn a_section_locks_on_the_question_in_its_own_order_only() {
        let params = qwen4exp::params();
        let recs: Vec<SigRecord> = (0..24).map(record).collect();
        let rows: Vec<ProbeRows> = recs.iter().map(|r| stored_rows(&params, r)).collect();
        // A spread of a few hundred: a self-match reads in the hundreds of
        // spreads, every mismatch near none.
        let sd = vec![200.0f32; rows.len() * SIG_LAYERS];
        let forward = reference_score(&params, &rows, &recs, &sd);
        let mut backwards = recs.clone();
        backwards.reverse();
        let reversed = reference_score(&params, &rows, &backwards, &sd);
        assert!(forward > 0, "the question's own order locks");
        assert_eq!(reversed, 0, "reversed, the lock is on the anti-diagonal");
    }

    /// **A row's spread is its readings' over the whole pool**, split however
    /// the pool's sections are: one section of four records against the same
    /// four split two and two.
    #[test]
    fn a_rows_spread_is_over_the_whole_pool() {
        let params = qwen4exp::params();
        let recs: Vec<SigRecord> = (0..4).map(record).collect();
        let row = stored_rows(&params, &record(99));
        let whole = host_spread(&params, &row, slice::from_ref(&recs));
        let split = host_spread(&params, &row, &[recs[..2].to_vec(), recs[2..].to_vec()]);
        let mut want = [RowStats::default(); SIG_LAYERS];
        for rec in &recs {
            for (l, st) in want.iter_mut().enumerate() {
                st.add(scaled(&params, &row, rec, l));
            }
        }
        assert_eq!(whole, want.map(|s| s.mean_sd().1));
        assert_eq!(split, whole);
    }

    /// **A section shorter than the filter scores nothing.**
    #[test]
    fn a_section_shorter_than_the_filter_scores_nothing() {
        let params = qwen4exp::params();
        let recs: Vec<SigRecord> = (0..4).map(record).collect();
        let rows: Vec<ProbeRows> = (0..24).map(|i| stored_rows(&params, &record(i))).collect();
        let sd = vec![200.0f32; rows.len() * SIG_LAYERS];
        assert_eq!(reference_score(&params, &rows, &recs, &sd), 0);
    }
}
