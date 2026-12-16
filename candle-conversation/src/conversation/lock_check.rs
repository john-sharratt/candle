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
//!
//! The kernel reads each section as the tokens the lock's keep keeps, so the
//! host reads the same ones ([`kept_records`]).

use rayon::prelude::*;

use crate::provenance::gallery_arena::KeepMask;
use crate::provenance::sig_v2::dot::scaled;
use crate::provenance::sig_v2::lock_score::{
    best_run_at, levels, section_locks, RowStats, RunAt, LEVEL_MAX, THETA,
};
use crate::provenance::sig_v2::{ProbeRows, SigParams, SigRecord, SIG_LAYERS};

/// The records of `recs` that `mask` keeps, in order: a section as the lock
/// read it.
pub fn kept_records(recs: &[SigRecord], mask: &KeepMask) -> Vec<SigRecord> {
    recs.iter()
        .enumerate()
        .filter(|&(t, _)| mask.keeps(t))
        .map(|(_, r)| r.clone())
        .collect()
}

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

/// The reference's verdict on one section: its score, how many of its levels
/// sit at the clamp, ±[`LEVEL_MAX`] — readings so far from zero that the
/// filter sees them flat — and the same section scored in floats, unlevelled:
/// the readings over their spreads, the filter's mean `(D − A) / 7`, the
/// layers added, and the best run of pairs at 1 spread or more, in spreads.
/// The two read the same run: the float score is the integer's over the
/// levels a spread holds and 7, to rounding. `run` is where the integer
/// score's run lies.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub score: u32,
    pub run: RunAt,
    pub clamped: usize,
    pub float_score: f32,
}

/// [`Reference::float_score`]: `x` (`[layer]` of `[t][i]`) over its rows'
/// spreads, filtered, the layers added, the best run at θ 1.
fn float_score(x: &[Vec<f32>], n_q: usize, sd: &[Vec<f32>]) -> f32 {
    let f: Vec<Vec<f32>> = (0..SIG_LAYERS)
        .map(|l| {
            let z: Vec<f32> = x[l]
                .iter()
                .enumerate()
                .map(|(k, &v)| v / sd[l][k % n_q])
                .collect();
            float_filter(&z, n_q)
        })
        .collect();
    let w: Vec<f32> = (0..f[0].len())
        .map(|k| f[0][k] + f[1][k] + f[2][k])
        .collect();
    let n_t = w.len() / n_q.max(1);
    let mut best = 0f32;
    for d in 0..n_t + n_q.saturating_sub(1) {
        let mut sum = 0f32;
        for i in 0..n_q {
            let Some(t) = (d + i).checked_sub(n_q - 1) else {
                continue;
            };
            if t >= n_t {
                break;
            }
            let v = w[t * n_q + i];
            if v >= 1.0 {
                sum += v;
                best = best.max(sum);
            } else {
                sum = 0.0;
            }
        }
    }
    best
}

/// The filter in floats: `max(0, (D − A) / 7)` at each pair 3 from every
/// edge.
fn float_filter(z: &[f32], n_q: usize) -> Vec<f32> {
    const HALF: usize = 3;
    let n_t = z.len() / n_q.max(1);
    let mut f = vec![0f32; z.len()];
    if n_t <= 2 * HALF || n_q <= 2 * HALF {
        return f;
    }
    for t in HALF..n_t - HALF {
        for i in HALF..n_q - HALF {
            let (mut d, mut a) = (0f32, 0f32);
            for k in 0..=2 * HALF {
                d += z[(t + k - HALF) * n_q + i + k - HALF];
                a += z[(t + HALF - k) * n_q + i + k - HALF];
            }
            f[t * n_q + i] = ((d - a) / 7.0).max(0.0);
        }
    }
    f
}

/// The readings of `recs` against `rows`, `[layer]` of `[t][i]`, and the
/// spreads `sd` (`[row × 3 + layer]`) laid out `[layer]` of `[i]`.
fn readings_and_spreads(
    params: &SigParams,
    rows: &[ProbeRows],
    recs: &[SigRecord],
    sd: &[f32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let x: Vec<Vec<f32>> = (0..SIG_LAYERS)
        .map(|l| {
            recs.iter()
                .flat_map(|rec| rows.iter().map(move |row| scaled(params, row, rec, l)))
                .collect()
        })
        .collect();
    let sds: Vec<Vec<f32>> = (0..SIG_LAYERS)
        .map(|l| (0..rows.len()).map(|i| sd[i * SIG_LAYERS + l]).collect())
        .collect();
    (x, sds)
}

/// The summed locks of `recs`, one section's records, for a question of
/// `rows` levelled by `sd` (`[row × 3 + layer]`): `[t][i]`, what a run is
/// read from.
pub fn reference_locks(
    params: &SigParams,
    rows: &[ProbeRows],
    recs: &[SigRecord],
    sd: &[f32],
) -> Vec<i32> {
    let (x, sds) = readings_and_spreads(params, rows, recs, sd);
    section_locks(
        [&x[0], &x[1], &x[2]],
        rows.len(),
        [&sds[0], &sds[1], &sds[2]],
    )
}

/// The score of `recs`, one section's records, for a question of `rows`,
/// levelled by `sd` — the kernel's spreads for these rows, `[row × 3 +
/// layer]` — and weighted by `weights`, the launch's, `[row]`.
pub fn reference_score(
    params: &SigParams,
    rows: &[ProbeRows],
    recs: &[SigRecord],
    sd: &[f32],
    weights: &[f32],
) -> Reference {
    let n_q = rows.len();
    let (x, sds) = readings_and_spreads(params, rows, recs, sd);
    let clamped = (0..SIG_LAYERS)
        .map(|l| {
            levels(&x[l], n_q, &sds[l])
                .iter()
                .filter(|y| y.abs() == LEVEL_MAX)
                .count()
        })
        .sum();
    let locks = section_locks([&x[0], &x[1], &x[2]], n_q, [&sds[0], &sds[1], &sds[2]]);
    let run = best_run_at(&locks, n_q, THETA, weights);
    Reference {
        score: run.sum,
        run,
        clamped,
        float_score: float_score(&x, n_q, &sds),
    }
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::*;
    use crate::provenance::sig_v2::lock_score::LEVEL;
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
        let ones = vec![1.0f32; rows.len()];
        let forward = reference_score(&params, &rows, &recs, &sd, &ones);
        let mut backwards = recs.clone();
        backwards.reverse();
        let reversed = reference_score(&params, &rows, &backwards, &sd, &ones);
        assert!(forward.score > 0, "the question's own order locks");
        assert_eq!(forward.clamped, 0, "nothing near the clamp");
        let as_float = forward.score as f32 / LEVEL / 7.0;
        assert!(
            (forward.float_score - as_float).abs() <= 0.01 * as_float,
            "the float score {} is the integer's {as_float} to rounding",
            forward.float_score
        );
        assert!(
            reversed.score * 4 < forward.score,
            "reversed, the lock is on the anti-diagonal: {} against {}",
            reversed.score,
            forward.score
        );
    }

    /// **A reading far past the clamp is counted**: a spread a millionth of
    /// the readings' size puts every level at ±[`LEVEL_MAX`].
    #[test]
    fn levels_at_the_clamp_are_counted() {
        let params = qwen4exp::params();
        let recs: Vec<SigRecord> = (0..8).map(record).collect();
        let rows: Vec<ProbeRows> = recs.iter().map(|r| stored_rows(&params, r)).collect();
        let sd = vec![1e-6f32; rows.len() * SIG_LAYERS];
        let got = reference_score(&params, &rows, &recs, &sd, &vec![1.0; rows.len()]);
        assert!(got.clamped > 0);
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

    /// **A section as the lock read it is its kept records, in order**: of
    /// five, the first, third and fourth; every one under a mask of all.
    #[test]
    fn a_section_as_the_lock_read_it_is_its_kept_records() {
        let recs: Vec<SigRecord> = (0..5).map(record).collect();
        let mask = KeepMask::from_bools(&[true, false, true, true, false]);
        assert_eq!(
            kept_records(&recs, &mask),
            vec![recs[0].clone(), recs[2].clone(), recs[3].clone()]
        );
        assert_eq!(kept_records(&recs, &KeepMask::all(5)), recs);
    }

    /// **A section shorter than the filter scores nothing.**
    #[test]
    fn a_section_shorter_than_the_filter_scores_nothing() {
        let params = qwen4exp::params();
        let recs: Vec<SigRecord> = (0..4).map(record).collect();
        let rows: Vec<ProbeRows> = (0..24).map(|i| stored_rows(&params, &record(i))).collect();
        let sd = vec![200.0f32; rows.len() * SIG_LAYERS];
        let ones = vec![1.0f32; rows.len()];
        assert_eq!(reference_score(&params, &rows, &recs, &sd, &ones).score, 0);
    }
}
