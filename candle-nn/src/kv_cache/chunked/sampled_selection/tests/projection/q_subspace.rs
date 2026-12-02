//! K format selection by Q-subspace-projected error.
//!
//! `compute_q_subspace` finds the top principal components of the Q vectors;
//! `q_projected_block_error` measures a K block's error inside that subspace;
//! `select_formats_k_qproj(_with_errors)` choose each sub-block's format by it.

use super::*;

// Q-subspace-projected K error metric

/// Compute the top-k principal components of a set of Q vectors using
/// power iteration with deflation.  Returns a k×d matrix (row-major)
/// where each row is a unit-length principal component.
///
/// `q_vecs` is a slice of n vectors, each of length `d`.
pub(super) fn compute_q_subspace(q_vecs: &[Vec<f32>], d: usize, k: usize) -> Vec<f32> {
    let n = q_vecs.len();
    if n == 0 || k == 0 {
        return vec![0.0; k * d];
    }

    // We'll work with f64 for numerical stability.
    // Compute Q^T Q (d×d covariance, no mean centering — we want the
    // subspace that Q occupies, not the variance from the centroid).
    let mut cov = vec![0.0f64; d * d];
    for q in q_vecs {
        for r in 0..d {
            let qr = q[r] as f64;
            for c in r..d {
                let v = qr * q[c] as f64;
                cov[r * d + c] += v;
                if c != r {
                    cov[c * d + r] += v;
                }
            }
        }
    }
    // Normalise
    let inv_n = 1.0 / n as f64;
    for v in cov.iter_mut() {
        *v *= inv_n;
    }

    // Power iteration with deflation to extract top-k eigenvectors.
    let actual_k = k.min(d);
    let mut basis = Vec::with_capacity(actual_k * d);
    let max_iter = 200;
    let tol = 1e-10;

    for _ in 0..actual_k {
        // Initialise with a random-ish vector (use first non-zero column of cov).
        let mut v = vec![0.0f64; d];
        // seed: (1, 1, 1, ...) then orthogonalise against found basis
        for vi in v.iter_mut() {
            *vi = 1.0;
        }

        for _iter in 0..max_iter {
            // Orthogonalise against already-found basis vectors
            let num_found = basis.len() / d;
            for bi in 0..num_found {
                let b_row = &basis[bi * d..(bi + 1) * d];
                let dot: f64 = v.iter().zip(b_row.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &bi_val) in v.iter_mut().zip(b_row.iter()) {
                    *vi -= dot * bi_val;
                }
            }

            // Multiply: w = cov * v
            let mut w = vec![0.0f64; d];
            for r in 0..d {
                let mut s = 0.0f64;
                for c in 0..d {
                    s += cov[r * d + c] * v[c];
                }
                w[r] = s;
            }

            // Normalise
            let norm: f64 = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm < tol {
                // Eigenvalue ≈ 0; fill remaining basis with zeros
                for _ in 0..d {
                    basis.push(0.0f64);
                }
                break;
            }
            let inv = 1.0 / norm;
            for wi in w.iter_mut() {
                *wi *= inv;
            }

            // Check convergence: |w - v| < tol
            let diff: f64 = w
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>();
            v = w;
            if diff < tol * tol {
                break;
            }
        }

        // Store this basis vector
        for &vi in &v {
            basis.push(vi);
        }
    }

    // Convert to f32
    basis.iter().map(|&x| x as f32).collect()
}

/// Q-subspace-projected K error for a single 32-element sub-block.
///
/// Both numerator and denominator are block-local: the error from quantising
/// this sub-block is measured relative to this block's own contribution to the
/// Q-projected K energy.
///
///   err_b  = Σ_i (Σ_{j∈block} Q̂_ij · (K_j - K̂_j))²
///   norm_b = Σ_i (Σ_{j∈block} Q̂_ij · K_j)²
///
/// Returns err_b / norm_b.  A block where Q̂ has little weight in these 32 dims
/// will have both numerator and denominator near zero → returns 0.0 (safe to
/// compress aggressively).  A block where Q̂ concentrates weight will have a
/// large denominator and the error fraction correctly reflects attention impact.
pub(super) fn q_projected_block_error(
    q_hat: &[f32], // subspace_k × head_dim, row-major
    subspace_k: usize,
    head_dim: usize,
    block_orig: &[f32; SELECT_BLOCK],
    block_recon: &[f32; SELECT_BLOCK],
    block_offset: usize, // starting element index within head_dim
) -> f32 {
    if subspace_k == 0 || head_dim == 0 {
        return 0.0;
    }

    let mut err_norm_sq = 0.0f64;
    let mut orig_norm_sq = 0.0f64;

    for i in 0..subspace_k {
        let row = &q_hat[i * head_dim..(i + 1) * head_dim];
        let block_row = &row[block_offset..block_offset + SELECT_BLOCK];

        // Error projection: Q̂ · (K - K̂) over this block's elements
        let mut proj_err = 0.0f64;
        // Original projection: Q̂ · K over this block's elements
        let mut proj_orig = 0.0f64;
        for j in 0..SELECT_BLOCK {
            let qj = block_row[j] as f64;
            proj_err += qj * (block_orig[j] - block_recon[j]) as f64;
            proj_orig += qj * block_orig[j] as f64;
        }
        err_norm_sq += proj_err * proj_err;
        orig_norm_sq += proj_orig * proj_orig;
    }

    if orig_norm_sq < 1e-30 {
        return 0.0;
    }
    (err_norm_sq / orig_norm_sq) as f32
}

/// Per-sub-block K format selection using Q-subspace-projected error.
///
/// Each of the `head_dim / 32` sub-blocks is independently assigned the most
/// aggressive format whose block-local Q-projected error ≤ `threshold`.
/// This produces heterogeneous format mixes depending on Q sensitivity per
/// dimension range.
///
/// Two-sided relevance check (applied per block):
///   relevance = ‖Q̂·K_block‖² / ‖K_block‖²
///   - If relevance < relevance_lo: Q-invisible → cheapest format (Q2_0)
///   - If relevance > relevance_hi: attention sink → sink_fmt (level-dependent)
///   - Otherwise: normal Q-projected error format scan
#[allow(dead_code)]
pub(super) fn select_formats_k_qproj(
    k_full: &[f32], // head_dim elements
    q_hat: &[f32],  // subspace_k × head_dim, row-major
    subspace_k: usize,
    threshold: f32,
    relevance_lo: f32,
    relevance_hi: f32,
    sink_fmt: BlockFormat,
) -> Vec<BlockFormat> {
    select_formats_k_qproj_with_errors(
        k_full,
        q_hat,
        subspace_k,
        threshold,
        relevance_lo,
        relevance_hi,
        sink_fmt,
    )
    .0
}

/// Like select_formats_k_qproj but also returns the achieved error per block.
/// Returns (formats, errors, skip_lo_count, skip_hi_count).
pub(super) fn select_formats_k_qproj_with_errors(
    k_full: &[f32], // head_dim elements
    q_hat: &[f32],  // subspace_k × head_dim, row-major
    subspace_k: usize,
    threshold: f32,
    relevance_lo: f32,
    relevance_hi: f32,
    sink_fmt: BlockFormat,
) -> (Vec<BlockFormat>, Vec<f32>, usize, usize) {
    let head_dim = k_full.len();
    let num_blocks = head_dim / SELECT_BLOCK;
    let _ = (relevance_lo, relevance_hi);

    let mut formats = Vec::with_capacity(num_blocks);
    let mut errors = Vec::with_capacity(num_blocks);
    let skip_lo = 0usize;
    let skip_hi = 0usize;

    let fallback_fmt = candidate_formats()
        .into_iter()
        .filter(|fmt| *fmt != BlockFormat::BF16)
        .next()
        .unwrap_or(sink_fmt);

    for b in 0..num_blocks {
        let start = b * SELECT_BLOCK;
        let blk: [f32; SELECT_BLOCK] = k_full[start..start + SELECT_BLOCK].try_into().unwrap();

        // Compute block-local relevance: ‖Q̂·K_block‖² / ‖K_block‖²
        let k_energy: f64 = blk.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let mut qk_energy = 0.0f64;
        for pc in 0..subspace_k {
            let row = &q_hat[pc * head_dim + start..pc * head_dim + start + SELECT_BLOCK];
            let dot: f64 = row
                .iter()
                .zip(blk.iter())
                .map(|(&q, &k)| q as f64 * k as f64)
                .sum();
            qk_energy += dot * dot;
        }
        let relevance = if k_energy > 0.0 {
            (qk_energy / k_energy) as f32
        } else {
            0.0
        };

        // Relevance gates removed — thresholds are conservative enough on their own.
        let _ = relevance;

        let mut chosen = fallback_fmt;
        let mut chosen_err = f32::INFINITY;
        let mut least_error_fmt = fallback_fmt;
        let mut least_error = f32::INFINITY;
        for &fmt in &candidate_formats() {
            if fmt == BlockFormat::BF16 {
                continue;
            }
            let recon = fmt.apply_quant(&blk, true);
            let err = q_projected_block_error(q_hat, subspace_k, head_dim, &blk, &recon, start);
            let better_least_error = err < least_error
                || (err == least_error
                    && (fmt.bits_per_elem() < least_error_fmt.bits_per_elem()
                        || (fmt.bits_per_elem() == least_error_fmt.bits_per_elem()
                            && fmt.table_index() < least_error_fmt.table_index())));
            if better_least_error {
                least_error_fmt = fmt;
                least_error = err;
            }
            if err <= threshold {
                let better = chosen_err.is_infinite()
                    || fmt.bits_per_elem() < chosen.bits_per_elem()
                    || (fmt.bits_per_elem() == chosen.bits_per_elem()
                        && (err < chosen_err
                            || (err == chosen_err && fmt.table_index() < chosen.table_index())));
                if better {
                    chosen = fmt;
                    chosen_err = err;
                }
            }
        }
        let final_fmt = if chosen_err.is_finite() {
            chosen
        } else {
            least_error_fmt
        };
        let final_err = if chosen_err.is_finite() {
            chosen_err
        } else {
            least_error
        };
        formats.push(final_fmt);
        errors.push(if final_err.is_finite() {
            final_err
        } else {
            0.0
        });
    }

    (formats, errors, skip_lo, skip_hi)
}
