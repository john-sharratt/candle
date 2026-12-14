//! The two dense solves the reading adapter's fit needs, on matrices of one
//! head's width (256 for Qwen4-35B): a Cholesky solve of the ridge system and a
//! symmetric eigendecomposition for the reduced rank. Row-major `f64`, on the
//! host — at this size neither is worth a device round trip.

/// The lower Cholesky factor `L` of the symmetric positive-definite `a`
/// (`d × d`), `a = L·Lᵀ`. Refused when `a` is not positive definite.
pub fn cholesky(a: &[f64], d: usize) -> anyhow::Result<Vec<f64>> {
    anyhow::ensure!(a.len() == d * d, "{} values for a {d}×{d} matrix", a.len());
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| l[i * d + k] * l[j * d + k]).sum();
            if i == j {
                let pivot = a[i * d + i] - dot;
                anyhow::ensure!(pivot > 0.0, "not positive definite: pivot {i} is {pivot}");
                l[i * d + i] = pivot.sqrt();
            } else {
                l[i * d + j] = (a[i * d + j] - dot) / l[j * d + j];
            }
        }
    }
    Ok(l)
}

/// `X` with `L·Lᵀ·X = B`, `L` from [`cholesky`], `B` and `X` `d × m`.
pub fn cholesky_solve(l: &[f64], d: usize, b: &[f64], m: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    for col in 0..m {
        // Forward: L·z = b.
        for i in 0..d {
            let dot: f64 = (0..i).map(|k| l[i * d + k] * x[k * m + col]).sum();
            x[i * m + col] = (x[i * m + col] - dot) / l[i * d + i];
        }
        // Back: Lᵀ·x = z.
        for i in (0..d).rev() {
            let dot: f64 = (i + 1..d).map(|k| l[k * d + i] * x[k * m + col]).sum();
            x[i * m + col] = (x[i * m + col] - dot) / l[i * d + i];
        }
    }
    x
}

/// The eigenvalues of the symmetric `a` (`d × d`), largest first, and the
/// eigenvectors as the columns of a row-major `d × d`, in the same order.
/// Cyclic Jacobi: exact to rounding, and plenty fast at a head's width.
pub fn symmetric_eigen(a: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    let total: f64 = a.iter().map(|x| x * x).sum();
    for _sweep in 0..64 {
        let off: f64 = (0..d)
            .flat_map(|p| (p + 1..d).map(move |q| (p, q)))
            .map(|(p, q)| a[p * d + q] * a[p * d + q])
            .sum();
        if off <= 1e-30 * total {
            break;
        }
        for p in 0..d {
            for q in p + 1..d {
                let apq = a[p * d + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * d + q] - a[p * d + p]) / (2.0 * apq);
                let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..d {
                    let (kp, kq) = (a[k * d + p], a[k * d + q]);
                    a[k * d + p] = c * kp - s * kq;
                    a[k * d + q] = s * kp + c * kq;
                }
                for k in 0..d {
                    let (pk, qk) = (a[p * d + k], a[q * d + k]);
                    a[p * d + k] = c * pk - s * qk;
                    a[q * d + k] = s * pk + c * qk;
                }
                for k in 0..d {
                    let (kp, kq) = (v[k * d + p], v[k * d + q]);
                    v[k * d + p] = c * kp - s * kq;
                    v[k * d + q] = s * kp + c * kq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| a[j * d + j].total_cmp(&a[i * d + i]));
    let values = order.iter().map(|&i| a[i * d + i]).collect();
    let mut vectors = vec![0.0; d * d];
    for (col, &i) in order.iter().enumerate() {
        for k in 0..d {
            vectors[k * d + col] = v[k * d + i];
        }
    }
    (values, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The factor and the solve are exact on an integer system.**
    #[test]
    fn cholesky_solves_exactly() {
        let a = [4.0, 2.0, 2.0, 2.0];
        let l = cholesky(&a, 2).unwrap();
        assert_eq!(l, vec![2.0, 0.0, 1.0, 1.0]);
        // 4x + 2y = 8, 2x + 2y = 6; and a second column 4x + 2y = 2, 2x + 2y = 2.
        let x = cholesky_solve(&l, 2, &[8.0, 2.0, 6.0, 2.0], 2);
        assert_eq!(x, vec![1.0, 0.0, 2.0, 1.0]);
    }

    /// **A matrix that is not positive definite is refused.**
    #[test]
    fn an_indefinite_matrix_is_refused() {
        assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2).is_err());
        assert!(cholesky(&[1.0, 0.0], 2).is_err());
    }

    /// **A diagonal matrix is its own decomposition**, largest first.
    #[test]
    fn a_diagonal_matrix_sorts_its_diagonal() {
        let (values, vectors) = symmetric_eigen(&[1.0, 0.0, 0.0, 3.0], 2);
        assert_eq!(values, vec![3.0, 1.0]);
        assert_eq!(vectors, vec![0.0, 1.0, 1.0, 0.0]);
    }

    /// **A coupled pair rotates onto its eigenvectors**: `[[2,1],[1,2]]` has
    /// 3 along (1,1) and 1 along (1,−1).
    #[test]
    fn a_coupled_pair_finds_its_eigenvectors() {
        let (values, vectors) = symmetric_eigen(&[2.0, 1.0, 1.0, 2.0], 2);
        assert!((values[0] - 3.0).abs() < 1e-12 && (values[1] - 1.0).abs() < 1e-12);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        // Column 0 along (1,1), column 1 along (1,−1), each up to sign.
        assert!((vectors[0].abs() - h).abs() < 1e-12 && (vectors[2] - vectors[0]).abs() < 1e-12);
        assert!((vectors[1].abs() - h).abs() < 1e-12 && (vectors[3] + vectors[1]).abs() < 1e-12);
    }
}
