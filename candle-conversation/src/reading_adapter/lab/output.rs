//! A form's output reduced to the directions it reaches with the most energy
//! (`docs/kv_reading_adapter.md` §5.3): what a narrow accumulator in the
//! attention kernels could carry. A least-squares map restricted to the span
//! of an orthonormal basis `B` (`d × R`) is the full map projected onto it,
//! `W·B·Bᵀ`, so `B` is taken as the top `R` eigenvectors of the map's output
//! energy over the fitting rows, `Wᵀ·G·W`.

use super::super::linalg::symmetric_eigen;

/// The orthonormal basis of the top `r_out` output directions of `energy`
/// (`d × d`): `d × r_out`, row-major.
pub fn output_basis(energy: &[f64], d: usize, r_out: usize) -> Vec<f64> {
    let r_out = r_out.min(d);
    let (_, vectors) = symmetric_eigen(energy, d);
    let mut out = vec![0.0; d * r_out];
    for i in 0..d {
        out[i * r_out..(i + 1) * r_out].copy_from_slice(&vectors[i * d..i * d + r_out]);
    }
    out
}

/// `w` (`q × d`) with its output projected onto `basis` (`d × r_out`):
/// `w·B·Bᵀ`.
pub fn project_output(w: &[f64], q: usize, d: usize, basis: &[f64], r_out: usize) -> Vec<f64> {
    let mut wb = vec![0.0; q * r_out];
    for i in 0..q {
        for j in 0..d {
            let wij = w[i * d + j];
            if wij != 0.0 {
                for k in 0..r_out {
                    wb[i * r_out + k] += wij * basis[j * r_out + k];
                }
            }
        }
    }
    let mut out = vec![0.0; q * d];
    for i in 0..q {
        for j in 0..d {
            out[i * d + j] = (0..r_out)
                .map(|k| wb[i * r_out + k] * basis[j * r_out + k])
                .sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The basis is the energy's top direction**: energy only on the
    /// second axis keeps that axis.
    #[test]
    fn the_basis_is_the_top_direction() {
        let basis = output_basis(&[1.0, 0.0, 0.0, 9.0], 2, 1);
        assert_eq!(basis.len(), 2);
        assert!(basis[0].abs() < 1e-12 && (basis[1].abs() - 1.0).abs() < 1e-12);
    }

    /// **Projecting keeps the kept direction and drops the rest**: a map to
    /// (3, 4) onto the second axis is (0, 4).
    #[test]
    fn projecting_keeps_the_kept_direction() {
        let out = project_output(&[3.0, 4.0], 1, 2, &[0.0, 1.0], 1);
        assert_eq!(out, vec![0.0, 4.0]);
    }

    /// **A full basis changes nothing.**
    #[test]
    fn a_full_basis_changes_nothing() {
        let w = [1.0, -2.0, 0.5, 3.0];
        let out = project_output(&w, 2, 2, &[1.0, 0.0, 0.0, 1.0], 2);
        assert_eq!(out, w.to_vec());
    }
}
