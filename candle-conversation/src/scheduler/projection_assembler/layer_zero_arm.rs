//! The first KV layer's pass shaped by a reading arm
//! ([`crate::reading_adapter::arm`]): where its state starts over, how deep
//! each row lies in its section, two passes stitched by that depth, and a
//! pass's flat dims put through a block format.

use crate::reading_adapter::arm::{quantize_roundtrip, Quant};

/// The rows of `starts` (each placed section's first) at which the file
/// changes: the first section's, and each whose file is not the one before
/// it's.
pub(super) fn file_restarts(starts: &[usize], files: &[String]) -> Vec<usize> {
    starts
        .iter()
        .zip(files)
        .enumerate()
        .filter(|(i, (_, f))| *i == 0 || files[i - 1] != **f)
        .map(|(_, (&s, _))| s)
        .collect()
}

/// Each of `rows` rows' depth into its section: rows since the last of
/// `starts` at or before it; `None` for a row ahead of every section.
pub(super) fn row_depths(rows: usize, starts: &[usize]) -> Vec<Option<usize>> {
    let mut out = Vec::with_capacity(rows);
    let mut at = 0usize;
    let mut current: Option<usize> = None;
    for r in 0..rows {
        while at < starts.len() && starts[at] <= r {
            current = Some(starts[at]);
            at += 1;
        }
        out.push(current.map(|s| r - s));
    }
    out
}

/// Per head `[row·head_dim]`: each row from `head` where it lies fewer than
/// `rows` deep in its section, from `tail` otherwise and ahead of every
/// section.
pub(super) fn stitch_by_depth(
    head: &[Vec<f32>],
    tail: &[Vec<f32>],
    depths: &[Option<usize>],
    rows: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    head.iter()
        .zip(tail)
        .map(|(h, t)| {
            let mut out = t.clone();
            for (r, depth) in depths.iter().enumerate() {
                if depth.is_some_and(|d| d < rows) {
                    let at = r * head_dim;
                    out[at..at + head_dim].copy_from_slice(&h[at..at + head_dim]);
                }
            }
            out
        })
        .collect()
}

/// Each row's flat dims (`flat` true), in head-dim order, through `quant` in
/// runs of 32; its rotary pairs untouched.
pub(super) fn quantize_flat(rows: &mut [Vec<f32>], flat: &[bool], head_dim: usize, quant: Quant) {
    let dims: Vec<usize> = (0..head_dim).filter(|&d| flat[d]).collect();
    let mut run = vec![0f32; dims.len()];
    for head in rows.iter_mut() {
        for row in head.chunks_mut(head_dim) {
            for (j, &d) in dims.iter().enumerate() {
                run[j] = row[d];
            }
            quantize_roundtrip(&mut run, quant);
            for (j, &d) in dims.iter().enumerate() {
                row[d] = run[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A file's run of sections restarts once**: sections at rows 10, 20,
    /// 30, 40 of files a, a, b, a restart at 10, 30 and 40.
    #[test]
    fn a_files_run_restarts_once() {
        let files = ["a", "a", "b", "a"].map(String::from);
        assert_eq!(file_restarts(&[10, 20, 30, 40], &files), vec![10, 30, 40]);
        assert_eq!(file_restarts(&[], &[]), Vec::<usize>::new());
    }

    /// **A row's depth counts from its section's first row**: sections at 2
    /// and 4 of 6 rows — rows 0 and 1 ahead of both.
    #[test]
    fn a_rows_depth_counts_from_its_section() {
        assert_eq!(
            row_depths(6, &[2, 4]),
            vec![None, None, Some(0), Some(1), Some(0), Some(1)]
        );
    }

    /// **A section's head rows take the head pass**: one head of dim 1, rows
    /// at depths none, 0, 1, 0 with a head of 1 row — rows 1 and 3 from the
    /// head pass.
    #[test]
    fn the_head_rows_take_the_head_pass() {
        let head = vec![vec![1., 2., 3., 4.]];
        let tail = vec![vec![10., 20., 30., 40.]];
        let depths = [None, Some(0), Some(1), Some(0)];
        assert_eq!(
            stitch_by_depth(&head, &tail, &depths, 1, 1),
            vec![vec![10., 2., 30., 4.]]
        );
    }

    /// **Only the flat dims are quantized**: one row of 4 dims, dims 1 and 3
    /// flat, Q4_0 over [−16, 3] (scale 2: −16, 4); the rotary dims' 0.3 and
    /// 0.7 kept.
    #[test]
    fn only_the_flat_dims_are_quantized() {
        let mut rows = vec![vec![0.3, -16.0, 0.7, 3.0]];
        quantize_flat(&mut rows, &[false, true, false, true], 4, Quant::Q4_0);
        assert_eq!(rows, vec![vec![0.3, -16.0, 0.7, 4.0]]);
    }
}
