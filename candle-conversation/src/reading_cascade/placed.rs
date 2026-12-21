//! Which pieces of a prompt are placed, which of them the cascade corrects,
//! which dims of a head never rotate, and a section's rows read off its
//! chunks head by head.

use crate::{ChunkValues, PieceKind};

/// Whether a piece of a prompt is placed: K/V spliced in from a sealed
/// section. Glue, the conversation's own turns and the reader's text are
/// live.
pub fn placed(kind: PieceKind) -> bool {
    kind == PieceKind::Section
}

/// The prompt's pieces the cascade corrects: every placed piece but the
/// first. The first section opens the prompt and was sealed behind exactly
/// what it is read behind, so its stored K/V is the K/V a fresh prefill
/// writes, and it is read as stored.
pub fn corrected(kinds: &[PieceKind]) -> Vec<usize> {
    (0..kinds.len())
        .filter(|&i| placed(kinds[i]))
        .skip(1)
        .collect()
}

/// Whether each dim of a head of `head_dim` never rotates, `pairs` rotary
/// pairs in the kernels' half-split order (pair `i` is dims `i` and
/// `i + head_dim / 2`).
pub fn flat_dims(pairs: usize, head_dim: usize) -> Vec<bool> {
    let half = head_dim / 2;
    (0..head_dim).map(|d| d % half >= pairs).collect()
}

/// A section's rows per head, `[head][token·d]`, over chunks `range`.
pub fn section_rows(
    chunks: &[ChunkValues],
    (first, end): (usize, usize),
    n_kv_head: usize,
    head_dim: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut rows = vec![Vec::new(); n_kv_head];
    for c in first..end {
        let chunk = chunks
            .get(c)
            .ok_or_else(|| anyhow::anyhow!("chunk {c} of {}", chunks.len()))?;
        anyhow::ensure!(
            chunk.values.len() == n_kv_head * chunk.tokens * head_dim,
            "chunk {c}: {} values for {n_kv_head} heads × {} tokens × {head_dim}",
            chunk.values.len(),
            chunk.tokens
        );
        for (h, out) in rows.iter_mut().enumerate() {
            let at = h * chunk.tokens * head_dim;
            out.extend_from_slice(&chunk.values[at..at + chunk.tokens * head_dim]);
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The first placed piece is read as stored, wherever it stands.**
    #[test]
    fn the_first_section_is_not_corrected() {
        use PieceKind::{Glue, Section, Turn};
        assert_eq!(
            corrected(&[Glue, Section, Section, Turn, Section]),
            vec![2, 4]
        );
        assert_eq!(corrected(&[Section]), Vec::<usize>::new());
        assert_eq!(corrected(&[Turn, Glue]), Vec::<usize>::new());
    }

    /// **The flat dims are past the pairs in each half**: the 2 rotary
    /// pairs of a head of 8 rotate dims 0, 1, 4 and 5.
    #[test]
    fn the_flat_dims_are_past_the_pairs_in_each_half() {
        assert_eq!(
            flat_dims(2, 8),
            vec![false, false, true, true, false, false, true, true]
        );
    }

    /// **A section's rows are read head-major from each chunk**: two heads
    /// of dim 1 over a chunk of 2 tokens and one of 1, then a chunk whose
    /// values do not fill its heads refused.
    #[test]
    fn a_sections_rows_are_read_head_major() {
        let chunk = |tokens: usize, values: Vec<f32>| ChunkValues { tokens, values };
        let chunks = [chunk(2, vec![1., 2., 10., 20.]), chunk(1, vec![3., 30.])];
        assert_eq!(
            section_rows(&chunks, (0, 2), 2, 1).unwrap(),
            vec![vec![1., 2., 3.], vec![10., 20., 30.]]
        );
        assert!(section_rows(&[chunk(2, vec![1., 2., 3.])], (0, 1), 2, 1).is_err());
        assert!(section_rows(&chunks, (0, 3), 2, 1).is_err());
    }
}
