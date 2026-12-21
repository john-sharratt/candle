//! A reading slot's first KV layer given its corrected sections' K
//! (`docs/kv_placed_unmask.md` §12): the writes over a copy of the slot's
//! chunks.
//!
//! The slot's chunk windows hold its prompt's tokens in order, so row `r` of
//! the slot is row `r` of the prompt whatever its chunks are cut at. A chunk
//! inside a corrected section takes that section's corrected rows; every
//! other chunk is left as it is.

use candle_nn::kv_cache::{ChunkValues, ChunkWrite, KvSide};

/// The indices of the leading chunks, of token counts `counts`, that hold the
/// first `rows` tokens — those holding none (a hole's carrier, an empty
/// writer) left out; `None` when no leading run of them holds exactly `rows`.
pub(super) fn row_chunks(counts: &[usize], rows: usize) -> Option<Vec<usize>> {
    let mut held = 0usize;
    let mut out = Vec::new();
    for (i, &n) in counts.iter().enumerate() {
        if held == rows {
            break;
        }
        if n == 0 {
            continue;
        }
        held += n;
        out.push(i);
    }
    (held == rows).then_some(out)
}

/// Rows per head, `[head][row·head_dim]`, from chunks `[head][token][dim]`
/// each, in order.
pub(super) fn rows_per_head(
    chunks: &[ChunkValues],
    n_kv_head: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    let mut heads = vec![Vec::new(); n_kv_head];
    for c in chunks {
        for (h, head) in heads.iter_mut().enumerate() {
            let at = h * c.tokens * head_dim;
            head.extend_from_slice(&c.values[at..at + c.tokens * head_dim]);
        }
    }
    heads
}

/// One of the slot's chunks: its index in the slot, the prompt row it starts
/// at and its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotChunk {
    pub index: usize,
    pub first_row: usize,
    pub tokens: usize,
}

/// The K writes that give every chunk lying inside one of `spans` (prompt
/// row ranges `[start, end)`) its rows of `rows` (per head, every prompt row
/// `[row·d]`): one write per such chunk, in order; a chunk outside them, or
/// across a span's edge, is not written.
pub(super) fn corrected_writes(
    chunks: &[SlotChunk],
    rows: &[Vec<f32>],
    spans: &[(usize, usize)],
    head_dim: usize,
) -> Vec<ChunkWrite> {
    let inside = |c: &SlotChunk| {
        spans
            .iter()
            .any(|&(a, b)| c.first_row >= a && c.first_row + c.tokens <= b)
    };
    chunks
        .iter()
        .filter(|c| c.tokens > 0 && inside(c))
        .map(|c| {
            let mut values = Vec::with_capacity(rows.len() * c.tokens * head_dim);
            for head in rows {
                values.extend_from_slice(
                    &head[c.first_row * head_dim..(c.first_row + c.tokens) * head_dim],
                );
            }
            ChunkWrite {
                chunk: c.index,
                side: KvSide::K,
                values,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(tokens: usize, values: Vec<f32>) -> ChunkValues {
        ChunkValues { tokens, values }
    }

    /// **The rows' chunks skip the empty ones and stop at the rows' end**:
    /// counts `[32, 0, 5, 0, 7, 0, 9]` — a hole's carrier at 1 and 3, an empty
    /// writer at 5 — hold 44 rows in chunks 0, 2 and 4, and 37 in 0 and 2;
    /// 40 rows end inside chunk 4, and 100 past the slot, so neither has a run.
    #[test]
    fn the_rows_chunks_skip_the_empty_ones() {
        let counts = [32, 0, 5, 0, 7, 0, 9];
        assert_eq!(row_chunks(&counts, 44), Some(vec![0, 2, 4]));
        assert_eq!(row_chunks(&counts, 37), Some(vec![0, 2]));
        assert_eq!(row_chunks(&counts, 53), Some(vec![0, 2, 4, 6]));
        assert_eq!(row_chunks(&counts, 0), Some(vec![]));
        assert_eq!(row_chunks(&counts, 40), None);
        assert_eq!(row_chunks(&counts, 100), None);
    }

    /// **Chunks flatten to one row run per head**: two chunks of two heads,
    /// dims 2, read back head by head in row order.
    #[test]
    fn chunks_flatten_by_head() {
        let chunks = [
            chunk(2, vec![1., 2., 3., 4., 5., 6., 7., 8.]),
            chunk(1, vec![9., 10., 11., 12.]),
        ];
        assert_eq!(
            rows_per_head(&chunks, 2, 2),
            vec![
                vec![1., 2., 3., 4., 9., 10.],
                vec![5., 6., 7., 8., 11., 12.]
            ]
        );
    }

    fn slot_chunk(index: usize, first_row: usize, tokens: usize) -> SlotChunk {
        SlotChunk {
            index,
            first_row,
            tokens,
        }
    }

    /// **A chunk inside a corrected section takes its rows, head by head; one
    /// outside, or across an edge, is left alone**: two heads of dim 1 over 6
    /// prompt rows, a corrected section over rows 2–5; chunk 1 (rows 0–1) is
    /// outside, chunk 3 (rows 2–3) inside, chunk 4 (rows 4–5) across its edge.
    #[test]
    fn a_chunk_inside_a_section_takes_its_rows() {
        let rows = vec![
            vec![0., 1., 2., 3., 4., 5.],
            vec![10., 11., 12., 13., 14., 15.],
        ];
        let chunks = [
            slot_chunk(1, 0, 2),
            slot_chunk(3, 2, 2),
            slot_chunk(4, 4, 2),
        ];
        assert_eq!(
            corrected_writes(&chunks, &rows, &[(2, 5)], 1),
            vec![ChunkWrite {
                chunk: 3,
                side: KvSide::K,
                values: vec![2., 3., 12., 13.],
            }]
        );
        // The whole of rows 2–6 holds both later chunks.
        let w = corrected_writes(&chunks, &rows, &[(2, 6)], 1);
        assert_eq!(w.iter().map(|w| w.chunk).collect::<Vec<_>>(), vec![3, 4]);
        assert_eq!(w[1].values, vec![4., 5., 14., 15.]);
    }
}
