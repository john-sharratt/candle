//! A reading slot's first KV layer given a fresh prefill's K in the dims that
//! never rotate (`docs/kv_placed_unmask.md` §10): the writes over a copy of
//! the slot's chunks.
//!
//! The slot's chunk windows hold its prompt's tokens in order, and the fresh
//! pass prefilled the same tokens in the same order, so row `r` of the slot is
//! row `r` of the pass whatever either cut its chunks at. Each chunk written
//! keeps its own K in the rotary pairs and takes the pass's in the flat dims.

use candle_nn::kv_cache::{ChunkValues, ChunkWrite, KvSide};

use super::layer_zero_rows::FreshRows;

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

/// The pass's rows per head, `[head][row·head_dim]`, from its chunks
/// (`[head][token][dim]` each, in order).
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

/// One of the slot's chunks to write: its index in the slot, the prompt row
/// it starts at, and its K as stored.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SlotChunk {
    pub index: usize,
    pub first_row: usize,
    pub k: ChunkValues,
}

/// The K writes that give each of `chunks` the flat dims of `fresh` at its
/// rows, its rotary pairs its own: one write per chunk, in order. A chunk
/// reaching past the rows `fresh` keeps is not written.
pub(super) fn layer_zero_writes(
    chunks: &[SlotChunk],
    fresh: &FreshRows,
    n_kv_head: usize,
    head_dim: usize,
) -> Vec<ChunkWrite> {
    let mut writes = Vec::with_capacity(chunks.len());
    for c in chunks {
        let tokens = c.k.tokens;
        if c.first_row + tokens > fresh.rows() {
            continue;
        }
        let mut values = c.k.values.clone();
        for h in 0..n_kv_head {
            for t in 0..tokens {
                let dst = (h * tokens + t) * head_dim;
                for (j, &d) in fresh.dims().iter().enumerate() {
                    values[dst + d] = fresh.value(h, c.first_row + t, j);
                }
            }
        }
        writes.push(ChunkWrite {
            chunk: c.index,
            side: KvSide::K,
            values,
        });
    }
    writes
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

    /// **The pass's chunks flatten to one row run per head**: two chunks of
    /// two heads, dims 2, read back head by head in row order.
    #[test]
    fn the_pass_flattens_by_head() {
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

    fn slot_chunk(index: usize, first_row: usize, tokens: usize, values: Vec<f32>) -> SlotChunk {
        SlotChunk {
            index,
            first_row,
            k: chunk(tokens, values),
        }
    }

    /// **A chunk takes the pass's flat dims and keeps its own rotary pairs, by
    /// row, whatever the two cut their chunks at**: one head of 4 dims, dims
    /// 1 and 3 flat; the slot cut 2 + 1 rows, at slot chunks 0 and 2.
    #[test]
    fn a_chunk_takes_the_flat_dims_by_row() {
        let fresh = FreshRows::new(
            vec![1, 2, 3],
            &[vec![
                10., 11., 12., 13., //
                20., 21., 22., 23., //
                30., 31., 32., 33.,
            ]],
            &[false, true, false, true],
            4,
        );
        let chunks = [
            slot_chunk(0, 0, 2, vec![0., 0., 0., 0., 1., 1., 1., 1.]),
            slot_chunk(2, 2, 1, vec![2., 2., 2., 2.]),
        ];
        assert_eq!(
            layer_zero_writes(&chunks, &fresh, 1, 4),
            vec![
                ChunkWrite {
                    chunk: 0,
                    side: KvSide::K,
                    values: vec![0., 11., 0., 13., 1., 21., 1., 23.],
                },
                ChunkWrite {
                    chunk: 2,
                    side: KvSide::K,
                    values: vec![2., 31., 2., 33.],
                },
            ]
        );
    }

    /// **A chunk takes the rows it starts at**: only the slot's third row's
    /// chunk written, from the pass's third row.
    #[test]
    fn a_chunk_takes_the_rows_it_starts_at() {
        let fresh = FreshRows::new(vec![1, 2, 3], &[vec![1., 2., 3.]], &[true], 1);
        let writes = layer_zero_writes(&[slot_chunk(5, 2, 1, vec![0.])], &fresh, 1, 1);
        assert_eq!(writes[0].values, vec![3.]);
        assert_eq!(writes[0].chunk, 5);
    }

    /// **Two heads take their own rows**: head 1's flat dim from head 1's run.
    #[test]
    fn each_head_takes_its_own_rows() {
        let fresh = FreshRows::new(vec![1], &[vec![1., 2.], vec![3., 4.]], &[false, true], 2);
        let writes = layer_zero_writes(&[slot_chunk(0, 0, 1, vec![0., 0., 5., 5.])], &fresh, 2, 2);
        assert_eq!(writes[0].values, vec![0., 2., 5., 4.]);
    }

    /// **A chunk reaching past the kept rows is not written**: 3 rows kept,
    /// chunks of rows 0–2 and 2–4 — only the first is inside.
    #[test]
    fn a_chunk_past_the_rows_is_not_written() {
        let fresh = FreshRows::new(vec![1, 2, 3], &[vec![1.; 6]], &[true, true], 2);
        let chunks = [
            slot_chunk(0, 0, 2, vec![0.; 4]),
            slot_chunk(1, 2, 2, vec![0.; 4]),
        ];
        let writes = layer_zero_writes(&chunks, &fresh, 1, 2);
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].chunk, 0);
    }
}
