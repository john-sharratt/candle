//! A reading slot's first KV layer given a fresh prefill's K in the dims that
//! never rotate (`docs/kv_placed_unmask.md` §10): the writes over a copy of
//! the slot's chunks.
//!
//! The slot's chunk windows hold its prompt's tokens in order, and the fresh
//! pass prefilled the same tokens in the same order, so row `r` of the slot is
//! row `r` of the pass whatever either cut its chunks at. Each of the slot's
//! chunks inside the first `rows` rows keeps its own K in the rotary pairs and
//! takes the pass's in the flat dims; a chunk past them is not written.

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

/// The K writes that give `slot`'s chunks inside its first `rows` rows the
/// flat dims (`flat[d]`) of `fresh` (`[head][row·head_dim]`), each chunk's
/// rotary pairs its own: one write per chunk, in the slot's chunk order. A
/// chunk crossing the `rows` boundary, or past it, is not written.
pub(super) fn layer_zero_writes(
    slot: &[ChunkValues],
    fresh: &[Vec<f32>],
    rows: usize,
    flat: &[bool],
    head_dim: usize,
) -> Vec<ChunkWrite> {
    let mut writes = Vec::new();
    let mut at = 0usize;
    for (i, c) in slot.iter().enumerate() {
        if at + c.tokens > rows {
            break;
        }
        let mut values = c.values.clone();
        for (h, head) in fresh.iter().enumerate() {
            for t in 0..c.tokens {
                let dst = (h * c.tokens + t) * head_dim;
                let src = (at + t) * head_dim;
                for (d, &is_flat) in flat.iter().enumerate() {
                    if is_flat {
                        values[dst + d] = head[src + d];
                    }
                }
            }
        }
        writes.push(ChunkWrite {
            chunk: i,
            side: KvSide::K,
            values,
        });
        at += c.tokens;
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

    /// **A chunk takes the pass's flat dims and keeps its own rotary pairs, by
    /// row, whatever the two cut their chunks at**: one head of 4 dims, dims
    /// 1 and 3 flat; the slot cut 2 + 1 rows, the pass's rows 0–2 given whole.
    #[test]
    fn a_chunk_takes_the_flat_dims_by_row() {
        let slot = [
            chunk(2, vec![0., 0., 0., 0., 1., 1., 1., 1.]),
            chunk(1, vec![2., 2., 2., 2.]),
        ];
        let fresh = vec![vec![
            10., 11., 12., 13., //
            20., 21., 22., 23., //
            30., 31., 32., 33.,
        ]];
        let flat = [false, true, false, true];
        let writes = layer_zero_writes(&slot, &fresh, 3, &flat, 4);
        assert_eq!(
            writes,
            vec![
                ChunkWrite {
                    chunk: 0,
                    side: KvSide::K,
                    values: vec![0., 11., 0., 13., 1., 21., 1., 23.],
                },
                ChunkWrite {
                    chunk: 1,
                    side: KvSide::K,
                    values: vec![2., 31., 2., 33.],
                },
            ]
        );
    }

    /// **Two heads take their own rows**: head 1's flat dim from head 1's run.
    #[test]
    fn each_head_takes_its_own_rows() {
        let slot = [chunk(1, vec![0., 0., 5., 5.])];
        let fresh = vec![vec![1., 2.], vec![3., 4.]];
        let writes = layer_zero_writes(&slot, &fresh, 1, &[false, true], 2);
        assert_eq!(writes[0].values, vec![0., 2., 5., 4.]);
    }

    /// **A chunk past the pass's rows, or crossing their end, is not
    /// written**: 3 rows covered, the slot's chunks of 2, 2 and 1 rows — only
    /// the first is inside.
    #[test]
    fn a_chunk_past_the_rows_is_not_written() {
        let slot = [
            chunk(2, vec![0.; 4]),
            chunk(2, vec![0.; 4]),
            chunk(1, vec![0.; 2]),
        ];
        let fresh = vec![vec![1.; 6]];
        let writes = layer_zero_writes(&slot, &fresh, 3, &[true, true], 2);
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].chunk, 0);
    }
}
