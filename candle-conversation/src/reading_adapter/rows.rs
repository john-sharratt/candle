//! The placed tokens' V of one KV layer, per head, on both sides of a pair.

use crate::ChunkValues;

/// Every placed section's rows of one KV layer, on both sides.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerRows {
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Placed tokens, every placed section in prompt order.
    pub rows: usize,
    /// Per KV head, `rows × head_dim` floats: the V the sealed slot read.
    pub sealed: Vec<Vec<f32>>,
    /// The same rows prefilled fresh.
    pub fresh: Vec<Vec<f32>>,
}

/// The rows of `chunks[a..b]` for every `(a, b)` of `ranges`, per KV head:
/// each head's `[row][dim]`, rows in chunk and window order.
pub fn gather_rows(
    chunks: &[ChunkValues],
    ranges: &[(usize, usize)],
    n_kv_head: usize,
    head_dim: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut out = vec![Vec::new(); n_kv_head];
    for &(a, b) in ranges {
        let held = chunks
            .get(a..b)
            .ok_or_else(|| anyhow::anyhow!("chunks {a}..{b} past the slot's {}", chunks.len()))?;
        for c in held {
            let per_head = c.tokens * head_dim;
            anyhow::ensure!(
                c.values.len() == n_kv_head * per_head,
                "a chunk of {} tokens holds {} floats, not {n_kv_head} heads of {per_head}",
                c.tokens,
                c.values.len()
            );
            for (h, rows) in out.iter_mut().enumerate() {
                rows.extend_from_slice(&c.values[h * per_head..(h + 1) * per_head]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(tokens: usize, base: f32) -> ChunkValues {
        // Two heads of dim 2: head h, token t, dim d = base + 100h + 10t + d.
        let mut values = Vec::new();
        for h in 0..2 {
            for t in 0..tokens {
                for d in 0..2 {
                    values.push(base + (100 * h + 10 * t + d) as f32);
                }
            }
        }
        ChunkValues { tokens, values }
    }

    /// **Rows are gathered per head in chunk and window order**, only from
    /// the ranges named.
    #[test]
    fn rows_are_gathered_per_head_in_order() {
        let chunks = [chunk(2, 0.0), chunk(1, 1000.0), chunk(1, 2000.0)];
        let rows = gather_rows(&chunks, &[(0, 1), (2, 3)], 2, 2).unwrap();
        assert_eq!(
            rows,
            vec![
                vec![0.0, 1.0, 10.0, 11.0, 2000.0, 2001.0],
                vec![100.0, 101.0, 110.0, 111.0, 2100.0, 2101.0],
            ]
        );
    }

    /// **A range past the slot, or a chunk of the wrong size, is refused.**
    #[test]
    fn a_bad_range_or_chunk_is_refused() {
        let chunks = [chunk(2, 0.0)];
        assert!(gather_rows(&chunks, &[(0, 2)], 2, 2).is_err());
        assert!(gather_rows(&chunks, &[(0, 1)], 3, 2).is_err());
    }
}
