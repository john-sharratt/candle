//! One KV layer of a slot as rows a host scores: every token's K, V or Q per
//! head, rotated to its position, and where each token sits.
//!
//! A slot's tokens take consecutive positions over its chunks' windows, in
//! chunk order, as its prefill gave them.

use std::ops::Range;

use candle_nn::kv_cache::ChunkValues;

use super::rope::Rotary;

/// Each chunk's first position, from the tokens each window holds; and the
/// slot's token count after them.
pub fn chunk_starts(tokens: impl IntoIterator<Item = usize>) -> (Vec<usize>, usize) {
    let mut at = 0;
    let starts = tokens
        .into_iter()
        .map(|t| {
            let s = at;
            at += t;
            s
        })
        .collect();
    (starts, at)
}

/// The token range chunks `first..end` hold, given each chunk's start and the
/// slot's token count.
pub fn chunk_range(starts: &[usize], total: usize, (first, end): (usize, usize)) -> Range<usize> {
    let at = |c: usize| starts.get(c).copied().unwrap_or(total);
    at(first)..at(end)
}

/// One side of one KV layer, per head: `rows[h]` is `n · head_dim` floats,
/// token-major.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadRows {
    pub head_dim: usize,
    pub rows: Vec<Vec<f64>>,
}

impl HeadRows {
    /// Token `t` of head `h`.
    pub fn row(&self, h: usize, t: usize) -> &[f64] {
        &self.rows[h][t * self.head_dim..(t + 1) * self.head_dim]
    }

    pub fn tokens(&self) -> usize {
        self.rows
            .first()
            .map_or(0, |r| r.len() / self.head_dim.max(1))
    }
}

/// `chunks`' rows per head, token `t` at position `positions[t]`, rotated by
/// `rotary` when given (K and Q) and as they are without (V).
pub fn head_rows<'a>(
    chunks: impl IntoIterator<Item = &'a ChunkValues>,
    n_kv_head: usize,
    head_dim: usize,
    positions: &[usize],
    rotary: Option<&Rotary>,
) -> anyhow::Result<HeadRows> {
    let mut rows = vec![Vec::new(); n_kv_head];
    let mut t = 0usize;
    for c in chunks {
        anyhow::ensure!(
            c.values.len() == n_kv_head * c.tokens * head_dim,
            "a chunk of {} floats for {n_kv_head} heads × {} tokens × {head_dim}",
            c.values.len(),
            c.tokens
        );
        for (h, out) in rows.iter_mut().enumerate() {
            for i in 0..c.tokens {
                let at = (h * c.tokens + i) * head_dim;
                let mut row: Vec<f64> = c.values[at..at + head_dim]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                if let Some(r) = rotary {
                    let pos = *positions
                        .get(t + i)
                        .ok_or_else(|| anyhow::anyhow!("no position for row {}", t + i))?;
                    r.rotate(&mut row, pos);
                }
                out.extend_from_slice(&row);
            }
        }
        t += c.tokens;
    }
    Ok(HeadRows { head_dim, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Positions run on over the windows**, and a chunk range is the
    /// tokens its chunks hold, the slot's end past its last.
    #[test]
    fn positions_run_on_over_the_windows() {
        let (starts, total) = chunk_starts([32, 5, 32, 7]);
        assert_eq!(starts, vec![0, 32, 37, 69]);
        assert_eq!(total, 76);
        assert_eq!(chunk_range(&starts, total, (1, 3)), 32..69);
        assert_eq!(chunk_range(&starts, total, (3, 4)), 69..76);
    }

    /// **Rows come out head by head, token by token**, over two chunks, and
    /// unrotated without a rotation.
    #[test]
    fn rows_come_out_head_by_head() {
        // Two heads of 2 dims: chunk 0 holds 1 token, chunk 1 holds 2.
        let a = ChunkValues {
            tokens: 1,
            values: vec![1.0, 2.0, 3.0, 4.0],
        };
        let b = ChunkValues {
            tokens: 2,
            values: vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        };
        let r = head_rows([&a, &b], 2, 2, &[0, 1, 2], None).unwrap();
        assert_eq!(r.rows[0], vec![1.0, 2.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(r.rows[1], vec![3.0, 4.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(r.row(1, 2), &[11.0, 12.0]);
        assert_eq!(r.tokens(), 3);
        // Rotated, token 1 at position 1 turns pair 0 by one radian.
        let rot = Rotary::new(1, 10000.0, 2).unwrap();
        let r = head_rows([&a, &b], 2, 2, &[0, 1, 2], Some(&rot)).unwrap();
        let (s, c) = 1f64.sin_cos();
        assert!((r.row(0, 1)[0] - (5.0 * c - 6.0 * s)).abs() < 1e-12);
        assert!(head_rows([&a, &b], 2, 2, &[0, 1], Some(&rot)).is_err());
    }
}
