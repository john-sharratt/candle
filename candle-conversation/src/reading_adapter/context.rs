//! What lies ahead of each corrected section in the slot that reads it
//! (`docs/kv_reading_adapter.md` §5.3): summaries of the V before the section,
//! per KV head, which a correction conditioned on its reading context takes as
//! an argument.
//!
//! - **all**: the mean V of every token before the section's first chunk.
//! - **local**: the mean V of the chunk just before it.
//!
//! Both are what the reading slot holds when the section is read, so a kernel
//! can be handed them per section; zeros for a section at the slot's start.

use crate::ChunkValues;

/// Per KV head, `sections × d` floats: one summary per corrected section.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionContext {
    pub all: Vec<Vec<f32>>,
    pub local: Vec<Vec<f32>>,
}

/// The summaries of what precedes each of `firsts` — each corrected section's
/// first chunk — in `chunks`, the reading slot's V of one KV layer.
pub fn section_context(
    chunks: &[ChunkValues],
    firsts: &[usize],
    n_kv_head: usize,
    d: usize,
) -> anyhow::Result<SectionContext> {
    // Running per-head sums over the chunks before each index, so every
    // section's mean is one subtraction-free read of the prefix.
    let mut prefix_sum = vec![vec![0.0f64; n_kv_head * d]];
    let mut prefix_tokens = vec![0usize];
    let mut chunk_mean: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
    for c in chunks {
        let per_head = c.tokens * d;
        anyhow::ensure!(
            c.values.len() == n_kv_head * per_head,
            "a chunk of {} tokens holds {} floats, not {n_kv_head} heads of {per_head}",
            c.tokens,
            c.values.len()
        );
        let mut sum = prefix_sum.last().cloned().unwrap_or_default();
        let mut mean = vec![0.0f32; n_kv_head * d];
        for h in 0..n_kv_head {
            for t in 0..c.tokens {
                for k in 0..d {
                    let v = c.values[h * per_head + t * d + k];
                    sum[h * d + k] += f64::from(v);
                    mean[h * d + k] += v;
                }
            }
        }
        if c.tokens > 0 {
            let n = c.tokens as f32;
            mean.iter_mut().for_each(|m| *m /= n);
        }
        prefix_sum.push(sum);
        prefix_tokens.push(prefix_tokens.last().copied().unwrap_or(0) + c.tokens);
        chunk_mean.push(mean);
    }
    let mut all = vec![Vec::with_capacity(firsts.len() * d); n_kv_head];
    let mut local = vec![Vec::with_capacity(firsts.len() * d); n_kv_head];
    for &first in firsts {
        anyhow::ensure!(
            first <= chunks.len(),
            "a section at chunk {first} of {}",
            chunks.len()
        );
        let tokens = prefix_tokens[first];
        for h in 0..n_kv_head {
            let sum = &prefix_sum[first][h * d..(h + 1) * d];
            all[h].extend(sum.iter().map(|s| {
                if tokens > 0 {
                    (*s / tokens as f64) as f32
                } else {
                    0.0
                }
            }));
            match first.checked_sub(1) {
                Some(before) => local[h].extend_from_slice(&chunk_mean[before][h * d..(h + 1) * d]),
                None => local[h].extend(std::iter::repeat_n(0.0, d)),
            }
        }
    }
    Ok(SectionContext { all, local })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One head of width 1, tokens holding `values`.
    fn chunk(values: &[f32]) -> ChunkValues {
        ChunkValues {
            tokens: values.len(),
            values: values.to_vec(),
        }
    }

    /// **A section's context is the mean of everything before it, and of the
    /// chunk just before it**; a section at the start has none.
    #[test]
    fn the_context_is_what_precedes() {
        let chunks = [chunk(&[1.0, 3.0]), chunk(&[5.0]), chunk(&[7.0, 9.0])];
        let ctx = section_context(&chunks, &[0, 1, 2, 3], 1, 1).unwrap();
        assert_eq!(ctx.all, vec![vec![0.0, 2.0, 3.0, 5.0]]);
        assert_eq!(ctx.local, vec![vec![0.0, 2.0, 5.0, 8.0]]);
    }

    /// **Heads are kept apart**: two heads of width 1, the second the first
    /// times ten.
    #[test]
    fn heads_are_kept_apart() {
        let chunks = [ChunkValues {
            tokens: 2,
            values: vec![1.0, 3.0, 10.0, 30.0],
        }];
        let ctx = section_context(&chunks, &[1], 2, 1).unwrap();
        assert_eq!(ctx.all, vec![vec![2.0], vec![20.0]]);
        assert_eq!(ctx.local, vec![vec![2.0], vec![20.0]]);
    }

    /// **A section past the slot, or a chunk of the wrong size, is refused.**
    #[test]
    fn a_bad_section_or_chunk_is_refused() {
        assert!(section_context(&[chunk(&[1.0])], &[2], 1, 1).is_err());
        assert!(section_context(&[chunk(&[1.0])], &[0], 2, 1).is_err());
    }
}
