//! How a section's chunk records are laid in the log: layer by layer, KV layer
//! `k`'s records the `k`-th run of [`chunks_per_layer`] of them.

/// Chunks per layer: the records, in index order, whose token counts first
/// sum to `tokens`. `None` when they never do — a section whose chunks were
/// never all written, which cannot be read.
pub fn chunks_per_layer(
    token_counts: impl IntoIterator<Item = u64>,
    tokens: usize,
) -> Option<usize> {
    let mut sum = 0u64;
    for (i, n) in token_counts.into_iter().enumerate() {
        sum += n;
        if sum as usize == tokens {
            return Some(i + 1);
        }
        if sum as usize > tokens {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layer is the records that cover the section's tokens.** 70 tokens
    /// over 32 + 32 + 6 is three records; counts that step past it name no
    /// layer.
    #[test]
    fn a_layer_is_the_records_that_cover_the_tokens() {
        let counts = [32, 32, 6, 32, 32, 6];
        assert_eq!(chunks_per_layer(counts, 70), Some(3));
        assert_eq!(chunks_per_layer(counts, 60), None);
        assert_eq!(chunks_per_layer([], 70), None);
    }
}
