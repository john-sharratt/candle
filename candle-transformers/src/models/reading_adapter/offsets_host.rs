//! Fitted class offsets as a model is handed them
//! (`docs/kv_placed_unmask_theory.md` §4, Tier A): per KV layer, each KV head's
//! class K offsets back to back in BF16 — `[n_kv_head][CLASSES][head_dim]`, a
//! class's mean sealed-less-fresh K displacement in the dims that never rotate
//! and zero in the rotary pairs — the layout the attention kernels read
//! (`AdapterWeights::cls_k` in `candle-kernels/src/reading_adapter.cuh`).

use candle::Result;
use candle_nn::kv_cache::READING_ADAPTER_CLASSES as CLASSES;

/// The class offsets the model installs: the KV layers they correct, from
/// the first, and their shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffsetsHost {
    pub head_dim: usize,
    pub n_kv_head: usize,
    /// Per KV layer, BF16 little-endian `[n_kv_head][CLASSES][head_dim]`.
    pub layers: Vec<Vec<u8>>,
}

impl OffsetsHost {
    /// The bytes one layer holds.
    pub fn layer_bytes(&self) -> usize {
        self.n_kv_head * CLASSES * self.head_dim * 2
    }

    /// Refuse offsets the kernels cannot read for a model of `n_kv_head` heads
    /// of `head_dim`: another head shape, a layer of the wrong size.
    pub fn check(&self, n_kv_head: usize, head_dim: usize) -> Result<()> {
        if self.head_dim != head_dim || self.n_kv_head != n_kv_head {
            candle::bail!(
                "class offsets for {} heads of {} on a model of {n_kv_head} heads of {head_dim}",
                self.n_kv_head,
                self.head_dim
            );
        }
        let want = self.layer_bytes();
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.len() != want {
                candle::bail!(
                    "the class offsets' layer {l} holds {} bytes, not {want}",
                    layer.len()
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layer is its heads' classes' offsets at two bytes a value**, and
    /// offsets of another shape or a short layer are refused.
    #[test]
    fn offsets_the_kernels_cannot_read_are_refused() {
        let host = OffsetsHost {
            head_dim: 4,
            n_kv_head: 2,
            layers: vec![vec![0; 2 * CLASSES * 4 * 2]; 2],
        };
        assert_eq!(host.layer_bytes(), 480);
        assert!(host.check(2, 4).is_ok());
        assert!(host.check(1, 4).is_err());
        assert!(host.check(2, 8).is_err());
        let mut short = host.clone();
        short.layers[1].pop();
        assert!(short.check(2, 4).is_err());
    }
}
