//! A fitted reading adapter as a model is handed it (`docs/kv_reading_adapter.md`
//! §3.3, §3.4): per KV layer, each KV head's `W_x`, `A` and class cores back to
//! back in BF16, the layout the attention kernels read
//! (`candle-kernels/src/reading_adapter.cuh`, `AdapterWeights`), and the checks
//! that refuse one the kernels cannot read.

use candle::Result;
use candle_nn::kv_cache::READING_ADAPTER_CLASSES as CLASSES;

/// One KV layer's weights, BF16 little-endian bytes, each KV head's block
/// after the one before: `w_x` `[n_kv_head][d][d]` (input dim, output dim),
/// `a` `[n_kv_head][rank][d]`, `w_core` `[n_kv_head][CLASSES][rank][d]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerHost {
    pub w_x: Vec<u8>,
    pub a: Vec<u8>,
    pub w_core: Vec<u8>,
}

/// A fitted adapter as the model installs it: the KV layers it adapts, from
/// the first, and their shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterHost {
    pub head_dim: usize,
    pub n_kv_head: usize,
    pub rank: usize,
    pub layers: Vec<LayerHost>,
}

impl AdapterHost {
    /// The bytes each of a layer's three tensors holds: `w_x`, `a`, `w_core`.
    pub fn layer_bytes(&self) -> [usize; 3] {
        let (d, kv, r) = (self.head_dim, self.n_kv_head, self.rank);
        [kv * d * d * 2, kv * r * d * 2, kv * CLASSES * r * d * 2]
    }

    /// Refuse an adapter the kernels cannot read for a model of `n_kv_head`
    /// heads of `head_dim`: a rank past a warp, a layer of the wrong size.
    pub fn check(&self, n_kv_head: usize, head_dim: usize) -> Result<()> {
        if self.head_dim != head_dim || self.n_kv_head != n_kv_head {
            candle::bail!(
                "a reading adapter for {} heads of {} on a model of {n_kv_head} heads of {head_dim}",
                self.n_kv_head,
                self.head_dim
            );
        }
        if !(1..=32).contains(&self.rank) {
            candle::bail!(
                "a reading adapter of rank {}: the kernels take 1 to 32",
                self.rank
            );
        }
        let want = self.layer_bytes();
        for (l, layer) in self.layers.iter().enumerate() {
            let got = [layer.w_x.len(), layer.a.len(), layer.w_core.len()];
            if got != want {
                candle::bail!("the reading adapter's layer {l} holds {got:?} bytes, not {want:?}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(rank: usize, layers: usize) -> AdapterHost {
        let (d, kv) = (4, 2);
        AdapterHost {
            head_dim: d,
            n_kv_head: kv,
            rank,
            layers: vec![
                LayerHost {
                    w_x: vec![0; kv * d * d * 2],
                    a: vec![0; kv * rank * d * 2],
                    w_core: vec![0; kv * CLASSES * rank * d * 2],
                };
                layers
            ],
        }
    }

    /// **A layer's bytes are its heads' tensors at two bytes a value.**
    #[test]
    fn a_layers_bytes_are_its_heads_tensors() {
        assert_eq!(host(3, 1).layer_bytes(), [64, 48, 1440]);
    }

    /// **The kernels' bounds are refused before an upload**: another head
    /// shape, a rank past a warp, a short layer.
    #[test]
    fn an_adapter_the_kernels_cannot_read_is_refused() {
        assert!(host(3, 2).check(2, 4).is_ok());
        assert!(host(3, 2).check(4, 4).is_err());
        assert!(host(3, 2).check(2, 8).is_err());
        assert!(host(33, 1).check(2, 4).is_err());
        let mut short = host(3, 2);
        short.layers[1].a.pop();
        assert!(short.check(2, 4).is_err());
    }
}
