//! A stack of layers and the caches one stream of positions keeps in them.

use candle::{Result, Tensor};
use candle_nn::VarBuilder;

use super::attention::KvCache;
use super::config::TransformerShape;
use super::layer::Layer;
use super::rope::Rope;

#[derive(Debug, Clone)]
pub struct Transformer {
    layers: Vec<Layer>,
}

/// One stream's caches, a layer each.
#[derive(Debug, Clone)]
pub struct TransformerCache {
    layers: Vec<KvCache>,
}

impl TransformerCache {
    /// The position the next token is written at.
    pub fn offset(&self) -> usize {
        self.layers.first().map_or(0, KvCache::offset)
    }

    pub fn reset(&mut self) {
        self.layers.iter_mut().for_each(KvCache::reset);
    }
}

impl Transformer {
    /// Load `{vb}.layers.{i}` for each layer.
    pub fn load(
        shape: &TransformerShape,
        steps: usize,
        eps: f64,
        rope: Option<Rope>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let layers = (0..shape.num_layers)
            .map(|i| Layer::load(shape, steps, eps, rope.clone(), vb.pp("layers").pp(i)))
            .collect::<Result<_>>()?;
        Ok(Self { layers })
    }

    pub fn new_cache(&self) -> TransformerCache {
        TransformerCache {
            layers: vec![KvCache::default(); self.layers.len()],
        }
    }

    /// `x` is `[b, t, d]`, its first position the cache's next.
    pub fn forward(&self, x: &Tensor, cache: &mut TransformerCache) -> Result<Tensor> {
        let mut x = x.clone();
        for (layer, c) in self.layers.iter().zip(cache.layers.iter_mut()) {
            x = layer.forward(&x, c)?;
        }
        Ok(x)
    }
}
