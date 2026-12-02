//! A stack of layers, and the caches its call slots keep in them.
//!
//! The caches are the scattered kind (`candle_nn::kv_cache`): one tensor a
//! layer holds every slot's window, and one builder says, for a step, where
//! each slot writes and what it may read — shared by every layer, since every
//! layer steps the same positions. A slot is reset alone, so a call taking a
//! slot never disturbs the other's.
//!
//! A stack with RoPE builds each step's rotation tables once, at the slots'
//! positions, and every layer reads them.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Result, Tensor};
use candle_nn::kv_cache::{ScatteredCacheBuilder, ScatteredKvCache};

use super::config::TransformerShape;
use super::layer::Layer;
use super::rope::Rope;
use crate::quantized_var_builder::VarBuilder;

#[derive(Debug, Clone)]
pub struct Transformer {
    layers: Vec<Layer>,
    shape: TransformerShape,
    rope: Option<Rope>,
}

/// The slots' caches, a layer each.
#[derive(Debug, Clone)]
pub struct TransformerCache {
    builder: ScatteredCacheBuilder,
    layers: Vec<ScatteredKvCache>,
}

impl TransformerCache {
    /// The position each slot writes next.
    pub fn positions(&self) -> &[usize] {
        self.builder.positions()
    }

    /// Forget every slot's positions.
    pub fn reset(&mut self) {
        self.builder.reset();
    }

    /// Forget one slot's positions.
    pub fn reset_slot(&mut self, slot: usize) {
        self.builder.reset_batch_index(slot);
    }
}

impl Transformer {
    /// `{vb}.layers.{i}` for each layer.
    pub fn load(
        vb: &VarBuilder,
        shape: &TransformerShape,
        steps: usize,
        eps: f64,
        rope: Option<Rope>,
        mode: Int8Mode,
    ) -> Result<Self> {
        let layers = (0..shape.num_layers)
            .map(|i| Layer::load(&vb.pp("layers").pp(i), shape, steps, eps, mode))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            shape: *shape,
            rope,
        })
    }

    /// Caches for `slots` call slots, their windows the shape's context.
    pub fn new_cache(&self, slots: usize, dtype: DType, dev: &Device) -> Result<TransformerCache> {
        let builder = ScatteredCacheBuilder::new(slots, self.shape.context, dtype, dev)?;
        let layers = self
            .layers
            .iter()
            .map(|_| builder.make_cache(self.shape.num_heads, self.shape.head_dim()))
            .collect::<Result<_>>()?;
        Ok(TransformerCache { builder, layers })
    }

    /// `x` is `[slots, t, d]`, each slot at its cache's next position; every
    /// slot steps. `step` names the depth transformer's weights.
    pub fn forward(&self, x: &Tensor, step: usize, cache: &mut TransformerCache) -> Result<Tensor> {
        let t = x.dim(1)?;
        let starts = cache.builder.positions().to_vec();
        let rope = match &self.rope {
            Some(r) => Some(r.tables(&starts, t, x.dtype(), x.device())?),
            None => None,
        };
        let stepping = vec![true; starts.len()];
        let iam = cache.builder.indices_and_mask(t, &stepping)?;
        let mut x = x.clone();
        for (layer, c) in self.layers.iter().zip(cache.layers.iter_mut()) {
            x = layer.forward(&x, step, rope.as_ref(), c, &iam)?;
        }
        Ok(x)
    }
}
