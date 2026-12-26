//! An attention layer over rows that share one slot
//! ([`SharedRows`](crate::models::prefill_utils::SharedRows)): the projections and
//! the gate of an ordinary prefill, around a launch that writes every row's keys
//! and values in its place and one that reads them.

use super::*;
use crate::models::prefill_utils::{SharedAttention, SharedRows};

/// The attention of `rows`, their activations packed in order in `x`,
/// `[1, rows, hidden]`, over `cache`'s slot. Answers `[1, rows, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_attn_shared<'w, L: BatchedAttentionLayer>(
    layer: &L,
    cache: &mut KvCache,
    x: &TensorCat,
    rows: &SharedRows,
    rope: &RopeRungs,
    rope_interleaved: bool,
    generation: &Generation,
    qsa: Option<&QsaSelection>,
    wave: WaveRef<'w>,
) -> Result<LiveTensor<'w>> {
    let x_tensor = x.as_cat_tensor();
    let (_one, total, _hidden) = x_tensor.dims3()?;
    let kv_dtype = attention_operand_dtype(&[&mut *cache], x_tensor.dtype());
    let QkvProjection { q, k, v, gate } = {
        let acts = layer.attention_norm(x_tensor, layer.int8mode(), wave)?;
        layer.project_qkv(&acts, kv_dtype, wave)?
    };
    let shape = SharedAttention {
        n_head: layer.n_head(),
        n_kv_head: layer.n_kv_head(),
        head_dim: layer.head_dim(),
        rope,
        rope_interleaved,
    };
    let heads =
        |t: &LiveTensor<'w>, n: usize| ensure_contiguous(&t.reshape((total, n, shape.head_dim))?);
    let out = rows.attend(
        wave,
        cache,
        (
            &heads(&q, shape.n_head)?,
            &heads(&k, shape.n_kv_head)?,
            &heads(&v, shape.n_kv_head)?,
        ),
        shape,
        generation,
        qsa,
    )?;
    let ctx = out.reshape((total, shape.n_head * shape.head_dim))?;
    let gated = apply_attention_gate(ctx, gate)?;
    let out = layer.output_projection(DynamicActs::Float(gated), x.dtype())?;
    let hidden = out.dim(1)?;
    out.reshape((1, total, hidden))
}
