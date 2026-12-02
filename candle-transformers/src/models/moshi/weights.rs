//! The pack's tensors as the front end's layers take them: a projection as the
//! matmul at the load's mode reads it, a norm as the tree's RMS norm.
//!
//! The front end's norms are the reference's `rms_norm_f32` — the mean square
//! and the scale taken in F32 — which is what the norm kernels do whatever the
//! activations' type, with the scale stored as `alpha`.

use candle::quantized::Int8Mode;
use candle::Result;

use crate::models::quantized_matmul::QMatMul;
use crate::quantized_nn::RmsNorm;
use crate::quantized_var_builder::VarBuilder;

/// The projection `{vb}.{name}`, `[rows, cols]`: its KO twin at an int8
/// `mode` when the pack stores one, the file's Q8_0 at `Off`.
pub fn proj(
    vb: &VarBuilder,
    name: &str,
    rows: usize,
    cols: usize,
    mode: Int8Mode,
) -> Result<QMatMul> {
    QMatMul::from_weights_with_mode(vb.get((rows, cols), name)?, mode)
}

/// The RMS norm `{vb}.alpha`, `[d]`.
pub fn norm(vb: &VarBuilder, d: usize, eps: f64) -> Result<RmsNorm> {
    RmsNorm::from_arc(vb.get(d, "alpha")?, eps)
}
