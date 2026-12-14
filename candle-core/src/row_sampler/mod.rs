//! Samples each row of a logits block on its own dials, on the fused sampling
//! kernel, with the speculative typical-acceptance test a verify row carries.
//!
//! The dials are the kernel's own per-row struct, so every caller that samples
//! through this kernel — the scheduler's sampler with its penalties and
//! grammars, and the speculative chooser that samples a verify block without
//! them — describes a row the same way and is judged by the same rule.
//!
//! - `seq_dials`: the per-row dials, in the layout of the kernel's C struct.
//! - `typical`: the typical-acceptance rule and the distribution it is measured
//!   over, on the host.
//! - `sampler`: one launch and one readback over a block's rows, and the host
//!   draw where there is no card.

mod sampler;
mod seq_dials;
mod typical;

pub use sampler::RowSampler;
pub use seq_dials::SeqDials;
pub use typical::{
    kernel_distribution, typical_accepts_row, TypicalAcceptance, KERNEL_DEAD_ZONE, KERNEL_MAX_TOP_K,
};
