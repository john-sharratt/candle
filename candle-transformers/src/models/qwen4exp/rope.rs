//! The `qwen4exp` lineage's RoPE schedule (`docs/progressive_yarn.md` §2).
//!
//! 64 rotary dims at θ 1e7, trained to the checkpoint's own window — its
//! `qwen4exp.context_length`, read into [`Qwen4ExpConfig::max_position_embeddings`]
//! — then the two YaRN factors Qwen gives guidance for: 2.0 to twice the trained
//! window and 4.0 to four times it, each only as far as the rotary table
//! reaches ([`ROPE_REACH`], 2,097,152). Qwen3.8-Flash-Next is trained to 262,144
//! (rungs to 524,288 and 1,048,576); Qwen4-35B-A3B to 1,048,576 (one rung, to
//! 2,097,152 — its ×4 is past the reach). The attention and the QSA indexer rotate with the
//! same schedule — the reference hands the indexer the attention's own rotary
//! embedding, `m` included (§12).
//!
//! Its tables' `LO` rows take the reference's f32 angle product
//! ([`AngleArithmetic::F32Product`]), the arithmetic its KV-compression row was
//! derived on, as the rest of the lineage does (`qwen35::rope`).

use std::iter::once;

use crate::models::rope_schedule::table::ROPE_REACH;
use crate::models::rope_schedule::{AngleArithmetic, RopeSchedule, Rung};

use super::config::Qwen4ExpConfig;

/// The YaRN factors past the trained window, each to that many times it.
const FACTORS: [usize; 2] = [2, 4];

/// The schedule over `cfg`'s rotary width, base and trained window.
pub fn schedule(cfg: &Qwen4ExpConfig) -> candle::Result<RopeSchedule> {
    ladder(cfg.rope_dim, cfg.rope_theta, cfg.max_position_embeddings)
}

/// The schedule over a rotary width of `rope_dim` at base `theta`, trained to
/// `trained` positions: a rung climbing past the table's reach is not built.
fn ladder(rope_dim: usize, theta: f32, trained: usize) -> candle::Result<RopeSchedule> {
    let rungs = once(Rung {
        ceiling: trained,
        factor: 1.0,
    })
    .chain(
        FACTORS
            .iter()
            .filter(|&&f| trained * f <= ROPE_REACH)
            .map(|&f| Rung {
                ceiling: trained * f,
                factor: f as f32,
            }),
    )
    .collect();
    RopeSchedule::yarn(rope_dim, theta, trained, rungs, true)
        .map(|s| s.with_lo_angle(AngleArithmetic::F32Product))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Flash-Next**: trained to 262,144, then ×2 and ×4 — at the reference's
    /// f32 angle product below 2¹⁰, as its former per-position table was.
    #[test]
    fn flash_next_climbs_from_its_trained_window() {
        let s = ladder(64, 1e7, 262_144).unwrap();
        assert_eq!(s.lo_angle(), AngleArithmetic::F32Product);
        assert_eq!(s.ceilings(), vec![262_144, 524_288, 1_048_576]);
    }

    /// **Qwen4-35B-A3B**: trained to its native 1,048,576, so its first YaRN
    /// rung starts only past a million positions; its ×4 is past the table's
    /// reach, so it climbs once, to 2,097,152.
    #[test]
    fn qwen4_35b_climbs_from_its_native_million() {
        let s = ladder(64, 1e7, 1_048_576).unwrap();
        assert_eq!(s.ceilings(), vec![1_048_576, 2_097_152]);
    }
}
