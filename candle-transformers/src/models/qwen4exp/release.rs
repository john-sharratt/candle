//! Which release of the qwen4exp architecture a loaded checkpoint is.
//!
//! The architecture is shared — Qwen3.8-Flash-Next and Qwen4-35B-A3B load
//! through one engine — but the measurements the engine runs under are not.
//! The KV threshold row a C10 edge is placed against (`kv_row`) and the
//! speculation sweep a draft ceiling is fitted from are properties of one
//! checkpoint's weights, so each is looked up by release. A checkpoint of no
//! known release is refused at load rather than run under another model's
//! numbers: a row placed against someone else's edge is either loose enough to
//! corrupt its K/V or tight enough to waste its cache, and nothing reports which.
//!
//! A release is told by its geometry — trunk depth and hidden width — which is
//! what its GGUF declares and what no two releases share.

use super::config::Qwen4ExpConfig;
use crate::models::draft_blend::blend;
use crate::models::qwen38_flash_next_sweep as flash_next_sweep;
use crate::models::qwen4_35b_sweep;
use candle::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Release {
    /// Qwen3.8-Flash-Next: 48 blocks, hidden 2560 (`docs/qwen38_flash_next.md`).
    FlashNext,
    /// Qwen4-35B-A3B: 40 blocks, hidden 2048 (`docs/qwen4_35b_a3b.md`).
    Qwen4_35B,
}

impl Release {
    /// The release a checkpoint of trunk depth `num_layers` and width `hidden`
    /// is.
    pub fn of_geometry(num_layers: usize, hidden: usize) -> Result<Self> {
        match (num_layers, hidden) {
            (48, 2560) => Ok(Self::FlashNext),
            (40, 2048) => Ok(Self::Qwen4_35B),
            (l, h) => candle::bail!(
                "qwen4exp: no release has {l} blocks at hidden {h} — its KV threshold row and \
                 draft sweep are measured per release, so a checkpoint of an unknown one has \
                 neither and is not run under another's"
            ),
        }
    }

    pub fn of(cfg: &Qwen4ExpConfig) -> Result<Self> {
        Self::of_geometry(cfg.num_layers, cfg.hidden_size)
    }

    /// The per-width draft ceiling on a card of `vram_mib`, from this release's
    /// own sweeps.
    pub fn draft_ceilings(self, vram_mib: u64) -> Vec<usize> {
        match self {
            Self::FlashNext => blend(
                &flash_next_sweep::CARD_24GB,
                &flash_next_sweep::CARD_72GB,
                vram_mib,
            ),
            // One card swept: every card reads its row.
            Self::Qwen4_35B => blend(
                &qwen4_35b_sweep::CARD_24GB,
                &qwen4_35b_sweep::CARD_24GB,
                vram_mib,
            ),
        }
    }

    /// What one drafted token costs against a step's fixed cost, as this
    /// release measured it.
    pub fn draft_token_cost(self) -> f32 {
        match self {
            Self::FlashNext => flash_next_sweep::TOKEN_COST,
            Self::Qwen4_35B => qwen4_35b_sweep::TOKEN_COST,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_release_is_told_by_its_geometry() {
        assert_eq!(Release::of_geometry(48, 2560).unwrap(), Release::FlashNext);
        assert_eq!(Release::of_geometry(40, 2048).unwrap(), Release::Qwen4_35B);
        let e = Release::of_geometry(40, 2560).unwrap_err().to_string();
        assert!(e.contains("no release has 40 blocks at hidden 2560"), "{e}");
    }

    /// Each release drafts from its own sweep: on the 3090, Flash-Next's row
    /// opens at 4 and Qwen4-35B's at 3, and each prices a drafted token at its
    /// own measured cost.
    #[test]
    fn each_release_drafts_from_its_own_sweep() {
        let fnx = Release::FlashNext.draft_ceilings(24_576);
        let q4 = Release::Qwen4_35B.draft_ceilings(24_576);
        assert_eq!((fnx[0], q4[0]), (4, 3));
        assert_eq!(q4[1..], [2; 31]);
        assert_eq!(Release::FlashNext.draft_token_cost(), 0.125);
        assert_eq!(Release::Qwen4_35B.draft_token_cost(), 0.19);
    }
}
