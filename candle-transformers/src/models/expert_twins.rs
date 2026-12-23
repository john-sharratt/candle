//! The KO formats a card stores an expert's three projections in, where they
//! are not the checkpoint's own twins.
//!
//! A pack's experts are repacked to the twin of the width they are stored at
//! ([`GgmlDType::to_ko`]). A checkpoint published wider than a card should hold
//! resident is repacked narrower instead: from the wide source, so it carries
//! one rounding, where the narrow published file repacked carries two.

use candle::quantized::GgmlDType;

/// The KO format of each projection of every expert in a pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTwins {
    pub gate: GgmlDType,
    pub up: GgmlDType,
    pub down: GgmlDType,
}

impl ExpertTwins {
    /// The part of a pack's file name that names these formats: `q5q5q6` for
    /// `Q5_KO`, `Q5_KO`, `Q6_KO`.
    pub fn tag(&self) -> String {
        [self.gate, self.up, self.down]
            .iter()
            .map(|d| {
                let name = format!("{d:?}").to_lowercase();
                name.strip_suffix("_ko").unwrap_or(&name).to_string()
            })
            .collect()
    }
}

/// The formats Qwen4-35B-A3B's experts take on a card of `vram_gib`, packed
/// from its Q8_0 checkpoint; `None` keeps the checkpoint's own Q8 twin.
///
/// From 64 GiB up every expert stands on the card at 8 bits (34 GB of the 72 GB
/// Blackwell) with room for the conversations beside them. A smaller card
/// streams its experts, and holds fewer of a wider one, so it takes the 5-bit
/// gate and up and the 6-bit down its Q4_K_M pack held at the widest: the same
/// slot, read from the Q8_0 weights.
pub fn qwen4_35b_expert_twins(vram_gib: u64) -> Option<ExpertTwins> {
    (vram_gib < 64).then_some(ExpertTwins {
        gate: GgmlDType::Q5_KO,
        up: GgmlDType::Q5_KO,
        down: GgmlDType::Q6_KO,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_that_holds_every_expert_keeps_eight_bits() {
        assert_eq!(qwen4_35b_expert_twins(72), None);
        assert_eq!(qwen4_35b_expert_twins(64), None);
        for gib in [16, 24, 32, 63] {
            let t = qwen4_35b_expert_twins(gib).expect("a smaller card narrows");
            assert_eq!(t.tag(), "q5q5q6", "{gib} GiB");
        }
    }
}
