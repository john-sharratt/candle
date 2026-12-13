//! The tensor names a DeltaNet layer's input projection is stacked from.
//!
//! The projection's parts are `[qkv, z, β, α]`, in that row order. A converter
//! may fuse `attn_qkv_gate` = `[attn_qkv | attn_gate]` and `ssm_beta_alpha` =
//! `[ssm_beta | ssm_alpha]` along the output dim, and it may fuse either pair
//! without the other, so each pair is resolved on its own: its fused name when
//! the checkpoint holds it, else its two separate tensors
//! (`docs/qwen4_35b_a3b.md` gap 1; `loader::load_merged` reads the same way).

/// The pairs in row order: each fused name, then the two it fuses.
const PAIRS: [(&str, [&str; 2]); 2] = [
    ("attn_qkv_gate", ["attn_qkv", "attn_gate"]),
    ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"]),
];

/// The names, under layer prefix `p`, to stack in row order, given which
/// tensors the checkpoint `holds`.
pub fn delta_proj_names(p: &str, holds: impl Fn(&str) -> bool) -> Vec<String> {
    let mut names = Vec::with_capacity(4);
    for (fused, parts) in PAIRS {
        let name = format!("{p}.{fused}.weight");
        match holds(&name) {
            true => names.push(name),
            false => names.extend(parts.iter().map(|t| format!("{p}.{t}.weight"))),
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(held: &[&str]) -> Vec<String> {
        delta_proj_names("blk.0", |n| held.contains(&n))
    }

    #[test]
    fn both_pairs_fused() {
        assert_eq!(
            names(&["blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"]),
            ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"]
        );
    }

    #[test]
    fn neither_pair_fused() {
        assert_eq!(
            names(&[]),
            [
                "blk.0.attn_qkv.weight",
                "blk.0.attn_gate.weight",
                "blk.0.ssm_beta.weight",
                "blk.0.ssm_alpha.weight"
            ]
        );
    }

    /// **Each pair is resolved on its own**: a checkpoint fusing one pair and
    /// not the other loads, in row order, either way round.
    #[test]
    fn one_pair_fused_either_way() {
        assert_eq!(
            names(&["blk.0.attn_qkv_gate.weight"]),
            [
                "blk.0.attn_qkv_gate.weight",
                "blk.0.ssm_beta.weight",
                "blk.0.ssm_alpha.weight"
            ]
        );
        assert_eq!(
            names(&["blk.0.ssm_beta_alpha.weight"]),
            [
                "blk.0.attn_qkv.weight",
                "blk.0.attn_gate.weight",
                "blk.0.ssm_beta_alpha.weight"
            ]
        );
    }
}
