//! A model's signature parameters: which three layers are signed, how each
//! layer's dims are ordered and grouped for the level bits, which dims are
//! massive (`docs/provenance_signature_v2.md` §2).
//!
//! **Places.** A head's dims are stored in the model's order of importance,
//! not the kernels' order: place `p` holds the kernel-order dim
//! `order[l][p]`. Places run in three bands, each a whole number of the scan's
//! 32-dim MMA steps, so a place's level bit is a fixed shift of it:
//! - `[0, 2P)`: the `P` rotary pairs, place `p` and place `p + P` the two halves
//!   of pair `p`, one level each;
//! - `[2P, 2P + S)`: `S` single dims, one level each;
//! - `[2P + S, head_dim)`: the rest in fours, one level a four.
//!
//! Every layout has [`LEVEL_GROUPS`] groups, so the level bits are 16 bytes a
//! layer whatever the model.

use sha2::{Digest, Sha256};

/// Signed layers a signature holds.
pub const SIG_LAYERS: usize = 3;

/// Level groups a layer: 128 bits, 16 bytes.
pub const LEVEL_GROUPS: usize = 128;

/// The scan's MMA step: every band starts and ends on a multiple of it.
pub const K_STEP: usize = 32;

/// How a layer's places are grouped for the level bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupLayout {
    /// Rotary pairs, `P`.
    pub pairs: usize,
    /// Single dims, `S`.
    pub singles: usize,
    /// Groups of four, `F`.
    pub fours: usize,
}

impl GroupLayout {
    /// The layout for a head of `head_dim` dims with `rotary_pairs` rotary
    /// pairs: the pairs first, then as many singles and fours as fill
    /// [`LEVEL_GROUPS`] groups exactly. `None` when no whole layout fits, or
    /// when a band would not end on a [`K_STEP`].
    pub fn of(head_dim: usize, rotary_pairs: usize) -> Option<Self> {
        let rest_dims = head_dim.checked_sub(2 * rotary_pairs)?;
        let rest_groups = LEVEL_GROUPS.checked_sub(rotary_pairs)?;
        // singles + fours = rest_groups and singles + 4·fours = rest_dims.
        let extra = rest_dims.checked_sub(rest_groups)?;
        if extra % 3 != 0 {
            return None;
        }
        let fours = extra / 3;
        let singles = rest_groups.checked_sub(fours)?;
        let l = Self {
            pairs: rotary_pairs,
            singles,
            fours,
        };
        let bands = [2 * l.pairs, l.singles, 4 * l.fours];
        bands.iter().all(|b| b % K_STEP == 0).then_some(l)
    }

    /// Dims a head: `2P + S + 4F`.
    pub fn head_dim(&self) -> usize {
        2 * self.pairs + self.singles + 4 * self.fours
    }

    /// The level group of place `p`.
    pub fn group_of(&self, p: usize) -> usize {
        let (pp, s) = (self.pairs, self.singles);
        if p < 2 * pp {
            p % pp.max(1)
        } else if p < 2 * pp + s {
            pp + (p - 2 * pp)
        } else {
            pp + s + (p - 2 * pp - s) / 4
        }
    }

    /// The places in group `g`.
    pub fn group_size(&self, g: usize) -> usize {
        if g < self.pairs {
            2
        } else if g < self.pairs + self.singles {
            1
        } else {
            4
        }
    }
}

/// One model's signature parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SigParams {
    /// The signed layers, as model layer indices (L15, L43, L47 on Qwen4Exp).
    pub layers: [u16; SIG_LAYERS],
    /// The same layers as capture indices: their places among the model's
    /// capture layers, which is how a band of captured Q is indexed.
    pub capture: [u16; SIG_LAYERS],
    /// KV heads a layer.
    pub n_kv_head: usize,
    /// Dims a head.
    pub head_dim: usize,
    /// The level groups.
    pub layout: GroupLayout,
    /// Each layer's order: place → kernel-order dim. A permutation of
    /// `0..head_dim` whose first `2P` places are the rotary pairs.
    pub order: [Vec<u16>; SIG_LAYERS],
    /// Each layer's massive dims, kernel order: left out of a probe's int8
    /// scale, and saturating in it.
    pub massive: [Vec<u16>; SIG_LAYERS],
    /// The level threshold: a group is large at `τ` × the layer's mean |q|.
    pub tau: f32,
}

impl SigParams {
    /// Why these parameters cannot sign anything, or `None`.
    pub fn invalid(&self) -> Option<String> {
        if self.layout.head_dim() != self.head_dim {
            return Some(format!(
                "the layout covers {} dims of {}",
                self.layout.head_dim(),
                self.head_dim
            ));
        }
        if self.n_kv_head != 2 {
            return Some(format!(
                "a layer holds {} KV heads; the 512-dim scan step needs 2",
                self.n_kv_head
            ));
        }
        for (l, order) in self.order.iter().enumerate() {
            let mut seen = vec![false; self.head_dim];
            for &d in order {
                match seen.get_mut(d as usize) {
                    Some(s) if !*s => *s = true,
                    _ => return Some(format!("layer {l}'s order is no permutation")),
                }
            }
            if order.len() != self.head_dim {
                return Some(format!("layer {l}'s order has {} places", order.len()));
            }
        }
        // The capture compares integer sums, with τ in quarters.
        if !(self.tau.is_finite() && self.tau > 0.0 && (self.tau * 4.0).fract() == 0.0) {
            return Some(format!("τ {} is not a positive multiple of ¼", self.tau));
        }
        None
    }

    /// The stamp a record carries: a digest of everything that decides what
    /// its bits mean — the layers, the geometry, the layout, the orders and τ.
    /// The massive dims shape only a probe's int8 scale, never a stored bit,
    /// so they are left out.
    pub fn stamp(&self) -> u64 {
        let mut h = Sha256::new();
        for l in self.layers.iter().chain(&self.capture) {
            h.update(l.to_le_bytes());
        }
        for v in [
            self.n_kv_head,
            self.head_dim,
            self.layout.pairs,
            self.layout.singles,
            self.layout.fours,
        ] {
            h.update((v as u32).to_le_bytes());
        }
        for order in &self.order {
            for d in order {
                h.update(d.to_le_bytes());
            }
        }
        h.update(self.tau.to_le_bytes());
        u64::from_le_bytes(h.finalize()[..8].try_into().expect("8 bytes"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Qwen4Exp's head fills the 128 groups exactly**: 32 rotary pairs, 64
    /// singles and 32 fours over 256 dims, each band whole MMA steps.
    #[test]
    fn qwen4exp_fills_the_groups_exactly() {
        let l = GroupLayout::of(256, 32).unwrap();
        assert_eq!(
            l,
            GroupLayout {
                pairs: 32,
                singles: 64,
                fours: 32
            }
        );
        assert_eq!(l.head_dim(), 256);
        // The pair halves 32 apart share a group; singles one each; fours.
        assert_eq!((l.group_of(0), l.group_of(32)), (0, 0));
        assert_eq!((l.group_of(31), l.group_of(63)), (31, 31));
        assert_eq!((l.group_of(64), l.group_of(127)), (32, 95));
        assert_eq!((l.group_of(128), l.group_of(131)), (96, 96));
        assert_eq!((l.group_of(132), l.group_of(255)), (97, 127));
        assert_eq!(
            (l.group_size(0), l.group_size(32), l.group_size(96)),
            (2, 1, 4)
        );
    }

    /// **A head no whole layout fits is refused**: too many rotary pairs, or
    /// bands off the MMA step.
    #[test]
    fn a_head_no_layout_fits_is_refused() {
        assert_eq!(GroupLayout::of(256, 129), None);
        assert_eq!(GroupLayout::of(128, 32), None);
        assert_eq!(GroupLayout::of(256, 16), None);
    }

    fn params() -> SigParams {
        let ident: Vec<u16> = (0..256).collect();
        SigParams {
            layers: [15, 43, 47],
            capture: [3, 10, 11],
            n_kv_head: 2,
            head_dim: 256,
            layout: GroupLayout::of(256, 32).unwrap(),
            order: [ident.clone(), ident.clone(), ident],
            massive: [vec![], vec![], vec![18]],
            tau: 1.5,
        }
    }

    /// **The stamp follows what the bits mean**, and not the massive dims.
    #[test]
    fn the_stamp_follows_what_the_bits_mean() {
        let p = params();
        assert_eq!(p.invalid(), None);
        let base = p.stamp();
        let mut other = p.clone();
        other.massive[0] = vec![1, 2];
        assert_eq!(other.stamp(), base);
        let mut other = p.clone();
        other.order[1].swap(0, 1);
        assert_ne!(other.stamp(), base);
        let mut other = p.clone();
        other.layers[0] = 7;
        assert_ne!(other.stamp(), base);
        let mut other = p.clone();
        other.tau = 1.25;
        assert_ne!(other.stamp(), base);
    }

    /// **Parameters that cannot sign are refused, saying why.**
    #[test]
    fn bad_parameters_are_refused() {
        let mut p = params();
        p.order[2][5] = 4;
        assert_eq!(
            p.invalid().as_deref(),
            Some("layer 2's order is no permutation")
        );
        let mut p = params();
        p.n_kv_head = 4;
        assert_eq!(
            p.invalid().as_deref(),
            Some("a layer holds 4 KV heads; the 512-dim scan step needs 2")
        );
    }
}
