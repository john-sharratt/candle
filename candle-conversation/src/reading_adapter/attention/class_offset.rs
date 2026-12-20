//! A class's mean displacement, fitted on some draws and applied to others
//! (`docs/kv_placed_unmask_theory.md` §3, Tier A).
//!
//! For every KV layer, KV head and class of a corrected row (its section's
//! ordinal band, its offset band, whether a member: `class_core::class_of`),
//! the mean over the fitting draws' rows of `k_sealed − k_fresh` and of
//! `v_sealed − v_fresh`, un-rotated. Applied, a sealed row is read less its
//! class's mean: in the dims that never rotate a constant K shift is a score
//! bias `q·c/√d` the same for every row of a class, and a V shift is a
//! constant added to what the class contributes — both a kernel applies per
//! class at the switch it already takes.

use candle_transformers::models::reading_adapter::OffsetsHost;

use super::rope::{Band, Rotary};
use crate::reading_adapter::class_core::CLASSES;

/// The running sums of one (layer, head, class).
#[derive(Debug, Clone, Default, PartialEq)]
struct Sums {
    k: Vec<f64>,
    v: Vec<f64>,
    n: u64,
}

/// The fitted means, `[layer][head][class]`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClassOffsets {
    sums: Vec<Vec<Vec<Sums>>>,
}

impl ClassOffsets {
    fn at(&mut self, layer: usize, head: usize, class: usize) -> &mut Sums {
        if self.sums.len() <= layer {
            self.sums.resize(layer + 1, Vec::new());
        }
        let heads = &mut self.sums[layer];
        if heads.len() <= head {
            heads.resize(head + 1, vec![Sums::default(); CLASSES]);
        }
        &mut heads[head][class]
    }

    /// Count one row's displacements `dk`, `dv` (un-rotated) of `class`.
    pub fn add(&mut self, layer: usize, head: usize, class: usize, dk: &[f64], dv: &[f64]) {
        let s = self.at(layer, head, class);
        if s.n == 0 {
            s.k = vec![0.0; dk.len()];
            s.v = vec![0.0; dv.len()];
        }
        for (a, x) in s.k.iter_mut().zip(dk) {
            *a += x;
        }
        for (a, x) in s.v.iter_mut().zip(dv) {
            *a += x;
        }
        s.n += 1;
    }

    /// The mean K displacement of a class, restricted to the dims `rotary`
    /// calls flat (zero elsewhere), and the mean V displacement; `None` for
    /// a class no fitting row held.
    pub fn means(
        &self,
        rotary: &Rotary,
        layer: usize,
        head: usize,
        class: usize,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let s = self.sums.get(layer)?.get(head)?.get(class)?;
        if s.n == 0 {
            return None;
        }
        let n = s.n as f64;
        let flat = |(x, &b): (&f64, &Band)| if b == Band::Flat { x / n } else { 0.0 };
        let k = s.k.iter().zip(rotary.bands()).map(flat).collect();
        let v = s.v.iter().map(|x| x / n).collect();
        Some((k, v))
    }

    /// The fit's KV layers, heads and head width, `None` before any row.
    pub fn shape(&self) -> Option<(usize, usize, usize)> {
        let heads = self.sums.iter().map(Vec::len).max()?;
        let d = self
            .sums
            .iter()
            .flatten()
            .flatten()
            .find(|s| s.n > 0)
            .map(|s| s.k.len())?;
        Some((self.sums.len(), heads, d))
    }

    /// The K means as the model installs them (`OffsetsHost`): `layers` KV
    /// layers of `n_kv_head` heads, each `[head][class][dim]` in BF16 — a
    /// class no fitting row held is zero, which biases nothing.
    pub fn host(&self, rotary: &Rotary, layers: usize, n_kv_head: usize) -> OffsetsHost {
        let d = rotary.head_dim();
        let layers = (0..layers)
            .map(|l| {
                let mut bytes = Vec::with_capacity(n_kv_head * CLASSES * d * 2);
                for h in 0..n_kv_head {
                    for c in 0..CLASSES {
                        let k = self
                            .means(rotary, l, h, c)
                            .map_or_else(|| vec![0.0; d], |(k, _)| k);
                        for x in k {
                            bytes.extend(half::bf16::from_f64(x).to_le_bytes());
                        }
                    }
                }
                bytes
            })
            .collect();
        OffsetsHost {
            head_dim: d,
            n_kv_head,
            layers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A class's mean is its rows' mean, K in the flat dims only**: two rows
    /// of class 3 at layer 1, head 0, over a head of 2 dims — with no rotary
    /// pair both dims are flat; with one, neither is.
    #[test]
    fn a_classes_mean_is_its_rows_mean() {
        let mut c = ClassOffsets::default();
        c.add(1, 0, 3, &[1.0, 2.0], &[4.0, 0.0]);
        c.add(1, 0, 3, &[3.0, 4.0], &[0.0, 2.0]);
        let flat = Rotary::new(0, 10000.0, 2).unwrap();
        assert_eq!(
            c.means(&flat, 1, 0, 3),
            Some((vec![2.0, 3.0], vec![2.0, 1.0]))
        );
        assert_eq!(c.means(&flat, 1, 0, 4), None);
        assert_eq!(c.means(&flat, 0, 0, 3), None);
        // One pair over a head of 2: dims 0 and 1 are the pair, so no K dim is flat.
        let paired = Rotary::new(1, 10000.0, 2).unwrap();
        assert_eq!(
            c.means(&paired, 1, 0, 3).map(|(k, _)| k),
            Some(vec![0.0, 0.0])
        );
    }

    /// **The installed offsets are the K means in BF16, every other class
    /// zero**: layer 1's class 3 mean (2, 3) lands at its head's class 3, and
    /// layer 0, which nothing fitted, is all zero.
    #[test]
    fn the_installed_offsets_are_the_k_means_in_bf16() {
        let mut c = ClassOffsets::default();
        c.add(1, 0, 3, &[1.0, 2.0], &[0.0, 0.0]);
        c.add(1, 0, 3, &[3.0, 4.0], &[0.0, 0.0]);
        let flat = Rotary::new(0, 10000.0, 2).unwrap();
        assert_eq!(c.shape(), Some((2, 1, 2)));
        assert_eq!(ClassOffsets::default().shape(), None);
        let host = c.host(&flat, 2, 1);
        assert_eq!(
            (host.head_dim, host.n_kv_head, host.layers.len()),
            (2, 1, 2)
        );
        assert_eq!(host.layers[0].len(), CLASSES * 2 * 2);
        assert!(host.layers[0].iter().all(|&b| b == 0));
        // 2.0 is BF16 0x4000, 3.0 is 0x4040.
        assert_eq!(&host.layers[1][3 * 4..3 * 4 + 4], &[0x00, 0x40, 0x40, 0x40]);
        assert!(host.layers[1][..3 * 4].iter().all(|&b| b == 0));
    }
}
