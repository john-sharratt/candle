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
}
