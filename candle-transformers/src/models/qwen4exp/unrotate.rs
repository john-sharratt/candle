//! An indexer query turned back from its position.
//!
//! The indexer rotates a query at its own position and scales the rotated channels
//! by its rung's `m²`; index keys are stored un-rotated. What scores stored keys
//! outside a slot, where they have no position, takes both sides un-rotated.

/// Undo `head`'s rotation in place: pair `f` is channels `(f, f + pairs)`, turned by
/// `cos_sin(f)` and scaled by `scale`. The channels past the pairs were never turned.
pub fn unrotate(head: &mut [f32], pairs: usize, scale: f32, cos_sin: impl Fn(usize) -> (f32, f32)) {
    for f in 0..pairs {
        let (c, s) = cos_sin(f);
        let (lo, hi) = (head[f] / scale, head[f + pairs] / scale);
        head[f] = c * lo + s * hi;
        head[f + pairs] = c * hi - s * lo;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A turned query comes back as it was**: two pairs turned by 0.3 and 1.1 and
    /// scaled by 1.5, and a fifth channel no pair holds.
    #[test]
    fn a_turned_query_comes_back() {
        let was = [0.5f32, -2.0, 3.0, 0.25, 7.0];
        let angles = [0.3f32, 1.1];
        let cos_sin = |f: usize| (angles[f].cos(), angles[f].sin());
        let mut q = was;
        for f in 0..2 {
            let (c, s) = cos_sin(f);
            q[f] = (was[f] * c - was[f + 2] * s) * 1.5;
            q[f + 2] = (was[f + 2] * c + was[f] * s) * 1.5;
        }
        unrotate(&mut q, 2, 1.5, cos_sin);
        for (a, b) in q.iter().zip(&was) {
            assert!((a - b).abs() < 1e-6, "{a} against {b}");
        }
        assert_eq!(q[4], 7.0);
    }
}
