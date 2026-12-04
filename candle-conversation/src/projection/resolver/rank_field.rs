//! Which sections a ranking batch's questions compete among
//! (`docs/calibration_ranking.md` §3.1).
//!
//! A section's questions are put in order by how surely each finds its
//! section against the sections that could be mistaken for it — its own
//! file's other sections and its neighbours' — not against every section of
//! the knowledge base: the scan costs its gallery's tokens, so the whole kind
//! (25.7M tokens on BlackWorld) made a question ~35 ms where the batch's
//! field (~0.6M) makes it ~1 ms. The kind's sections are taken in path order,
//! so a batch's owed sections are neighbours already; a batch too small to be
//! a field of its own — a section ranked behind its seal — is widened by the
//! sections beside its own until it is.

use std::collections::BTreeSet;

/// The sections a batch competes among: every one of `owed` (indices into
/// the kind's `n` sections in path order), widened by the sections nearest
/// each until there are at least `want`, or all `n`. Ascending.
pub(super) fn field(owed: &[usize], n: usize, want: usize) -> Vec<usize> {
    let mut out: BTreeSet<usize> = owed.iter().copied().filter(|&j| j < n).collect();
    let mut reach = 1usize;
    while out.len() < want.min(n) && reach < n {
        for &j in owed {
            if let Some(before) = j.checked_sub(reach) {
                out.insert(before);
            }
            if j + reach < n {
                out.insert(j + reach);
            }
        }
        reach += 1;
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A lone section is widened by its neighbours, both ways, to the
    /// field's size**, clipped at the kind's ends.
    #[test]
    fn a_lone_section_is_widened_by_its_neighbours() {
        assert_eq!(field(&[5], 10, 4), vec![3, 4, 5, 6, 7]);
        assert_eq!(field(&[0], 10, 3), vec![0, 1, 2]);
        assert_eq!(field(&[9], 10, 3), vec![7, 8, 9]);
    }

    /// **A batch already a field is its own**; two apart sections each widen.
    #[test]
    fn a_batch_already_a_field_is_its_own() {
        let owed: Vec<usize> = (10..20).collect();
        assert_eq!(field(&owed, 100, 8), owed);
        assert_eq!(field(&[2, 50], 100, 6), vec![1, 2, 3, 49, 50, 51]);
    }

    /// **A kind smaller than the field is taken whole.**
    #[test]
    fn a_small_kind_is_taken_whole() {
        assert_eq!(field(&[1], 3, 512), vec![0, 1, 2]);
        assert_eq!(field(&[], 3, 512), Vec::<usize>::new());
    }
}
