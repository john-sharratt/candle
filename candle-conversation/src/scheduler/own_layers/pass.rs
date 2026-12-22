//! How each pass of the sections' own prefill is packed.
//!
//! As a section ingest's chunk is ([`section_pack::pack`]): each section
//! advances by the smaller of what it has left and the forward's token budget,
//! packing stops at the budget, and a section that has not started claims its
//! recurrent store only as the ground pays for it. One rule is the prefill's
//! own: no pass leaves a section a single token. A one-token prefill row is
//! routed through the decode path, which makes room on every layer the stream
//! steps, and a section's own prefill holds borrowed chunks on all but its first
//! layers.
//!
//! [`section_pack::pack`]: super::super::section_pack::pack

use super::super::section_pack::{self, Candidate};

/// The sections the next pass carries, as `(section index, tokens advanced)`:
/// [`section_pack::pack`] over what each has left, with an advance that would
/// leave one token shortened by one — or, at two tokens, lengthened to take
/// all three.
pub(super) fn own_pass(
    remaining: &[usize],
    started: &[bool],
    cap: usize,
    fresh_allowed: usize,
) -> Vec<(usize, usize)> {
    let pending: Vec<usize> = (0..remaining.len()).filter(|&i| remaining[i] > 0).collect();
    let candidates: Vec<Candidate> = pending
        .iter()
        .map(|&i| Candidate {
            remaining: remaining[i],
            fresh: !started[i],
        })
        .collect();
    section_pack::pack(&candidates, cap, fresh_allowed)
        .into_iter()
        .map(|(k, advance)| {
            let i = pending[k];
            let advance = match remaining[i] - advance {
                1 if advance > 2 => advance - 1,
                1 => remaining[i],
                _ => advance,
            };
            (i, advance)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sections that fit ride whole, in order; a finished one is passed over.
    #[test]
    fn sections_that_fit_ride_whole() {
        assert_eq!(
            own_pass(&[40, 0, 25], &[false, true, false], 100, usize::MAX),
            vec![(0, 40), (2, 25)]
        );
    }

    /// A long section advances by the budget, and never to one token short of
    /// its end.
    #[test]
    fn no_pass_leaves_a_single_token() {
        assert_eq!(own_pass(&[65], &[false], 64, usize::MAX), vec![(0, 63)]);
        assert_eq!(own_pass(&[2], &[true], 64, usize::MAX), vec![(0, 2)]);
        assert_eq!(own_pass(&[3], &[false], 2, usize::MAX), vec![(0, 3)]);
    }

    /// The ground decides how many unstarted sections claim a store; a started
    /// one rides past those it turns away.
    #[test]
    fn the_ground_bounds_the_sections_that_start() {
        assert_eq!(
            own_pass(&[10, 10, 10], &[false, false, true], 100, 1),
            vec![(0, 10), (2, 10)]
        );
    }
}
