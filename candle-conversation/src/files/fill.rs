//! What of a kind's sections a projection places
//! (`docs/provenance_system_collection.md` §4, `docs/placed_section_layout.md`
//! §3.5c).
//!
//! The kind's sections go strongest first under the kind's share of the room:
//! each that fits in what is left is placed, and one that does not is passed
//! over for the next. A section brings its group — the rest of its part of its
//! file (`super::groups`) — priced at the group's total: the whole group when
//! it fits in what is left, the section alone when only it does.

use std::collections::HashSet;

use super::key::SectionKey;

/// The sections of `ranked` — strongest first, each sized by `tokens_of`,
/// each bringing the other sections of its `group` with their tokens —
/// placed under `cap` tokens, in rank order, each with the score it was
/// placed at: a group's members its section's, right behind it. A section
/// `tokens_of` does not know is not placed.
pub fn choose(
    ranked: &[(SectionKey, f32)],
    tokens_of: impl Fn(SectionKey) -> Option<usize>,
    group: impl Fn(SectionKey) -> Vec<(SectionKey, usize)>,
    cap: usize,
) -> Vec<(SectionKey, f32)> {
    let mut left = cap;
    let mut taken: HashSet<SectionKey> = HashSet::new();
    let mut out = Vec::new();
    for &(section, score) in ranked {
        if taken.contains(&section) {
            continue;
        }
        let Some(t) = tokens_of(section) else {
            continue;
        };
        if t > left {
            continue;
        }
        let members: Vec<(SectionKey, usize)> = group(section)
            .into_iter()
            .filter(|(k, _)| *k != section && !taken.contains(k))
            .collect();
        let whole = t + members.iter().map(|(_, n)| n).sum::<usize>();
        let members = match whole <= left {
            true => members,
            false => Vec::new(),
        };
        for (k, n) in std::iter::once((section, t)).chain(members) {
            left -= n;
            taken.insert(k);
            out.push((k, score));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alone(_: SectionKey) -> Vec<(SectionKey, usize)> {
        Vec::new()
    }

    /// **Strongest first, each section that fits in what is left, one that
    /// does not passed over for the next**: under 1,000 tokens, a (300) and b
    /// (400) fit; c (500) does not fit the 300 left and is passed over; d
    /// (250) fits.
    #[test]
    fn sections_are_placed_strongest_first_each_that_fits() {
        let (a, b, c, d) = (SectionKey(1), SectionKey(2), SectionKey(3), SectionKey(4));
        let tokens = |s: SectionKey| match s.0 {
            1 => Some(300),
            2 => Some(400),
            3 => Some(500),
            4 => Some(250),
            _ => None,
        };
        let ranked = [
            (a, 900.0),
            (b, 800.0),
            (c, 700.0),
            (d, 600.0),
            (SectionKey(9), 500.0),
        ];
        assert_eq!(
            choose(&ranked, tokens, alone, 1_000),
            vec![(a, 900.0), (b, 800.0), (d, 600.0)]
        );
        assert!(choose(&ranked, tokens, alone, 200).is_empty());
    }

    /// **A section brings its group when the whole fits, at its own score,
    /// and alone when only it does**: under 1,000 tokens a (300) brings x
    /// (200) and y (100) at 900; b (300) would bring z (200), 500 against
    /// the 400 left, so it is placed alone; y, ranked after b, came with a
    /// and is not placed twice.
    #[test]
    fn a_section_brings_its_group_when_the_whole_fits() {
        let (a, b, x, y, z) = (
            SectionKey(1),
            SectionKey(2),
            SectionKey(10),
            SectionKey(11),
            SectionKey(12),
        );
        let tokens = |s: SectionKey| match s.0 {
            1 | 2 => Some(300),
            10 | 12 => Some(200),
            11 => Some(100),
            _ => None,
        };
        let group = |s: SectionKey| match s.0 {
            1 => vec![(x, 200), (y, 100)],
            2 => vec![(z, 200)],
            _ => Vec::new(),
        };
        let ranked = [(a, 900.0), (b, 800.0), (y, 700.0)];
        assert_eq!(
            choose(&ranked, tokens, group, 1_000),
            vec![(a, 900.0), (x, 900.0), (y, 900.0), (b, 800.0)]
        );
    }
}
