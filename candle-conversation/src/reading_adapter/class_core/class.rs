//! A corrected token's class (`docs/kv_reading_adapter.md` §3.4, §5.3): its
//! section's ordinal band among the corrected sections, its offset band in
//! the section, and whether the section is a knowledge-base member.
//!
//! The fit indexes classes from 0. The attention kernels read the class from
//! the slot's chunk table, where 0 marks a token that is not corrected — live
//! text, the first placed section, anything in a seal slot — so a corrected
//! token carries its class plus one there ([`slot_class`]).

use super::super::breakdown::RowPlace;

/// Ordinal bands: the 2nd placed section, the 3rd, the 4th–5th, the 6th–9th,
/// and later (ordinals count the corrected sections from 0).
pub const ORDINAL_EDGES: [usize; 5] = [0, 1, 2, 4, 8];
/// Offset bands: a section's first rows, its next, its body.
pub const OFFSET_EDGES: [usize; 3] = [0, 8, 32];
/// The kind a knowledge-base member carries.
pub const MEMBER: &str = "section";

/// The classes a corrected token falls in.
pub const CLASSES: usize = ORDINAL_EDGES.len() * OFFSET_EDGES.len() * 2;

/// `n`'s band among `edges`, the last edge at or below it.
pub fn band(n: usize, edges: &[usize]) -> usize {
    edges.iter().rposition(|&e| e <= n).unwrap_or(0)
}

/// Whether a section of `kind` is a knowledge-base member.
pub fn is_member(kind: &str) -> bool {
    kind == MEMBER
}

/// The class of a token at `offset` in the corrected section `ordinal`, of a
/// section that is a member or not, in `0..CLASSES`.
pub fn class_at(offset: usize, ordinal: usize, member: bool) -> usize {
    let ordinal = band(ordinal, &ORDINAL_EDGES);
    let offset = band(offset, &OFFSET_EDGES);
    (ordinal * OFFSET_EDGES.len() + offset) * 2 + usize::from(member)
}

/// `place`'s class, in `0..CLASSES`.
pub fn class_of(place: &RowPlace) -> usize {
    class_at(place.offset, place.ordinal, is_member(&place.kind))
}

/// The class the slot's chunk table carries for a corrected token: its class
/// plus one, 0 being a token that is not corrected.
pub fn slot_class(class: usize) -> u8 {
    debug_assert!(class < CLASSES);
    (class + 1) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(offset: usize, ordinal: usize, kind: &str) -> RowPlace {
        RowPlace {
            offset,
            ordinal,
            kind: kind.to_string(),
        }
    }

    /// **A class is ordinal band, offset band and membership**, each place its
    /// own index.
    #[test]
    fn a_class_is_ordinal_offset_and_membership() {
        assert_eq!(class_of(&at(0, 0, "tools")), 0);
        assert_eq!(class_of(&at(0, 0, "section")), 1);
        assert_eq!(class_of(&at(8, 0, "tools")), 2);
        assert_eq!(class_of(&at(500, 0, "section")), 5);
        assert_eq!(class_of(&at(0, 1, "tools")), 6);
        assert_eq!(class_of(&at(40, 3, "section")), 2 * 6 + 5);
        assert_eq!(class_of(&at(40, 99, "section")), CLASSES - 1);
        assert_eq!(CLASSES, 30);
    }

    /// **The slot's class is the class plus one**, so 0 stays uncorrected and
    /// every class fits a byte.
    #[test]
    fn the_slot_class_leaves_zero_uncorrected() {
        assert_eq!(slot_class(0), 1);
        assert_eq!(slot_class(CLASSES - 1), 30);
    }
}
