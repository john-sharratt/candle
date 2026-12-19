//! A corrected token's class (`docs/kv_reading_adapter.md` §3.4, §5.3): its
//! section's ordinal band among the corrected sections, its offset band in
//! the section, and whether the section is a knowledge-base member.
//!
//! The classes and the byte the attention kernels read them from are defined
//! beside the kernels' launch arguments
//! (`candle_transformers::models::prefill_utils`); this is the fit's reading
//! of them from a token's place.

use candle_transformers::models::prefill_utils::class_at;

pub use candle_transformers::models::prefill_utils::{
    band, slice_byte, CLASSES, OFFSET_EDGES, ORDINAL_EDGES,
};

use super::super::breakdown::RowPlace;

/// The kind a knowledge-base member carries.
pub const MEMBER: &str = "section";

/// Whether a section of `kind` is a knowledge-base member.
pub fn is_member(kind: &str) -> bool {
    kind == MEMBER
}

/// `place`'s class, in `0..CLASSES`.
pub fn class_of(place: &RowPlace) -> usize {
    class_at(place.offset, place.ordinal, is_member(&place.kind))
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
}
