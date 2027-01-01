//! Which seals keep provenance signatures.
//!
//! Signatures are what the gallery retrieves by, and capturing them is a launch
//! over the sealed blocks and a readback the wave thread waits for. A seal whose
//! signatures nothing would keep captures none.

use super::in_flight::SealAction;
use crate::files::is_member_stream_name;
use crate::projection::SectionId;

/// Whether the seal `action` keeps the signatures of what it seals: a turn's,
/// and those of a member of the knowledge base that is written to the log. No
/// other section is retrieved: a prompt's sections, a submitted one and a view
/// spot are placed by what names them. `transient` says whether a section is
/// held only while something reads it.
pub(super) fn keeps_signatures(
    action: &SealAction,
    transient: impl FnOnce(SectionId) -> bool,
) -> bool {
    match action {
        SealAction::Turn => true,
        SealAction::Section {
            section_id,
            debug_name,
            ..
        } => is_member_stream_name(debug_name) && !transient(*section_id),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::conversation::shared_stream_name;
    use crate::files::member_stream_name;
    use crate::persistence::streams::ContentAddress;
    use crate::SectionSeal;

    fn section(debug_name: String) -> SealAction {
        SealAction::Section {
            section_id: SectionId::new(3),
            tokens: Arc::new(vec![1, 2, 3]),
            address: ContentAddress::default(),
            debug_name,
            seal: SectionSeal::Member { level: 4 },
            own: Vec::new(),
        }
    }

    /// A turn is retrieved by its signatures, whatever else is true of it.
    #[test]
    fn a_turn_keeps_them() {
        assert!(keeps_signatures(&SealAction::Turn, |_| true));
    }

    /// A member keeps them; one held only while it is read writes nothing, so
    /// its seal keeps none.
    #[test]
    fn a_member_written_to_the_log_keeps_them() {
        let member = section(member_stream_name("src/lib.rs"));
        assert!(keeps_signatures(&member, |_| false));
        assert!(!keeps_signatures(&member, |s| s == SectionId::new(3)));
    }

    /// Sections no retrieval names, shared or not, and seals that write no
    /// turn or section.
    #[test]
    fn nothing_else_does() {
        for name in ["system".to_string(), shared_stream_name("journal")] {
            assert!(!keeps_signatures(&section(name), |_| false));
        }
        assert!(!keeps_signatures(&SealAction::None, |_| false));
    }
}
