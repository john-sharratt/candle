//! The knowledge base's member entries: naming one, and letting go of the one
//! its name held before.
//!
//! Every seal or restore of a member is a section id of its own, registered
//! under the name its file's record gives it. A member sealed again takes the
//! name from its earlier seal, whose entry nothing resolves to from then on: it
//! goes with the name, its resident K/V and its tokens' count with it. A
//! member's stream is shared (`shared/files/…`), so letting an entry go ends
//! nothing on disk.

use super::*;
use crate::files::files_owner;

impl Substrate {
    /// Name `section` as the member `name`, and release the entry of the
    /// section the name held before ([`Self::release_member`]), which is
    /// returned so the scheduler's own records of it can go too.
    pub fn register_member(&mut self, name: &str, section: SectionId) -> Option<SectionId> {
        let owner = files_owner();
        let before = self
            .owned_sections
            .named(owner, name)
            .filter(|&held| held != section);
        self.owned_sections.register(owner, name, section);
        if let Some(held) = before {
            self.release_member(held);
        }
        before
    }

    /// Remove member `section`'s entry with its hot and warm K/V, leaving its
    /// stream and every other section on it as they are.
    pub fn release_member(&mut self, section: SectionId) {
        let Some(entry) = self.sections.remove(&section) else {
            return;
        };
        self.section_token_total = self.section_token_total.saturating_sub(entry.token_count);
        self.release_dead_residence(entry.residence);
        self.residences.take_warm(entry.residence);
    }
}
