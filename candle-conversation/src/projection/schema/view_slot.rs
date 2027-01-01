//! A view slot: a part of the prompt the world fills (`docs/perception_view.md` §2).
//!
//! A slot is a reserved range cut into spots of one size. Each spot is an ordinary
//! section of the prompt that holds the slot's blank and is padded to its spot, so
//! the prompt is sealed, placed and read around the blanks as around any section. A
//! conversation whose world fills a spot reads another section in the blank's place,
//! at the same positions; everything else of the prompt stays as it was.
//!
//! The recurrence of whatever follows a slot runs past it, since what fills a spot is
//! not known when that is computed ([`SystemPromptSchema::recurrent`]).

use super::super::ids::SectionId;
use super::super::prefix_item::PrefixItem;
use super::{SystemPromptItem, SystemPromptSchema};

/// One slot, as the schema declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewSlot {
    /// What the world fills it by.
    pub name: String,
    /// The world's address it is filled from.
    pub from: String,
    /// The file its blank is written in.
    pub blank: String,
    /// The section each spot holds while nothing fills it, in order.
    pub blanks: Vec<SectionId>,
    /// The positions each spot takes, whatever it holds.
    pub spot_tokens: usize,
    /// Whether what last filled it is kept: written to the log, read by everybody of one
    /// scope until what replaces it is sealed, and waited for by no turn.
    pub kept: bool,
}

impl SystemPromptSchema {
    /// The view slot `name`.
    pub fn view_named(&self, name: &str) -> Option<&ViewSlot> {
        self.views.iter().find(|v| v.name == name)
    }

    /// The slot whose blank `section` is.
    pub fn view_of_blank(&self, section: SectionId) -> Option<&ViewSlot> {
        self.views.iter().find(|v| v.blanks.contains(&section))
    }

    /// What a recurrence runs through of `prefix`, which attention reads whole:
    /// collection members are left out, because a projection picks among them, and a
    /// view's blank is a hole of its `tokens`, because the world fills it.
    pub fn recurrent(
        &self,
        prefix: impl IntoIterator<Item = PrefixItem>,
        tokens: impl Fn(SectionId) -> usize,
    ) -> Vec<PrefixItem> {
        prefix
            .into_iter()
            .filter_map(|item| match item.section() {
                Some(id) if self.is_collection_member(id) => None,
                Some(id) if self.view_of_blank(id).is_some() => Some(PrefixItem::Hole(tokens(id))),
                _ => Some(item),
            })
            .collect()
    }

    /// Put section `with`, of `content`, where `blank` stands. Whether the prompt
    /// holds that blank.
    pub(in super::super) fn fill_spot(
        &mut self,
        blank: SectionId,
        with: SectionId,
        content: &str,
    ) -> bool {
        if self.view_of_blank(blank).is_none() {
            return false;
        }
        let spot = self.items.iter_mut().find_map(|item| match item {
            SystemPromptItem::Section(s) if s.id == blank => Some(s),
            _ => None,
        });
        match spot {
            Some(spot) => {
                spot.id = with;
                spot.content = content.to_string();
                true
            }
            None => false,
        }
    }
}
