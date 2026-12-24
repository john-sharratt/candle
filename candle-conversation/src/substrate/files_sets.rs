//! Each dialogue's working set of the knowledge base's sections, on the
//! substrate beside its working set (`docs/provenance_system_collection.md`
//! §4): read by the projection, folded by every scan, its placed order kept
//! by every fill.

use std::collections::HashMap;
use std::sync::Arc;

use super::Substrate;
use crate::files::scope::{Candidate, RangeScope};
use crate::files::{FileKey, FilesPin, FilesSet, Lead, MandatoryFiles, SectionKey};
use crate::projection::{GroupId, TimelineId};

impl Substrate {
    /// `target`'s files set, when it has one.
    pub fn files_set_of(&self, target: TimelineId) -> Option<&FilesSet> {
        self.files_sets.get(&target).map(|s| &**s)
    }

    /// `target`'s question's first reading chose `sections`, best first
    /// ([`FilesSet::choose`]).
    pub fn files_choose(
        &mut self,
        target: TimelineId,
        sections: &[(SectionKey, FileKey, GroupId)],
    ) {
        Arc::make_mut(self.files_sets.entry(target).or_default()).choose(sections);
    }

    /// A window of `target`'s question's reasoning chose `sections`, best
    /// first: those its files set does not hold join it
    /// ([`FilesSet::widen`]). The sections that joined; none when `target`
    /// has no set, since a question's first reading makes it.
    pub fn files_widen(
        &mut self,
        target: TimelineId,
        sections: &[(SectionKey, FileKey, GroupId)],
    ) -> Vec<SectionKey> {
        match self.files_sets.get_mut(&target) {
            Some(set) => Arc::make_mut(set).widen(sections),
            None => Vec::new(),
        }
    }

    /// Experience proposed `sections` for `target`, best first: those its
    /// files set does not hold join it below every member
    /// ([`FilesSet::propose`]). The sections that joined; none when `target`
    /// has no set.
    pub fn files_propose(
        &mut self,
        target: TimelineId,
        sections: &[(SectionKey, FileKey, GroupId)],
    ) -> Vec<SectionKey> {
        match self.files_sets.get_mut(&target) {
            Some(set) => Arc::make_mut(set).propose(sections),
            None => Vec::new(),
        }
    }

    /// Record `scope` as the range a projection of `target` placed.
    pub fn files_scope(&mut self, target: TimelineId, scope: RangeScope) {
        Arc::make_mut(self.files_sets.entry(target).or_default()).set_scope(scope);
    }

    /// The hit `rates` of `target`'s question's first reading, folded into its
    /// files set's hit momentum before the opening projection orders the range
    /// by it, as the first decode step would (`docs/placed_section_layout.md`
    /// §3.2). Empty `rates` change nothing.
    pub fn files_read_first(&mut self, target: TimelineId, rates: &HashMap<SectionKey, f32>) {
        if let Some(set) = self.files_sets.get_mut(&target) {
            let set = Arc::make_mut(set);
            set.observe_hits(rates);
            // A held lead stands above every section the reading rated.
            set.seat_lead();
        }
    }

    /// `target`'s next question leads with `lead` (`files::lead`): placed
    /// first by its first reading, seated beside the question and held until
    /// [`Self::files_release_lead`].
    pub fn files_lead(&mut self, target: TimelineId, lead: Lead) {
        Arc::make_mut(self.files_sets.entry(target).or_default()).set_lead(lead);
    }

    /// A tool's read of the knowledge base asked for `sections`, best first:
    /// `target`'s next projection seats them beside the question
    /// ([`FilesSet::promote`]).
    pub fn files_promote(
        &mut self,
        target: TimelineId,
        sections: &[(SectionKey, FileKey, GroupId)],
    ) {
        if !sections.is_empty() {
            Arc::make_mut(self.files_sets.entry(target).or_default()).promote(sections);
        }
    }

    /// Release `target`'s held lead to the range's ordinary order; whether one
    /// was held.
    pub fn files_release_lead(&mut self, target: TimelineId) -> bool {
        self.files_sets
            .get_mut(&target)
            .is_some_and(|set| set.lead.is_some() && Arc::make_mut(set).release_lead())
    }

    /// A step of `target`'s range. When `placed_read` — the step counted the
    /// selection's queries, so it says how the placed sections were read — its
    /// hit `rates` fold into the hit momentum. `relock`, when a projection has
    /// ordered the range since the locks were taken and says whether the range
    /// is engaged, takes them again where its files now stand
    /// ([`FilesSet::relock`]). `candidates` whose rate would hold the lock's
    /// edge then enter the range's empty positions, each bringing its `groups`
    /// entry ([`FilesSet::admit`], [`FilesSet::step_bars`]). How many entered.
    pub fn files_step(
        &mut self,
        target: TimelineId,
        rates: &HashMap<SectionKey, f32>,
        placed_read: bool,
        relock: Option<bool>,
        candidates: &[Candidate],
        groups: &HashMap<SectionKey, Vec<Candidate>>,
    ) -> usize {
        let Some(set) = self.files_sets.get_mut(&target) else {
            return 0;
        };
        let set = Arc::make_mut(set);
        if placed_read {
            set.observe_hits(rates);
        }
        if let Some(engaged) = relock {
            set.relock(engaged);
        }
        let bars = set.step_bars(rates);
        let rate = |k: SectionKey| rates.get(&k).copied().unwrap_or(0.0);
        set.admit(rate, candidates, groups, &bars).len()
    }

    /// A reprojection boundary of `target`'s range, ahead of the projection
    /// that orders it: `leaving` leave until the next question
    /// ([`FilesSet::evict_unread`]), and the weakest go until there is room for what
    /// the steps before the next boundary bring ([`FilesSet::make_room`]). How
    /// many left.
    pub fn files_clear_room(&mut self, target: TimelineId, leaving: &[SectionKey]) -> usize {
        let Some(set) = self.files_sets.get_mut(&target) else {
            return 0;
        };
        let set = Arc::make_mut(set);
        set.evict_unread(leaving) + set.make_room()
    }

    /// Keep `files`, read by `target`'s turn, from being placed until its
    /// next question ([`FilesSet::withhold`]).
    pub fn files_withhold(&mut self, target: TimelineId, files: &[FileKey]) {
        if !files.is_empty() {
            Arc::make_mut(self.files_sets.entry(target).or_default())
                .withhold(files.iter().copied());
        }
    }

    /// A new question on `target`: its withheld files may be placed again,
    /// and its range is compacted ([`FilesSet::clear_withheld`]).
    pub fn files_clear_withheld(&mut self, target: TimelineId) {
        if let Some(set) = self.files_sets.get_mut(&target) {
            Arc::make_mut(set).clear_withheld();
        }
    }

    /// Pin what `target`'s knowledge base holds ([`FilesPin`]).
    pub fn files_pin(&mut self, target: TimelineId, pin: FilesPin) {
        Arc::make_mut(self.files_sets.entry(target).or_default()).pin = pin;
    }

    /// Drop `target`'s files set with the conversation.
    pub(super) fn forget_files_set(&mut self, target: TimelineId) {
        self.files_sets.remove(&target);
    }

    /// The knowledge base's mandatory files a turn places, by workspace path,
    /// in order; `tools` whether the turn has any.
    pub fn mandatory_files(&self, tools: bool) -> &[String] {
        self.mandatory_files.paths(tools)
    }

    /// Name the knowledge base's mandatory files (`files::mandatory`).
    pub fn set_mandatory_files(&mut self, files: MandatoryFiles) {
        self.mandatory_files = Arc::new(files);
    }
}
