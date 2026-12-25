//! Which generations of a section's stream stand, and ending the ones a caller
//! saw (`docs/replicated_substrate/replication.md` §6.5).
//!
//! A section's stream id is its content address, so a section sealed again
//! lands on the id the retired one had. A caller that decided on a retire
//! before the new seal therefore names the generations it decided about
//! ([`Substrate::section_generations`]): each is ended if it still stands, and
//! a later one is untouched. Two members that sealed one section each hold a
//! generation of it under one id; a retire ends every one it names, so the
//! section reads as gone rather than resolving to another member's older seal.

use super::*;

/// One generation of a section's stream, as its declaration started it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandingGeneration {
    /// Started by a declaration with an identity.
    Stamped(SectionGeneration),
    /// Started by a declaration written before identities.
    Unstamped,
}

impl StandingGeneration {
    /// The generation as a tombstone names it: `None` for the unstamped one.
    pub fn named(self) -> Option<SectionGeneration> {
        match self {
            Self::Stamped(g) => Some(g),
            Self::Unstamped => None,
        }
    }

    /// The generation `runtime`'s declaration started as `writer`'s stream;
    /// `None` when it declares no section.
    fn of(writer: u64, runtime: &StreamRuntime) -> Option<Self> {
        matches!(runtime.decl, Some(StreamDecl::PromptSection(_))).then(|| {
            if runtime.ids.decl.is_none() {
                Self::Unstamped
            } else {
                Self::Stamped(SectionGeneration {
                    writer,
                    oseq: runtime.ids.decl.oseq,
                })
            }
        })
    }
}

impl Substrate {
    /// Every generation of section `stream_id` that stands, one a writer:
    /// empty for a stream with no section declaration.
    pub fn section_generations(&self, stream_id: StreamId) -> Vec<StandingGeneration> {
        self.streams
            .writers_of(stream_id)
            .filter_map(|(writer, runtime)| StandingGeneration::of(writer, runtime))
            .collect()
    }

    /// The generation section `stream_id` resolves to now.
    pub(super) fn resolved_generation(&self, stream_id: StreamId) -> Option<StandingGeneration> {
        let key = self.streams.resolve(stream_id)?;
        StandingGeneration::of(key.writer, self.streams.physical(key)?)
    }

    /// End the generations of `stream_id` in `seen` that still stand, for a
    /// **rebuild**, leaving every resident copy serving. Returns the ones it
    /// ended, for the tombstone records to name.
    ///
    /// [`Self::tombstone_section`] is the corruption path: those bytes must
    /// never be read again, so it releases them. A rebuild retires sound bytes
    /// that are merely stale — compressed under thresholds since changed — and
    /// the conversations reading them now should keep reading them until the
    /// replacement exists. So this only ends the generations
    /// ([`Self::end_section`]): nothing reloads them, the compactor stops
    /// carrying them, and the next triage that asks for the section prefills it
    /// fresh — at the next start, or earlier if this process asks first.
    pub fn retire_section_generations(
        &mut self,
        stream_id: StreamId,
        seen: &[StandingGeneration],
    ) -> Vec<StandingGeneration> {
        let mut ended = self.section_generations(stream_id);
        ended.retain(|g| seen.contains(g));
        for g in &ended {
            self.end_section(stream_id, g.named());
        }
        ended
    }

    /// [`Self::retire_section_generations`] of every generation that stands as
    /// it is called: for a caller deciding now. Nothing is ended, and nothing
    /// returned, for a stream none of whose generations stands.
    pub fn retire_section_generation(&mut self, stream_id: StreamId) -> Vec<StandingGeneration> {
        let standing = self.section_generations(stream_id);
        self.retire_section_generations(stream_id, &standing)
    }

    /// The stream and generation `section`'s copy here was sealed or restored
    /// in, while that generation stands. `None` once it has ended or a later
    /// one replaced it, and for a section with no declared stream: a fault
    /// found in the copy then says nothing of what the stream holds now.
    pub fn section_sealed_in(&self, section: SectionId) -> Option<(StreamId, StandingGeneration)> {
        let entry = self.sections.get(&section)?;
        let stream = self.residences.get(entry.residence).stream_id;
        let generation = entry.generation?;
        self.section_generations(stream)
            .contains(&generation)
            .then_some((stream, generation))
    }

    /// Whether `entry`'s copy is of a generation a tombstone ended on a stream
    /// declared again since: bytes the stream's records must not be written
    /// from.
    pub(super) fn is_of_a_replaced_generation(&self, entry: &SectionEntryData) -> bool {
        let stream = self.residences.get(entry.residence).stream_id;
        matches!(entry.generation, Some(StandingGeneration::Stamped(g))
            if self.ended_sections.is_ended(stream, g))
            && !self.is_section_tombstoned(stream)
    }
}
