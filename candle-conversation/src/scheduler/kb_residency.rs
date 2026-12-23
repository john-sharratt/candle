//! A slot's knowledge-base residency, chosen at each boundary
//! (`docs/placed_section_layout.md` §3.5, §3.7b).
//!
//! The range's sections stand beside twice their positions in resident ones
//! (`files::scope::resident`): the target's strongest sections that may enter
//! the range during the request, those the shadow scan read since the last
//! boundary first. Each resident section's index page — a section seals one,
//! over all its tokens — is held in the slot's pool at the sampled layers, the
//! rows the shadow scan rates it by at every step.
//!
//! **Its K/V waits in RAM, not on the card and not on the disk.** A section
//! held on disk alone is asked of the persistence thread, which reads it into
//! the warm tier off the wave thread ([`WarmUnit`]), so the step that admits it
//! lifts it at the link's speed. Lifted at the boundary instead, every resident
//! was copied to the card for the few that enter; read from the log there, the
//! lift held the wave thread 0.15-2.2 s; and left to the step that admits
//! them, a codebase tour's entries each read 14-128 MB off the disk between two
//! tokens (BlackWorld, 2026-12-23).
//!
//! The pages come from the sections' page cache (`section_pages`), never the log:
//! on a model the shadow scan rates sections for, a section whose page this
//! process does not hold could never enter at a step, so it is not resident
//! and enters only by a boundary's fill.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use candle_transformers::models::piece_key::PieceKey;

use super::projection_assembler::{held_sections, KbResident};
use super::Scheduler;
use crate::files::scope::{resident, Candidate};
use crate::files::{FilesPin, SectionKey};
use crate::index_pages::StoredPages;
use crate::persistence::warm_asks::WarmUnit;
use crate::projection::{Conversation, SectionId, TimelineId};
use crate::sequence_handle::SequenceId;

/// The most sections one boundary asks into RAM: about half a gigabyte of a
/// code file's sections, 14-35 MB each.
const WARMED_A_BOUNDARY: usize = 24;

impl Scheduler {
    /// Choose `slot`'s resident sections of `target`'s knowledge base, hold
    /// their index pages in its pool and have their K/V brought into RAM; the
    /// page keys the pool keeps for them. A slot whose target has no free range keeps none.
    pub(super) fn refresh_kb_residency(
        &mut self,
        slot: SequenceId,
        conversation: &Conversation,
        target: TimelineId,
    ) -> Vec<PieceKey> {
        let read_since: HashSet<SectionKey> = self
            .slot_projection_state
            .get_mut(&slot)
            .map(|s| std::mem::take(&mut s.kb_read))
            .unwrap_or_default();
        // The sections, with each one's member and index page.
        let chosen: Vec<(Candidate, SectionId, Option<Arc<StoredPages>>)> = {
            let read = conversation.read();
            let Some(set) = read.files_set_of(target) else {
                self.set_kb_resident(slot, Vec::new());
                return Vec::new();
            };
            let (Some(scope), FilesPin::Free) = (set.scope.as_ref(), &set.pin) else {
                self.set_kb_resident(slot, Vec::new());
                return Vec::new();
            };
            let ranked = set.may_enter();
            let wanted: HashSet<SectionKey> = ranked.iter().map(|(k, _)| *k).collect();
            let held = held_sections(&read, &wanted);
            // On a model the shadow scan rates sections for, one with no page
            // to rate it by could never enter at a step: it is not resident.
            let rated = self.model.carries_positional_state();
            let mut pages: HashMap<SectionKey, Arc<StoredPages>> = HashMap::new();
            let candidates: Vec<Candidate> = ranked
                .iter()
                .filter_map(|(k, _)| {
                    let h = held.get(k)?;
                    let page = read
                        .section_stream(h.id)
                        .and_then(|s| self.section_positional.get(s).cloned());
                    match page {
                        Some(p) => {
                            pages.insert(*k, p);
                        }
                        None if rated => return None,
                        None => {}
                    }
                    Some(Candidate {
                        key: *k,
                        tokens: h.tokens,
                        file: h.file,
                        first: h.lines.first,
                        head: h.head,
                    })
                })
                .collect();
            resident(scope, &candidates, |k| read_since.contains(&k))
                .into_iter()
                .map(|c| (c, held[&c.key].id, pages.remove(&c.key)))
                .collect()
        };
        // Their pages, placed in one call; a page already pooled is kept.
        let pooled: HashSet<PieceKey> = self.model.pooled_keys(slot.0).into_iter().collect();
        let mut residents = Vec::with_capacity(chosen.len());
        let mut items: Vec<(&[u8], PieceKey)> = Vec::new();
        let mut keep: Vec<PieceKey> = Vec::new();
        for (c, id, page) in &chosen {
            // A section's payload is one page, the key it is placed under too,
            // so a pooled section shares its rows with a placed one.
            let page = page.as_ref().map(|stored| {
                let key = stored.whole_key();
                keep.push(key);
                if !pooled.contains(&key) {
                    items.push((stored.bytes(), key));
                }
                key
            });
            residents.push(KbResident {
                key: c.key,
                id: *id,
                tokens: c.tokens,
                file: c.file,
                first: c.first,
                head: c.head,
                page,
            });
        }
        if !items.is_empty() {
            if let Err(e) = self.model.pool_positional_states(slot.0, &items) {
                tracing::warn!(slot = slot.0, sections = residents.len(), error = %e,
                    "residency: the resident sections' pages could not be pooled; the shadow \
                     scan does not rate them this request");
                keep.clear();
                for r in &mut residents {
                    r.page = None;
                }
            }
        }
        drop(items);
        let on_disk: Vec<WarmUnit> = {
            let read = conversation.read();
            residents
                .iter()
                .filter(|r| {
                    read.section_tier_state(r.id)
                        .is_some_and(|t| t.cold && !t.warm && !t.hot)
                })
                .filter_map(|r| Some(WarmUnit::Section(r.id, read.section_stream(r.id)?)))
                .collect()
        };
        tracing::debug!(
            target: "candle_conversation::scheduler::pool",
            slot = slot.0,
            resident = residents.len(),
            tokens = residents.iter().map(|r| r.tokens).sum::<usize>(),
            pages = keep.len(),
            on_disk = on_disk.len(),
            "knowledge base residency"
        );
        // The likeliest first, a pass's worth at a time: the rest are asked at
        // the next boundary, and the store's thread is never held for long.
        self.persist_triggers
            .warm(on_disk.into_iter().take(WARMED_A_BOUNDARY).collect());
        self.set_kb_resident(slot, residents);
        keep
    }

    /// `slot`'s resident sections are now `residents`.
    fn set_kb_resident(&mut self, slot: SequenceId, residents: Vec<KbResident>) {
        if let Some(state) = self.slot_projection_state.get_mut(&slot) {
            state.kb_resident = residents;
        }
    }
}
