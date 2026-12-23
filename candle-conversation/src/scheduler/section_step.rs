//! A decode step's knowledge-base decision (`docs/placed_section_layout.md`
//! §3.2, §3.4, §4.4): the step's hits, read from the mapped summary without a
//! wait, rate each placed section and each resident one out of scope, and
//! each rated section's momentum in the files set takes the step, after the
//! rates the question's first reading gave it (`first_reading`).
//!
//! **What the decode asks for arrives at once; what it no longer reads goes at
//! the boundary.** A resident section at or over the entry bar enters the
//! range's empty positions on this step, moving nothing placed, and the next
//! wave lays it in (`section_relayout`). Everything else waits for the
//! reprojection boundary, whose projection lays the range out anyway: a placed
//! section that has stayed under the eviction bar for its steps leaves, the
//! weakest are cleared until there is room for the next steps' entries, the
//! projection orders the rest by momentum, and the step after it takes the
//! locks where they stand. Laid out at every step that changed anything, one
//! codebase tour's range was rebuilt 454 times in 4.5 minutes, 144 of them for
//! an order alone (BlackWorld, 2026-12-23).
//!
//! The read is the host's alone — the device published the counters after
//! the wave's last sampled layer, and the host already waits for the wave's
//! token ids, which follow — so the step costs no launch, no copy and no
//! wait (`AGENTS.md` invariants 3–4). The counts are summed into the slot's
//! unread parts, so the boundary's reprojection still folds every step's
//! hits into its momentum.

use std::collections::{HashMap, HashSet};

use candle_transformers::models::batched_inference::ManagedBatchedModel;

use super::entering_groups::entering_groups;
use super::projection_assembler::{fold_part, section_rates, selection_rate, SlotState};
use super::reprojection::ReprojectionPolicy;
use super::SequenceId;
use crate::files::scope::{shares, Candidate};
use crate::files::{FilesSet, SectionKey};

/// One step of `slot`, whose projection state is `state`, under `policy`,
/// `boundary` when it ends at a reprojection: whether the range's layout
/// changed, so the view must be laid out again.
pub(super) fn step_sections(
    model: &mut (dyn ManagedBatchedModel + Send),
    state: Option<&mut SlotState>,
    slot: SequenceId,
    policy: &ReprojectionPolicy,
    boundary: bool,
) -> bool {
    let Some(state) = state else {
        return false;
    };
    if state.kb_rounds.is_empty() {
        return false;
    }
    let entered = admit_read(model, state, slot, policy);
    // Whether or not this token carried a read: a verify commits several
    // tokens on one, and a boundary may fall on any of them.
    let left = boundary && clear_room(state, slot, policy);
    entered || left
}

/// A boundary of `slot`: the sections that stopped being read leave, and the
/// weakest until there is room for the steps to the next one
/// (`Substrate::files_clear_room`); whether any left. The projection that
/// follows orders the range, so its locks are taken again after it.
fn clear_room(state: &mut SlotState, slot: SequenceId, policy: &ReprojectionPolicy) -> bool {
    state.kb_locks_taken = false;
    let leaving = std::mem::take(&mut state.kb_leaving);
    let target = policy.target.timeline;
    let left = policy
        .substrate
        .update(|s| s.files_clear_room(target, &leaving));
    if left > 0 {
        state.layout_owed = true;
        tracing::debug!(
            target: "candle_conversation::scheduler::reproject",
            slot = slot.0,
            left,
            unread = leaving.len(),
            "the knowledge base's range cleared room at a boundary",
        );
    }
    left > 0
}

/// The step's hits read: the sections they rate take the step, and those over
/// the entry bar enter; whether any did.
fn admit_read(
    model: &mut (dyn ManagedBatchedModel + Send),
    state: &mut SlotState,
    slot: SequenceId,
    policy: &ReprojectionPolicy,
) -> bool {
    let hits = match model.take_hits(slot.0) {
        Ok(Some(h)) => h,
        Ok(None) => return false,
        Err(e) => {
            tracing::debug!(slot = slot.0, error = %e, "a step's hits not read");
            return false;
        }
    };
    // A read that counted no query says nothing about any section.
    if hits.queries == 0 && hits.shadow_queries == 0 {
        return false;
    }
    let rates = section_rates(&state.hit_keys, &hits, &state.kb_rounds);
    let chance = selection_rate(&hits);
    let placed_read = hits.queries > 0;
    fold_part(&mut state.unread_hits, &state.hit_keys, hits);
    let target = policy.target.timeline;
    let (leaving, candidates, groups, engaged, read_hard) = {
        let read = policy.substrate.read();
        let Some(set) = read.files_set_of(target) else {
            return false;
        };
        let Some(scope) = set.scope.as_ref() else {
            return false;
        };
        let bars = set.step_bars(&rates);
        // The range is engaged while its sections are read, on the mean, at
        // least as the selection reads the whole slot: below it a share of
        // almost nothing would lock the largest of it.
        let placed: Vec<f32> = scope
            .sections()
            .filter_map(|e| rates.get(&e.key).copied())
            .collect();
        let engaged = !placed.is_empty()
            && chance.is_some_and(|c| placed.iter().sum::<f32>() / placed.len() as f32 >= c);
        // Only a read that counted the selection's queries says how the
        // placed sections were read.
        // A held lead counts no step toward leaving (`files::lead`): it reads
        // as over every bar until it is released.
        let held = set.held_lead();
        let leaving = match placed_read {
            true => state.evict_watch.observe(
                scope,
                |k| match Some(k) == held {
                    true => f32::INFINITY,
                    false => rates.get(&k).copied().unwrap_or(0.0),
                },
                &bars,
            ),
            false => Vec::new(),
        };
        let candidates: Vec<Candidate> = state
            .kb_resident
            .iter()
            .filter(|r| !scope.holds(r.key) && rates.contains_key(&r.key))
            .map(|r| r.candidate())
            .collect();
        // What each section over the entry bar brings with it if it enters:
        // its part of its file (`files::groups`), looked up only for those.
        let groups = entering_groups(
            &read,
            scope,
            candidates
                .iter()
                .filter(|c| rates[&c.key] >= bars.entry)
                .map(|c| c.key),
        );
        // The placed sections this step read at or over its entry bar: used,
        // for any pending experience record that ranked them.
        let read_hard: Vec<SectionKey> = match placed_read {
            true => scope
                .sections()
                .filter(|e| rates.get(&e.key).is_some_and(|&r| r >= bars.entry))
                .map(|e| e.key)
                .collect(),
            false => Vec::new(),
        };
        (leaving, candidates, groups, engaged, read_hard)
    };
    state.experience.mark_used(read_hard);
    let read: HashSet<SectionKey> = candidates
        .iter()
        .filter(|c| rates[&c.key] > 0.0)
        .map(|c| c.key)
        .collect();
    state.kb_read.extend(read);
    state.kb_leaving.extend(leaving);
    let relock = (placed_read && !state.kb_locks_taken).then_some(engaged);
    state.kb_locks_taken |= placed_read;
    // Every rated section's momentum takes this step, what orders the range.
    let entered = policy
        .substrate
        .update(|s| s.files_step(target, &rates, placed_read, relock, &candidates, &groups));
    state.kb_steps += 1;
    let changed = entered > 0;
    if changed {
        state.layout_owed = true;
        tracing::debug!(
            target: "candle_conversation::scheduler::reproject",
            slot = slot.0,
            entered,
            "sections entered the knowledge base's range on their hit rates",
        );
    }
    // The range's momenta, top first, on every change and every
    // `MOMENTA_EVERY`th step: what the lock bar is set from.
    if changed || state.kb_steps.is_multiple_of(MOMENTA_EVERY) {
        let read = policy.substrate.read();
        if let Some(set) = read.files_set_of(target) {
            tracing::debug!(
                target: "candle_conversation::scheduler::reproject",
                slot = slot.0,
                step = state.kb_steps,
                changed,
                selection_rate = chance.unwrap_or(0.0),
                engaged,
                locked = set.locked.len(),
                momenta = %range_momenta(set, &rates),
                "the knowledge base's range, top first (share % of its attention/rate, * locked)",
            );
        }
    }
    changed
}

/// Steps between two momenta lines of a range that did not change.
const MOMENTA_EVERY: u64 = 32;

/// `set`'s placed sections top first, each its share of the range's attention
/// in percent and its rate this step on the band, a locked one marked `*`:
/// one token per section, rounded.
fn range_momenta(set: &FilesSet, rates: &HashMap<SectionKey, f32>) -> String {
    let Some(scope) = set.scope.as_ref() else {
        return String::new();
    };
    let share = shares(&set.placed_momenta());
    scope
        .sections()
        .map(|e| {
            let r = rates.get(&e.key).copied().unwrap_or(0.0);
            let lock = if set.locked.contains_key(&e.key) {
                "*"
            } else {
                ""
            };
            match share.get(&e.key) {
                Some(s) => format!("{:.1}/{r:.0}{lock}", 100.0 * s),
                None => format!("-/{r:.0}"),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
