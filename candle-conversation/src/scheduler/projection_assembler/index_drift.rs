//! Names the step of a rebuild that moved the slot's index a different
//! distance than its K/V.
//!
//! The finish check (`apply_segments_finish`) says only that a rebuilt slot's
//! index ends some positions past or short of its K/V. That is a fault either
//! way: past, the select reads blocks the slot does not hold, and on
//! WhiteWorld (2026-12-15) one such slot, 10,280 positions past, faulted the
//! card three seconds later. Which piece put the positions there is the
//! question, and only the walk knows it.
//!
//! So the slot is measured where the cut leaves it — the K/V and the index
//! truncated to the same kept pieces, which must agree exactly — and then at
//! each step that follows: the splices, every piece walked onto the tail, the
//! deferred user message and the restored tail. Each step must move the two by
//! the same distance. The first that does not is named, with how far it moved
//! each, on host counters already in hand.

use super::*;

/// Where a slot stands: its K/V's position frontier and its index's coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stand {
    pub(super) held: usize,
    pub(super) covered: usize,
}

impl Stand {
    /// `parent`'s stand, or `None` for a model that keeps no index.
    pub(super) fn of(ctx: &ApplyContext<'_>, parent: SequenceId) -> Option<Stand> {
        let covered = ctx.model.positional_coverage(parent.0)?;
        let held = ctx.session.sequence_position(parent.0).unwrap_or(0);
        Some(Stand { held, covered })
    }
}

/// One step that moved the index a different distance than the K/V: where it
/// started and where it left the slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Parting {
    pub(super) before: Stand,
    pub(super) after: Stand,
}

impl Parting {
    /// Positions the step moved the K/V.
    pub(super) fn kv_moved(&self) -> i64 {
        self.after.held as i64 - self.before.held as i64
    }

    /// Positions the step moved the index.
    pub(super) fn index_moved(&self) -> i64 {
        self.after.covered as i64 - self.before.covered as i64
    }
}

/// The first step of a rebuild that moved the index and the K/V apart, found
/// as the steps land. Reports once per rebuild: what follows a parting
/// inherits it.
#[derive(Debug, Default)]
pub(super) struct IndexDrift {
    last: Option<Stand>,
    seen: bool,
}

impl IndexDrift {
    /// Start measuring where the cut left `parent`. The cut truncates the K/V
    /// and the index to the same kept pieces, so a slot that stands apart here
    /// was cut apart, and that is said at once.
    pub(super) fn after_cut(ctx: &ApplyContext<'_>, parent: SequenceId) -> Self {
        let last = Stand::of(ctx, parent);
        if let Some(s) = last.filter(|s| s.held != s.covered) {
            tracing::warn!(
                slot = parent.0,
                held = s.held,
                covered = s.covered,
                "apply_segments: the cut left the slot's index and K/V at different positions"
            );
        }
        IndexDrift {
            seen: last.is_some_and(|s| s.held != s.covered),
            last,
        }
    }

    /// Start measuring from where `parent` stands now, apart or not: what is
    /// checked from here is only that each step moves the two alike.
    pub(super) fn here(ctx: &ApplyContext<'_>, parent: SequenceId) -> Self {
        IndexDrift {
            last: Stand::of(ctx, parent),
            seen: false,
        }
    }

    /// The step just taken moved the slot to `now`: the parting it made, if
    /// it is the first.
    pub(super) fn step(&mut self, now: Option<Stand>) -> Option<Parting> {
        let now = now?;
        let before = self.last.replace(now)?;
        let parting = Parting { before, after: now };
        if self.seen || parting.kv_moved() == parting.index_moved() {
            return None;
        }
        self.seen = true;
        Some(parting)
    }

    /// [`Self::step`] against `parent` as it stands, reported as `at`.
    pub(super) fn check(
        &mut self,
        ctx: &ApplyContext<'_>,
        parent: SequenceId,
        at: &dyn Fn() -> String,
    ) {
        let Some(p) = self.step(Stand::of(ctx, parent)) else {
            return;
        };
        tracing::warn!(
            slot = parent.0,
            held_before = p.before.held,
            covered_before = p.before.covered,
            held = p.after.held,
            covered = p.after.covered,
            kv_moved = p.kv_moved(),
            index_moved = p.index_moved(),
            at = %at(),
            "apply_segments: this step moved the slot's index a different distance than its K/V"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stand(held: usize, covered: usize) -> Option<Stand> {
        Some(Stand { held, covered })
    }

    fn drift_from(held: usize, covered: usize) -> IndexDrift {
        IndexDrift {
            last: stand(held, covered),
            seen: false,
        }
    }

    /// **The step that moved the index further than the K/V is the one named**,
    /// with how far it moved each: a piece that placed 2,000 positions of K/V
    /// and 12,280 of index is a 10,280-position double count.
    #[test]
    fn the_first_step_that_parts_them_is_named_with_both_moves() {
        let mut d = drift_from(1_000, 1_000);
        assert_eq!(d.step(stand(3_000, 3_000)), None, "moved together");
        let p = d.step(stand(5_000, 15_280)).expect("parted here");
        assert_eq!(
            p.before,
            Stand {
                held: 3_000,
                covered: 3_000
            }
        );
        assert_eq!((p.kv_moved(), p.index_moved()), (2_000, 12_280));
        assert_eq!(
            d.step(stand(5_500, 16_280)),
            None,
            "what follows inherits the parting and is not named again"
        );
    }

    /// A step that moves the K/V without its rows is a parting too.
    #[test]
    fn a_step_that_leaves_the_index_behind_is_named() {
        let mut d = drift_from(0, 0);
        let p = d.step(stand(334, 0)).expect("parted");
        assert_eq!((p.kv_moved(), p.index_moved()), (334, 0));
    }

    /// Moving both the same distance is no parting, whichever way and however
    /// far apart they already stood.
    #[test]
    fn a_step_that_moves_both_alike_is_not_named() {
        let mut d = drift_from(9_000, 9_100);
        assert_eq!(d.step(stand(9_500, 9_600)), None);
        assert_eq!(
            d.step(stand(9_500, 9_600)),
            None,
            "a step that moved nothing"
        );
    }

    /// A model that keeps no index has nothing to part.
    #[test]
    fn a_model_with_no_index_never_reports() {
        let mut d = IndexDrift::default();
        assert_eq!(d.step(None), None);
        assert_eq!(d.step(None), None);
    }
}
