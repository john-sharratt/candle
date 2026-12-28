//! Whether a compaction pass could lower the frontier, and holding back one that
//! already showed it could not.
//!
//! **A pass is worth its quiesce only if it can lower the frontier.** The frontier —
//! one past the highest live region — is what the weight side loses: the wave tier
//! stands above it and `weight_floor` is measured from there. Packing the KV pools
//! beneath a region another tenant holds moves holes around and lowers nothing.
//! Measured on Flash-Next's 128K prefill: with the QSA index and recurrent state at
//! the top, every KV pass moved the same 4,560 chunks, reclaimed nothing, left the
//! frontier where it was, and drained the device for 0.26–1.8 s before each — the
//! prefill's forwards serialised behind passes that bought nothing. So the gate asks
//! first *who stands at the frontier* ([`PoolShape::frontier_pass`]): a KV arena
//! there is a KV pass's to move, a span tenant's region is the span tenants' pass.
//!
//! **And not again over ground the last pass could not improve.** A pass that ends
//! where it began records the shape it started from and which pass it was, and the
//! gate holds *that* pass until something new is there to pack — a hole opened below
//! the frontier, or an arena gone sparse. It used to reopen on *any* change of
//! occupancy, and a prefill changes occupancy every forward: each one claims chunks
//! and moves the frontier up, so the guard never held while the turn grew, and the
//! same futile pass ran after every forward. Growth alone opens nothing to pack.
//!
//! **A stall belongs to the pass that stalled.** The other pass is a different
//! question about different ground: a span tenant that could not move says nothing
//! about whether the KV arena a later claim put on top of it can. One stall gating
//! both kept a KV pass that could lower the frontier shut until unrelated churn freed
//! a region.

use std::time::Duration;

/// Regions a pass must be able to recover before it is worth its copies: holes
/// below the frontier plus, for the KV pools, arenas a pack would empty.
///
/// **The same bar for both passes.** A span-tenant pass is a batch of whole-block
/// device copies — a recurrent state is ~3 MiB — and offered on a single hole it
/// lowered the frontier by one region at a time, counted that as progress, never
/// stalled, and reran at the gate's pace: the copy-heavy cadence that took the
/// probe's efficiency gate from 98–99% to 76–87%.
pub(super) const MIN_FREEABLE_ARENAS: usize = 8;

/// The occupancy a pass is judged against: regions held, the frontier, the
/// sparse KV arenas beneath it, and the arenas the span tenants could empty by
/// packing their own slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PoolShape {
    pub live: usize,
    pub frontier: usize,
    pub sparse: usize,
    pub tenant_sparse: usize,
}

/// The pass that could lower the frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FrontierPass {
    /// A KV arena (band or record) stands at the frontier, and the pools hold
    /// enough air — holes below it, or arenas a pack would empty — to move it down.
    Kv,
    /// A span tenant's region stands at the frontier — recurrent state, the QSA
    /// index, the provenance gallery — over free ground it could move into.
    SpanTenants,
}

/// One part in this many of the KV side's regions standing clear above the
/// frontier is ample for the wave tier and the next claims.
const CLEAR_SHARE: usize = 4;

/// Free regions below the frontier that are a wide gap: 2 GiB.
const WIDE_GAP: usize = 128;

/// The least time between passes run only because the gap is wide.
const EASY_INTERVAL: Duration = Duration::from_secs(4);

impl PoolShape {
    /// Free regions stranded below the frontier.
    pub fn holes(&self) -> usize {
        self.frontier.saturating_sub(self.live)
    }

    /// Whether ground a pass opens above the frontier has a taker, of the KV
    /// side's `total` regions: the weight side while its zone can still grow, or
    /// the wave tier and the next claims once less than a [`CLEAR_SHARE`]th of
    /// the regions stands clear.
    ///
    /// **A zone holding every weight takes nothing.** Holes below the frontier
    /// are claimed as readily as ground above it, so a lower frontier is worth
    /// a pass's copies and its rewrite of every holder only to something that
    /// must stand above it. On BlackWorld (2026-12-23), every expert resident, a
    /// codebase tour ran 71 passes over 9.4 s of its 205 for ground nobody took.
    pub fn frontier_is_wanted(&self, total: usize, zone_full: bool) -> bool {
        !zone_full || total.saturating_sub(self.frontier) * CLEAR_SHARE < total
    }

    /// Whether the gap below the frontier is wide enough to be worth a pass that
    /// nothing asks for ([`Self::frontier_is_wanted`]), the last pass having ended
    /// `since_last` ago (`None` before the first).
    ///
    /// **Ground nobody takes now is what the next rush meets.** A tenant that
    /// cannot move, landing above a wide gap, holds the weight side off all of it.
    /// So the gap is closed a pass at a time while work runs — one every
    /// [`EASY_INTERVAL`], which the forwards beside it do not feel — and whole once
    /// it stops (`settle`).
    pub fn gap_is_worth_an_easy_pass(&self, since_last: Option<Duration>) -> bool {
        self.holes() >= WIDE_GAP && since_last.is_none_or(|t| t >= EASY_INTERVAL)
    }

    /// The pass that could lower this frontier, given `kv_top`, the highest region
    /// any KV arena holds. `None` when no pass could: nothing is live, or the KV
    /// side holds the top with too little air to move it, or a span tenant holds it
    /// over too few holes to be worth moving — and no span tenant's own arenas are
    /// sparse enough to pack ([`Self::tenant_pass`]).
    pub fn frontier_pass(&self, kv_top: Option<usize>) -> Option<FrontierPass> {
        let top = self.frontier.checked_sub(1)?;
        let pass = if kv_top == Some(top) {
            (self.holes() + self.sparse >= MIN_FREEABLE_ARENAS).then_some(FrontierPass::Kv)
        } else {
            (self.holes() >= MIN_FREEABLE_ARENAS).then_some(FrontierPass::SpanTenants)
        };
        pass.or_else(|| self.tenant_pass())
    }

    /// The pass that recovers free regions, wherever they lie: the KV pass whenever
    /// its pools hold [`MIN_FREEABLE_ARENAS`] arenas a pack would empty, else
    /// [`Self::frontier_pass`].
    ///
    /// **Relief is short of regions, not of frontier.** An arena a pack empties is a
    /// free region below a span tenant as much as at the top, and the next claim
    /// takes the lowest one — but the frontier gate runs no KV pass under a tenant,
    /// so relief there packed nothing and went straight to the weight side.
    /// Measured on blackworld (2026-10-18): recurrent state at the frontier, 201
    /// freeable arenas in the 4 and 8 KiB classes, and relief conceding expert
    /// ground every few seconds with `arenas_packed=0`. The holes such a pass opens
    /// are also what the span tenants' pass then moves the top tenant down into.
    pub fn ground_pass(&self, kv_top: Option<usize>) -> Option<FrontierPass> {
        if self.live > 0 && self.sparse >= MIN_FREEABLE_ARENAS {
            Some(FrontierPass::Kv)
        } else {
            self.frontier_pass(kv_top)
        }
    }

    /// The span tenants' pass when their own arenas are sparse enough to empty
    /// [`MIN_FREEABLE_ARENAS`] of them, wherever those arenas stand.
    ///
    /// **A tenant below the frontier is not a tenant without air.** Its arenas'
    /// free slots are inside regions it holds, so they count as no hole, and a
    /// frontier the KV side holds — or one over too few holes — asks nothing of
    /// it. Over a night of patterns on BlackWorld (2026-10-20) the recurrent
    /// state store stood at up to ~660 regions, every one of them expert
    /// ground. Packing the tenant's own slots downward empties its top arenas,
    /// and an emptied arena's region goes straight back.
    pub fn tenant_pass(&self) -> Option<FrontierPass> {
        (self.tenant_sparse >= MIN_FREEABLE_ARENAS).then_some(FrontierPass::SpanTenants)
    }
}

/// The pass that last failed to improve its ground, and the shape it started
/// from, if the most recent pass did.
#[derive(Debug, Default)]
pub(super) struct CompactionStall {
    stalled_at: Option<(FrontierPass, PoolShape)>,
}

impl CompactionStall {
    /// Whether `pass` over `now` would repeat one that already made no progress:
    /// the same pass stalled last, and nothing has been freed since — no new hole
    /// below the frontier, no arena gone sparser, and the frontier no lower than it
    /// stalled at. A frontier that rose holds it: growth opens nothing to pack.
    ///
    /// **A frontier that fell is new ground, whatever the hole count did.** Its top
    /// region is a different one, usually a different tenant's — the one the
    /// stalled pass could not move let go of it. On BlackWorld (5179, 2026-11-17)
    /// the span tenants' pass stalled under held ground at 1,294 regions over 702
    /// holes; held ground released, the frontier fell to 771 with the provenance
    /// gallery on top over 192 holes, and the gate held the gallery's pass because
    /// 192 is fewer than 702 — the frontier stood there with nothing asked to move it.
    pub fn holds(&self, pass: FrontierPass, now: PoolShape) -> bool {
        self.stalled_at.is_some_and(|(stalled, s)| {
            stalled == pass
                && now.frontier >= s.frontier
                && now.holes() <= s.holes()
                && now.sparse <= s.sparse
                && now.tenant_sparse <= s.tenant_sparse
        })
    }

    /// Record how `pass` ended, `ended` being the pools' shape it left. A pass that
    /// reclaimed no region and left its frontier where it found it stalls the gate
    /// on `ended`; any progress clears it. A pass its time budget clipped is
    /// progress whatever its frontier: it packed a prefix, and the next resumes
    /// from there.
    ///
    /// **The shape it left, not the one it found.** A KV pass that cannot move the
    /// full arena at the top still empties sparse arenas beneath it, and every one
    /// it empties is a hole below the frontier. Stalled on the shape it started
    /// from, those holes read as freed ground at the next wave and reopen the
    /// gate for the same pass.
    pub fn record(&mut self, pass: FrontierPass, ended: PoolShape, outcome: PassOutcome) {
        let progressed = outcome.clipped
            || outcome.reclaimed_regions > 0
            || outcome.frontier_after < outcome.frontier_before;
        self.stalled_at = (!progressed).then_some((pass, ended));
    }
}

/// What a pass reports about its own progress.
#[derive(Debug, Clone, Copy)]
pub(super) struct PassOutcome {
    pub reclaimed_regions: usize,
    pub frontier_before: usize,
    pub frontier_after: usize,
    pub clipped: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: PoolShape = PoolShape {
        live: 690,
        frontier: 703,
        sparse: 9,
        tenant_sparse: 0,
    };

    const KV: FrontierPass = FrontierPass::Kv;

    fn outcome(reclaimed_regions: usize, frontier_after: usize) -> PassOutcome {
        PassOutcome {
            reclaimed_regions,
            frontier_before: 703,
            frontier_after,
            clipped: false,
        }
    }

    /// **A span tenant below the frontier packs once its own arenas are sparse.**
    /// The frontier stands over four holes, too few for either pass, and the KV pools
    /// are packed, but the recurrent store's arenas could give eight back: the
    /// span tenants' pass is chosen, by the routine gate and by relief. One fewer
    /// and nothing is; and once it has run, the same shape does not run it again.
    #[test]
    fn a_sparse_tenant_below_the_frontier_is_packed() {
        let dense = PoolShape {
            live: 1_436,
            frontier: 1_440,
            sparse: 0,
            tenant_sparse: MIN_FREEABLE_ARENAS - 1,
        };
        assert_eq!(dense.frontier_pass(Some(1_439)), None);
        assert_eq!(dense.ground_pass(Some(1_439)), None);
        let sparse = PoolShape {
            tenant_sparse: MIN_FREEABLE_ARENAS,
            ..dense
        };
        assert_eq!(
            sparse.frontier_pass(Some(1_439)),
            Some(FrontierPass::SpanTenants)
        );
        assert_eq!(
            sparse.ground_pass(Some(1_439)),
            Some(FrontierPass::SpanTenants)
        );
        let stall = CompactionStall {
            stalled_at: Some((FrontierPass::SpanTenants, sparse)),
        };
        assert!(
            stall.holds(FrontierPass::SpanTenants, sparse),
            "no new air: held"
        );
        let sparser = PoolShape {
            tenant_sparse: MIN_FREEABLE_ARENAS + 1,
            ..sparse
        };
        assert!(
            !stall.holds(FrontierPass::SpanTenants, sparser),
            "sparser: reopened"
        );
    }

    /// **A frontier nobody wants lowered is left where it is.** With the weight
    /// zone full, a pass is wanted only once less than a quarter of the KV side's
    /// regions stands above the frontier; a zone that can grow always wants one.
    #[test]
    fn a_lower_frontier_is_wanted_by_a_growing_zone_or_a_tight_tier() {
        let at = |frontier| PoolShape {
            live: 1_000,
            frontier,
            sparse: 100,
            tenant_sparse: 0,
        };
        assert!(!at(1_200).frontier_is_wanted(2_000, true));
        assert!(
            !at(1_500).frontier_is_wanted(2_000, true),
            "a quarter clear"
        );
        assert!(at(1_501).frontier_is_wanted(2_000, true));
        assert!(at(2_000).frontier_is_wanted(2_000, true));
        assert!(at(1_200).frontier_is_wanted(2_000, false));
    }

    /// **A wide gap is closed at an easy pace, a narrow one is left.** 128 regions
    /// is wide; 127 is not, however long since the last pass.
    #[test]
    fn a_wide_gap_earns_a_pass_every_four_seconds() {
        let holes = |n: usize| PoolShape {
            live: 1_000,
            frontier: 1_000 + n,
            sparse: 0,
            tenant_sparse: 0,
        };
        let after = |ms| Some(Duration::from_millis(ms));
        assert!(holes(128).gap_is_worth_an_easy_pass(None));
        assert!(holes(128).gap_is_worth_an_easy_pass(after(4_000)));
        assert!(!holes(128).gap_is_worth_an_easy_pass(after(3_999)));
        assert!(!holes(127).gap_is_worth_an_easy_pass(None));
        assert!(!holes(127).gap_is_worth_an_easy_pass(after(60_000)));
    }

    /// A KV arena at the frontier with enough air is the KV pass's; one with too
    /// little is nobody's.
    #[test]
    fn a_kv_arena_at_the_frontier_is_the_kv_passes() {
        assert_eq!(SHAPE.frontier_pass(Some(702)), Some(FrontierPass::Kv));
        let tight = PoolShape {
            live: 700,
            frontier: 703,
            sparse: 4,
            tenant_sparse: 0,
        };
        // 3 holes + 4 sparse arenas = 7, one short of a pass.
        assert_eq!(tight.frontier_pass(Some(702)), None);
    }

    /// The case that ran a futile pass after every 128K prefill forward: the KV
    /// pools sparse beneath a frontier a span tenant holds. That is the span
    /// tenants' pass to make, never the KV pools'.
    #[test]
    fn a_span_tenant_at_the_frontier_is_the_span_tenants_pass() {
        let index_on_top = PoolShape {
            live: 155,
            frontier: 167,
            sparse: 40,
            tenant_sparse: 0,
        };
        assert_eq!(
            index_on_top.frontier_pass(Some(162)),
            Some(FrontierPass::SpanTenants)
        );
        // With no hole below it, there is nowhere for that tenant to go.
        let packed = PoolShape {
            live: 167,
            frontier: 167,
            sparse: 40,
            tenant_sparse: 0,
        };
        assert_eq!(packed.frontier_pass(Some(162)), None);
        // And with no KV arena at all, the top is a span tenant's.
        assert_eq!(
            index_on_top.frontier_pass(None),
            Some(FrontierPass::SpanTenants)
        );
    }

    /// **Relief packs the KV pools under a span tenant**, where the frontier gate
    /// does not: what it is short of is free regions, and an emptied arena is one
    /// wherever it lies. Blackworld's shape: recurrent state on top, 201 freeable
    /// arenas beneath it, and relief conceding expert ground with nothing packed.
    #[test]
    fn relief_packs_the_kv_pools_under_a_span_tenant() {
        let recurrent_on_top = PoolShape {
            live: 1_990,
            frontier: 2_080,
            sparse: 201,
            tenant_sparse: 0,
        };
        assert_eq!(
            recurrent_on_top.frontier_pass(Some(1_500)),
            Some(FrontierPass::SpanTenants)
        );
        assert_eq!(
            recurrent_on_top.ground_pass(Some(1_500)),
            Some(FrontierPass::Kv)
        );
        // Too little to empty: the frontier's own answer.
        let packed = PoolShape {
            live: 167,
            frontier: 167,
            sparse: 7,
            tenant_sparse: 0,
        };
        assert_eq!(packed.ground_pass(Some(162)), None);
        assert_eq!(
            SHAPE.ground_pass(Some(702)),
            Some(FrontierPass::Kv),
            "nine sparse arenas"
        );
        // Nothing live, nothing to pack.
        let empty = PoolShape {
            live: 0,
            frontier: 0,
            sparse: 9,
            tenant_sparse: 0,
        };
        assert_eq!(empty.ground_pass(None), None);
    }

    /// A span tenant over a single hole is not worth its copies: moving it would
    /// lower the frontier by one region, at the cost of whole-block copies, and
    /// the pass would never stall. It takes as many holes as a KV pass takes air.
    #[test]
    fn a_span_tenant_over_a_few_holes_has_no_pass() {
        let one_hole = PoolShape {
            live: 166,
            frontier: 167,
            sparse: 40,
            tenant_sparse: 0,
        };
        assert_eq!(one_hole.frontier_pass(Some(162)), None);
        let seven = PoolShape {
            live: 160,
            ..one_hole
        };
        assert_eq!(seven.frontier_pass(Some(162)), None);
        let eight = PoolShape {
            live: 159,
            ..one_hole
        };
        assert_eq!(
            eight.frontier_pass(Some(162)),
            Some(FrontierPass::SpanTenants)
        );
    }

    /// **A stall belongs to the pass that stalled.** A span tenant that could not
    /// move holds the span-tenant pass; a KV arena a later claim put on top is the
    /// KV pass's, which nothing has tried.
    #[test]
    fn a_stall_holds_only_the_pass_that_stalled() {
        let mut stall = CompactionStall::default();
        stall.record(FrontierPass::SpanTenants, SHAPE, outcome(0, 703));
        assert!(stall.holds(FrontierPass::SpanTenants, SHAPE));
        assert!(!stall.holds(FrontierPass::Kv, SHAPE));
    }

    /// Nothing live, nothing to lower.
    #[test]
    fn an_empty_span_has_no_pass() {
        let empty = PoolShape {
            live: 0,
            frontier: 0,
            sparse: 0,
            tenant_sparse: 0,
        };
        assert_eq!(empty.frontier_pass(None), None);
    }

    #[test]
    fn a_clipped_pass_never_stalls_the_gate() {
        let mut stall = CompactionStall::default();
        stall.record(
            KV,
            SHAPE,
            PassOutcome {
                clipped: true,
                ..outcome(0, 703)
            },
        );
        assert!(
            !stall.holds(KV, SHAPE),
            "the next pass resumes where it stopped"
        );
    }

    #[test]
    fn a_pass_that_moved_nothing_holds_the_gate_on_that_shape() {
        let mut stall = CompactionStall::default();
        assert!(!stall.holds(KV, SHAPE), "nothing has stalled yet");
        stall.record(KV, SHAPE, outcome(0, 703));
        assert!(stall.holds(KV, SHAPE));
    }

    /// The prefill that grows: every forward claims chunks and lifts the frontier,
    /// and none of that is new ground to pack. The stall holds through it.
    #[test]
    fn growth_alone_does_not_reopen_the_gate() {
        let mut stall = CompactionStall::default();
        stall.record(KV, SHAPE, outcome(0, 703));
        for grown in [
            PoolShape {
                live: 700,
                frontier: 713,
                sparse: 9,
                tenant_sparse: 0,
            },
            PoolShape {
                live: 760,
                frontier: 765,
                sparse: 8,
                tenant_sparse: 0,
            },
        ] {
            assert!(stall.holds(KV, grown), "{grown:?} freed nothing");
        }
    }

    /// Ground freed below the frontier is new work: a hole opened, or an arena
    /// went sparse.
    #[test]
    fn freed_ground_reopens_the_gate() {
        let mut stall = CompactionStall::default();
        stall.record(KV, SHAPE, outcome(0, 703));
        for freed in [
            PoolShape { live: 689, ..SHAPE },
            PoolShape {
                sparse: 10,
                tenant_sparse: 0,
                ..SHAPE
            },
        ] {
            assert!(
                !stall.holds(KV, freed),
                "{freed:?} has something new to pack"
            );
        }
    }

    /// **A frontier that fell below the stall reopens it, with fewer holes than
    /// before.** BlackWorld's shape: the span tenants' pass stalled under held ground
    /// at 1,294 over 702 holes, then held ground let go and the gallery stood on top
    /// at 771 over 192. The fall is new ground; the same fall with the frontier back
    /// at the stall is not.
    #[test]
    fn a_fallen_frontier_reopens_the_gate() {
        let tenants = FrontierPass::SpanTenants;
        let stalled = PoolShape {
            live: 592,
            frontier: 1_294,
            sparse: 0,
            tenant_sparse: 0,
        };
        let mut stall = CompactionStall::default();
        stall.record(
            tenants,
            stalled,
            PassOutcome {
                reclaimed_regions: 0,
                frontier_before: 1_294,
                frontier_after: 1_294,
                clipped: false,
            },
        );
        let fallen = PoolShape {
            live: 579,
            frontier: 771,
            ..stalled
        };
        assert!(fallen.holes() < stalled.holes());
        assert!(!stall.holds(tenants, fallen), "a new top region to move");
        assert!(
            stall.holds(
                tenants,
                PoolShape {
                    live: 600,
                    ..stalled
                }
            ),
            "the same frontier with less air is still held"
        );
    }

    /// **The holes a stalled pass opened itself do not reopen the gate.** The pass
    /// started over 13 holes and 9 sparse arenas, emptied 5 of those arenas below a
    /// full top arena it could not move, and left the frontier at 703: 18 holes,
    /// 4 sparse. That is the shape it is held on; only a hole past it reopens.
    #[test]
    fn holes_a_stalled_pass_opened_do_not_reopen_the_gate() {
        let ended = PoolShape {
            live: 685,
            frontier: 703,
            sparse: 4,
            tenant_sparse: 0,
        };
        let mut stall = CompactionStall::default();
        stall.record(KV, ended, outcome(0, 703));
        assert_eq!((SHAPE.holes(), ended.holes()), (13, 18));
        assert!(stall.holds(KV, ended), "its own holes: held");
        assert!(
            !stall.holds(KV, PoolShape { live: 684, ..ended }),
            "a hole past them: reopened"
        );
    }

    #[test]
    fn a_pass_that_reclaimed_or_lowered_the_frontier_clears_the_stall() {
        let mut stall = CompactionStall::default();
        stall.record(KV, SHAPE, outcome(0, 703));
        stall.record(KV, SHAPE, outcome(2, 703));
        assert!(!stall.holds(KV, SHAPE), "it reclaimed two regions");
        stall.record(KV, SHAPE, outcome(0, 703));
        stall.record(KV, SHAPE, outcome(0, 699));
        assert!(!stall.holds(KV, SHAPE), "it lowered the frontier");
    }
}
