//! Settling the device once the work on it has gone.
//!
//! Between forwards the wave loop sweeps empty arenas, packs the KV pools when a
//! pass would pay, and lets the weight side take ground the KV side has stopped
//! using — a little per iteration, because every one of those sits between two
//! forwards. With nothing in flight there is nothing to pace against: a turn that
//! has left the device leaves its arenas empty and the pools full of holes, and
//! the weight side can only grow back over a frontier that packing has lowered.
//! [`Scheduler::settle_device`] runs the three to completion, in that order.
//!
//! It runs when the scheduler falls idle after doing work, and again while idle
//! whenever ground has been freed since the last settle left the partition
//! ([`resettle_owed`]). A request for it ([`super::SchedulerRequest::Settle`]),
//! which is how a caller that has just evicted a timeline learns the card is
//! ready for the next request, is answered by that same idle settle: none of the
//! three is budgeted, so run from the request drain beside live decodes it would
//! hold every one of them for as long as the passes took.
//!
//! **Ground keeps freeing after the work has gone.** Idle conversations are
//! released, durable recurrent stores parked and idle hot copies demoted minutes
//! after the last forward, each on its own clock. A settle run only on falling
//! idle packed against the ground as it stood then and never saw what those freed:
//! on BlackWorld (5177, 2026-11-17) the frontier fell from 1,687 regions to 861
//! when the sessions released, with 141 live, and stood there with ~24 GB fewer
//! experts resident than the span could hold until the next request arrived.

use candle::Device;
use candle_nn::kv_cache::{end_wave_transient, forget_recent_tiers, settle_held_ground};

use super::compaction_stall::FrontierPass;
use super::interleave::reseed_achievable_weight;
use super::prefill::{PackGoal, GALLERY_MOVES_IDLE};
use super::Scheduler;

/// The partition as [`Scheduler::settle_device`] left it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SettleReport {
    /// Regions any tenant holds — KV and record arenas and span tenants.
    pub live_regions: usize,
    /// One past the highest live region: where the weight side's ground begins
    /// to be reachable.
    pub frontier: usize,
    /// The weight zone's extent, bytes.
    pub weight_bytes: usize,
    /// Arenas handed back — swept empties and what packing emptied.
    pub arenas_released: usize,
    /// Negotiations the weight side was offered before it stopped taking ground.
    pub negotiations: usize,
}

/// The most compaction passes one settle runs. Each lowers the frontier by the
/// regions one tenant can give up — some eight, of the provenance gallery's
/// hundreds — and a pass that cannot closes the gate behind it, so this bounds
/// only a frontier held alternately by tenants that each give up a little.
const MAX_FRONTIER_PASSES: usize = 256;

/// How one pass of a settle's packing left it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackStep {
    /// No pass could lower the frontier further.
    Settled,
    /// A pass ran, and another may follow it.
    More,
    /// A pass ran, and a request is waiting behind it.
    CalledAway,
}

/// Run `pass` until the pools are settled or a request waits. Answers whether they
/// are settled.
fn pack_down(mut pass: impl FnMut() -> PackStep) -> bool {
    for _ in 0..MAX_FRONTIER_PASSES {
        match pass() {
            PackStep::Settled => return true,
            PackStep::More => {}
            PackStep::CalledAway => return false,
        }
    }
    true
}

/// The most negotiations one settle offers. Each grant is half of what is spare
/// (`growth_policy::kv_grow_step`), so the zone converges in about
/// `log2(spare / min_grant)` of them — a dozen for a 128K turn's ground — and
/// this only bounds a policy that never stops granting.
const MAX_NEGOTIATIONS: usize = 64;

/// Unchanged readings in a row that end the offer. Two, not one: the first
/// negotiation after a purchase, or after demand fell, is refused by the
/// policy's own one-negotiation guard (`GrowthPolicy::spare`), so a single flat
/// reading is that guard and not yet the end of what is spare.
const FLAT_NEGOTIATIONS: usize = 2;

/// The partition's shape a settle is judged against: regions live, and the
/// frontier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SettledGround {
    pub live: usize,
    pub frontier: usize,
}

/// Whether an idle scheduler owes another settle: ground has been freed since
/// the last one left the partition at `settled` — fewer regions live, or a lower
/// frontier — and the frontier now stands above what is live: holes a pack could
/// close, or a frontier a tenant gave up.
///
/// **Only when ground was freed.** A settle that could not lower the frontier
/// leaves it above `live` (a tenant standing on the top region that no pass can
/// move), and asking again over the same ground repeats every pass for nothing.
/// Ground that only grew is not freed either: an ingest running while the
/// scheduler waits idle adds regions on every wake, and a settle owed on each of
/// those ran dozens a second on BlackWorld (2026-11-17, 23:28). A shape no
/// settle has seen yet (`None`) is owed one whenever the frontier is above what
/// is live.
pub(super) fn resettle_owed(settled: Option<SettledGround>, now: SettledGround) -> bool {
    let freed = match settled {
        None => true,
        Some(s) => now.live < s.live || now.frontier < s.frontier,
    };
    now.frontier > now.live && freed
}

/// Offer the weight side ground until it stops taking it. `negotiate` runs one
/// negotiation and answers the zone's extent after it; `start` is the extent
/// before the first. Answers how many negotiations ran.
fn grow_until_flat(mut negotiate: impl FnMut() -> usize, start: usize) -> usize {
    let mut last = start;
    let mut flat = 0;
    for n in 1..=MAX_NEGOTIATIONS {
        let now = negotiate();
        if now == last {
            flat += 1;
            if flat == FLAT_NEGOTIATIONS {
                return n;
            }
        } else {
            flat = 0;
            last = now;
        }
    }
    MAX_NEGOTIATIONS
}

impl Scheduler {
    /// Sweep the empty arenas, pack the pools and the span tenants, then let the
    /// weight side grow back into what that freed — with nothing in flight, so
    /// each runs to completion rather than to a per-iteration budget.
    ///
    /// **Only with nothing in flight.** Every step it takes is one the wave loop
    /// takes in its own gap, run to completion rather than to a budget, so it is
    /// called from the idle branch alone.
    ///
    /// **The last forward's tier is forgotten first.** The growth negotiation keeps
    /// that much ground free for the next forward of a prefill; with the work over
    /// there is none, and a turn that ended on a deep prefill chunk would otherwise
    /// hold the weight side back by its whole tier while the engine sat idle.
    ///
    /// **A request that arrives meanwhile waits for one pass, not for all of them.**
    /// Falling idle is also what the gap between two rounds of a reply looks like,
    /// so the packing stops at the first pass that ends with a request waiting and
    /// answers `None`: the settle is still owed, and goes on from the ground this one
    /// left the next time nothing is in flight. Every settle makes at least one
    /// pass, so requests that keep coming slow it and never stop it.
    pub(super) fn settle_device(&mut self) -> Option<SettleReport> {
        let _g = super::profile::span("loop:settle");
        let device = self.session.device().clone();
        if let Device::Cuda(d) = &device {
            let stream = d.cuda_stream();
            end_wave_transient(&stream);
            forget_recent_tiers(&stream);
            // What the steps keep for the next one, grown to the widest seen, is made
            // again by the next step: gone now, and its ground with it once the stream
            // is past the last launch that read it.
            self.sampler.let_go();
            self.model.let_go_of_step_buffers();
            self.rest_idle_hits();
            if let Err(e) = device.synchronize() {
                tracing::warn!("settling: the device could not be waited for: {e}");
            }
            // The held ground's arenas, fitted to an engine with nothing coming:
            // what is held plus one region. Before the sweep and the packing, so
            // the regions they free are among what those lower the frontier past.
            settle_held_ground(d);
            // What it asked to move and no forward is coming to move: the decode
            // buffers of the conversations standing idle. The slabs they leave are
            // given back by a second look.
            match self.session.leave_vacating_ground() {
                Ok(0) => {}
                Ok(left) => {
                    tracing::debug!(
                        target: "candle_conversation::scheduler::vram_relief",
                        left,
                        "idle sequences gave up decode buffers on ground being vacated"
                    );
                    settle_held_ground(d);
                }
                Err(e) => tracing::warn!("leaving vacating ground failed: {e}"),
            }
        }
        let mut arenas_released = self.session.release_empty_arenas().unwrap_or(0);
        // Lower the frontier as far as the tenants standing at it allow: each pass is
        // whichever tenant holds the frontier now, until none could move it — the
        // gate's own answer, which a pass that made no progress closes behind it.
        // Whether or not the weight side has room to take the ground: the gap is
        // closed while closing it costs nobody anything (`compaction_stall`).
        let packed = pack_down(|| {
            match self.ground_pass() {
                None => return PackStep::Settled,
                Some((shape, FrontierPass::SpanTenants)) => {
                    self.pack_span_tenants_judged(shape, GALLERY_MOVES_IDLE)
                }
                Some((_, FrontierPass::Kv)) => {
                    arenas_released += self.pack_until_settled(PackGoal::Ground)
                }
            }
            match self.rx.is_empty() {
                true => PackStep::More,
                false => PackStep::CalledAway,
            }
        });
        let weight_now = |s: &Self| s.session.kv_region_stats().map_or(0, |r| r.weight_bytes);
        let start = weight_now(self);
        let negotiations = grow_until_flat(
            || {
                self.model.reclaim_spare_ground();
                weight_now(self)
            },
            start,
        );
        reseed_achievable_weight();
        let stats = self.session.kv_region_stats();
        let report = SettleReport {
            live_regions: stats.map_or(0, |r| r.live),
            frontier: stats.map_or(0, |r| r.live_watermark),
            weight_bytes: stats.map_or(0, |r| r.weight_bytes),
            arenas_released,
            negotiations,
        };
        if !packed {
            tracing::debug!(
                target: "candle_conversation::scheduler::vram_relief",
                live_regions = report.live_regions,
                frontier = report.frontier,
                "settling the device: a request arrived, the rest of the packing waits",
            );
            return None;
        }
        self.settled_ground = Some(SettledGround {
            live: report.live_regions,
            frontier: report.frontier,
        });
        tracing::info!(
            target: "candle_conversation::scheduler::vram_relief",
            live_regions = report.live_regions,
            frontier = report.frontier,
            holder = self.frontier_holder(report.frontier),
            weight_mib = report.weight_bytes >> 20,
            grown_mib = report.weight_bytes.saturating_sub(start) >> 20,
            arenas_released = report.arenas_released,
            negotiations = report.negotiations,
            "settled the device: empties swept, pools packed, weight side grown back",
        );
        Some(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Packing runs until nothing can move, and yields to a request after the
    /// pass it arrived in.** A pass always runs before a request is looked for, so a
    /// settle called away every time still gets there.
    #[test]
    fn packing_ends_settled_or_at_the_pass_a_request_arrived_in() {
        let run = |steps: &[PackStep]| {
            let mut left = steps.iter().copied();
            let settled = pack_down(|| left.next().expect("no pass after the last"));
            (settled, left.count())
        };
        use PackStep::{CalledAway, More, Settled};
        assert_eq!(run(&[More, More, Settled, More]), (true, 1));
        assert_eq!(run(&[More, CalledAway, More, Settled]), (false, 2));
        assert_eq!(run(&[Settled]), (true, 0));
        // Tenants that trade the frontier for ever are bounded.
        let mut passes = 0;
        assert!(pack_down(|| {
            passes += 1;
            More
        }));
        assert_eq!(passes, 256);
    }

    /// The offer ends on the second flat reading in a row, never the first: the
    /// first refusal after a purchase is the policy's guard, and the halving
    /// grants behind it still have to be taken.
    #[test]
    fn the_offer_runs_until_two_negotiations_take_nothing() {
        // A zone with nothing spare: the guard, then a genuine refusal.
        let mut zone = [100usize, 100, 150].into_iter();
        assert_eq!(grow_until_flat(|| zone.next().unwrap(), 100), 2);

        // The guard, then halving grants: 100 (flat), 150, 175, 187, 187 (flat),
        // 187 (flat) — six negotiations, the guard's flat reading not counted
        // against the end.
        let mut zone = [100usize, 150, 175, 187, 187, 187, 190].into_iter();
        assert_eq!(grow_until_flat(|| zone.next().unwrap(), 100), 6);
    }

    fn ground(live: usize, frontier: usize) -> SettledGround {
        SettledGround { live, frontier }
    }

    /// **Ground freed since the last settle is owed one; the same ground is not.**
    /// BlackWorld's shape: settled at 260 live under a frontier of 1,687 that a
    /// tenant held, then the sessions released and left 141 live under 861.
    #[test]
    fn a_settle_is_owed_when_the_ground_changed_and_holes_stand() {
        let settled = Some(ground(260, 1687));
        assert!(
            resettle_owed(settled, ground(141, 861)),
            "the release freed ground"
        );
        assert!(
            !resettle_owed(settled, ground(260, 1687)),
            "the ground the last settle could not lower is not asked again"
        );
        assert!(
            resettle_owed(None, ground(141, 861)),
            "nothing settled yet, and holes stand"
        );
    }

    /// A packed partition owes nothing, changed or not.
    #[test]
    fn a_packed_partition_owes_no_settle() {
        assert!(!resettle_owed(Some(ground(260, 300)), ground(141, 141)));
        assert!(!resettle_owed(None, ground(0, 0)));
    }

    /// **Ground that only grew owes nothing**: an ingest adding regions while
    /// the scheduler waits idle, its holes left as the last settle found them.
    #[test]
    fn a_growing_partition_owes_no_settle() {
        let settled = Some(ground(141, 861));
        assert!(!resettle_owed(settled, ground(150, 861)));
        assert!(!resettle_owed(settled, ground(150, 870)));
        assert!(
            resettle_owed(settled, ground(150, 840)),
            "a frontier given up is freed ground, whatever else grew"
        );
    }

    /// A policy that never stops granting is bounded.
    #[test]
    fn a_policy_that_always_grants_is_bounded() {
        let mut zone = 0usize;
        let n = grow_until_flat(
            || {
                zone += 1;
                zone
            },
            0,
        );
        assert_eq!(n, MAX_NEGOTIATIONS);
    }
}
