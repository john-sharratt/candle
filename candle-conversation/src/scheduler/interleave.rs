//! The weight zone: how much residency the engine has, and how much it defends.
//!
//! Measurements only. Admission moved to [`super::admit`], which reads these to
//! decide what one more sequence would cost the resident experts; nothing here
//! decides anything.
//!
//! The zone shares one elastic span with the KV side, so every figure below is
//! derived from the span identity (`total × region + weight = span`) rather than
//! read off the boundary. The boundary **lags** — it moves only between
//! forwards, so a reading taken mid-wave is wherever the last wave left it, not
//! where the weight side could now stand.

use std::sync::atomic::AtomicU64;

use candle_nn::kv_cache::{
    region_ground, region_stats, RegionGround, RegionStats, MIN_ELASTIC_RESERVE, REGION_BYTES,
};

/// The device ordinal every figure here is read from.
///
/// **The engine runs one reservation, on the device the scheduler was built
/// for.** Naming it once is what stops the ordinal being spelled `0` at three
/// separate call sites: on any card but the first that reads as "no
/// reservation", and every figure below then degrades to its permissive default
/// — `u64::MAX` residency, a zero hold — which is admission with no weight
/// defence at all, silently.
fn stats() -> Option<RegionStats> {
    region_stats(RESERVATION_DEVICE)
}

/// The four figures admission reads per offer ([`region_ground`]) — what
/// [`effective_weight_zone_bytes`] and [`stranded_hole_bytes`] are made of,
/// read without the rest of [`stats`]'s census under the pool's lock.
fn ground() -> Option<RegionGround> {
    region_ground(RESERVATION_DEVICE)
}

/// The reservation's device. Zero because the engine builds one reservation on
/// the scheduler's device and every deployment here runs a single card; a
/// multi-device engine would thread the ordinal through instead of assuming it.
const RESERVATION_DEVICE: usize = 0;

/// The weight zone's permitted extent for experts, in bytes: its extent less the
/// block lent to a guest, which holds no expert while lent.
pub(super) fn weight_zone_bytes() -> Option<u64> {
    stats().map(|r| r.weight_bytes.saturating_sub(r.weight_lent_bytes) as u64)
}

/// The residency the weight side could hold **right now**: the span less the
/// regions live and less the floor's reserve — [`achievable_weight_bytes`]
/// evaluated on the live count instead of at idle.
///
/// **This, not the zone's extent, is what a hold compares against.** The extent
/// moves only when the boundary moves, and a store or a KV chunk claimed from
/// the free list does not move it: the zone read exactly the same after
/// twenty-five stores had been claimed as before the first, and every one of
/// them passed a hold watching a number that had not changed. The boundary
/// caught up later, when the tier had to buy ground, and the zone fell 2 GiB
/// under the mark in one step. Counting live regions charges each claim the
/// instant it is made.
/// **`standing_tier` is what the wave already in flight reserves**, and the
/// reason this takes an argument at all.
///
/// The reserve used to be `MIN_ELASTIC_RESERVE` flat — and that constant carries
/// a *912 MiB* tier term ([`WAVE_SPAN_BYTES`], the three phase spans). So the
/// figure every admission's rate trade is judged against modelled the tier as
/// fixed, whatever the wave's width. Measured tiers reach gigabytes, and the
/// overstatement is the difference: the model saw residency the published tier
/// had already taken, kept admitting, and the weight zone collapsed under it.
///
/// It is netted **exactly** — see [`reserve_for`]: the load-time constant read
/// here as well charged the tier and a first wave's K/V a second time.
///
/// **Not the previous wave's published tier**, which is what would close a
/// loop — a bound that is its own
/// decision's output has one fixed point, the narrowest wave that works. The
/// standing tier is the wave already committed (its decodes and its held creep),
/// a fact rather than a choice; the tier each *new* admission adds is charged
/// separately, as `admit::Cost::dislodged_bytes`. Between them they cover the
/// whole wave's tier exactly once.
///
/// Pass `0` where there is no wave in flight — the reports.
///
/// **Measured to the arena frontier, not the live count.** A free region below
/// the frontier is a hole: the next claim takes it (the free list recycles
/// lowest-first), but neither the weight side nor the tier can — the tier stands
/// above every live arena, and the zone grows only from the floor down to it.
/// Counted as weight ground, holes let admission hold a residency the weights
/// could not reach: measured on the 3090 scratch daemon mid-sweep, 346 holes
/// (5.8 GB) read as residency while the zone sat on its hard floor, and a
/// 7.37 GB window tier found 7.06 GB above the frontier. Holes are credited to
/// the claims that will land in them instead — see [`stranded_hole_bytes`].
///
/// **Less the lent block.** A block the zone has lent to a guest is weight-side
/// ground holding no expert, so it is netted out with the reserve: counted as
/// residency, a lent voice block would overstate it by its whole size for the
/// length of a call (`docs/voice_ground_compaction.md` §5.1).
pub(super) fn effective_weight_zone_bytes(standing_tier: usize) -> Option<u64> {
    let r = ground()?;
    Some(achievable_weight_bytes(
        r.total,
        r.live_watermark.max(r.live),
        r.weight_bytes,
        REGION_BYTES,
        reserve_for(standing_tier) + r.weight_lent_bytes,
    ))
}

/// Free ground stranded below the arena frontier: what the next claims take
/// before any of them moves the frontier, and so the part of a claim that
/// dislodges no weight.
pub(super) fn stranded_hole_bytes() -> u64 {
    ground().map_or(0, |r| {
        (r.live_watermark.saturating_sub(r.live) * REGION_BYTES) as u64
    })
}

/// The ground the residency reading nets out: exactly what the wave in flight
/// has committed — its tier and its decodes' growth over a sweep
/// (`Scheduler::standing_ground_bytes`) — and nothing more.
///
/// **Not [`MIN_ELASTIC_RESERVE`].** That constant is the weight zone's
/// load-time guard — a wave's worth of tier (912 MiB) and a first wave's K/V
/// (384 MiB) kept clear so a weight fill cannot leave no room for the first
/// wave — and read inside admission it charged ground twice: the K/V every
/// offer already pays and the standing K/V that is already live, and a
/// standing tier narrower than 912 MiB as 912, on top of the floor's own
/// forward tier. Measured on WhiteWorld (2026-10-19, heavy-decode on
/// 93037633b): residency held 1.0–1.5 GiB against a 3.07 GiB prefill floor
/// while nothing new was admitted, and every offer was refused on it.
///
/// Pure and separate so the identity is testable without a device — the
/// partition's defects have all been trajectory defects.
pub(super) fn reserve_for(standing_ground: usize) -> usize {
    standing_ground
}

/// The residency the weight side could reach if nothing but what is resident
/// right now stood in its way — bytes.
static ACHIEVABLE_WEIGHT: AtomicU64 = AtomicU64::new(0);

/// What the weight zone could grow to with `live` regions standing: the span
/// less the live KV and less the ground the floor may never cross.
///
/// Computed from the span identity rather than read off the zone, because the
/// zone lags. Measured, the first fill of a run read 5,951 MiB where load held
/// 10,398 — a mark taken from that reading sat below anything the run would
/// reach.
pub(super) fn achievable_weight_bytes(
    total_regions: usize,
    live_regions: usize,
    weight_bytes: usize,
    region_bytes: usize,
    reserve_bytes: usize,
) -> u64 {
    let span = total_regions
        .saturating_mul(region_bytes)
        .saturating_add(weight_bytes);
    span.saturating_sub(live_regions.saturating_mul(region_bytes))
        .saturating_sub(reserve_bytes) as u64
}

/// Re-measure the achievable residency from what is resident **now**.
///
/// **Called when the engine is idle, and at its entry.** With nothing in flight,
/// every region live is permanent — the system prompt, the tool catalog, the
/// substrate's resident corpus — and none of it is the wave's to give back, so
/// the residency the weight side can actually reach is the span less exactly
/// that. Measuring at load instead defended a residency the tool catalog then
/// made unreachable: the mark sat 2% above a zone that could never climb.
///
/// A reading, not a controller: one identity evaluated at the moment it is
/// exact.
pub(super) fn reseed_achievable_weight() {
    use std::sync::atomic::Ordering;
    let Some(r) = stats() else {
        return;
    };
    // The lent block is netted out with the reserve, as in
    // `effective_weight_zone_bytes`: it is the weight side's and holds no expert.
    let achievable = achievable_weight_bytes(
        r.total,
        r.live,
        r.weight_bytes,
        REGION_BYTES,
        MIN_ELASTIC_RESERVE + r.weight_lent_bytes,
    );
    let before = ACHIEVABLE_WEIGHT.swap(achievable, Ordering::Relaxed);
    // The idle branch runs once per request while the engine waits, so this
    // fires many times a second at startup; a line per *change* of a region or
    // more is what a log wants.
    if before.abs_diff(achievable) >= REGION_BYTES as u64 {
        tracing::info!(
            target: "candle_conversation::scheduler::interleave",
            achievable_mib = achievable >> 20,
            zone_mib = r.weight_bytes >> 20,
            live_kv_mib = (r.live * REGION_BYTES) >> 20,
            hold_mib = (achievable as f64 * HOLD) as u64 >> 20,
            "weight residency to defend",
        );
    }
}

/// Fraction of the achievable residency the engine refuses to give up — the
/// **floor** of the range admission works inside.
///
/// **One measured constant, not a controller.** The weight zone opens at
/// 10,398 MiB on this box and the model decodes without streaming; driven to
/// 1,417 MiB it streams every layer of every forward and throughput collapses.
/// It was set by measurement, downward, each time a run wedged: four fifths put
/// a calibration's own working set under the mark; seven tenths did the same to
/// the ingest; 0.60 still refused stores with the width happy at 8. The
/// emergency is the zone the ingest collapsed at — 4.4 GiB of 9.4 achievable,
/// three seconds a step — and the floor sits just above it.
///
/// **It is a floor, not a target** — but it is a floor both kinds stand on.
/// [`optimal_weight_bytes`] is what `Scheduler::admit_headroom` reads as
/// `Headroom::zone_min`, and `admit_budget_terms` hands the planner the decode
/// floor built on it (`WaveRate::reset`'s `decode_floor`; a prefill's floor is
/// the expert cache's own minimum), so `judge_prefill` and `judge_decode`
/// refuse an admission that would land under its floor; the decode-start rule
/// (`admit::gate::may_start_decode`) consults the same range separately.
///
/// That matters most for a prefill, whose price is dominated by one 160 MiB
/// recurrent store: with the zone near the floor a prefill is refused for want
/// of a store's worth of ground, however wide the rows behind it. Run 36 spent
/// 13.5 minutes in that state — 384 refusals, `room_mib=95` against a
/// `claimed_mib=176` — which is why the idle demote now hands stores back
/// rather than only block tables.
const HOLD: f64 = 0.50;

/// The residency the weight side could reach, as last measured at idle — the
/// `max` of the range [`optimal_weight_bytes`] takes its fraction of.
pub(super) fn achievable_weight_now() -> Option<u64> {
    use std::sync::atomic::Ordering;
    weight_zone_bytes()?;
    match ACHIEVABLE_WEIGHT.load(Ordering::Relaxed) {
        0 => None,
        v => Some(v),
    }
}

/// The floor of the weight range, or `None` when there is nothing to defend.
///
/// **"The highest residency it can achieve" is measured, not asked for.** The
/// model's own `resident_weight_bytes` reports what is resident *now*, which
/// falls as experts are evicted — using it as the target makes the target chase
/// the collapse. [`reseed_achievable_weight`] measures the reachable residency
/// when nothing is in flight, and that figure holds until the engine is next
/// idle.
///
/// `None` until a reservation has been read at all (a CPU device or a unit
/// test), which is the generality case: nothing to defend, so admission is
/// bounded only by what the allocators will give.
pub(crate) fn optimal_weight_bytes() -> Option<u64> {
    let achievable = achievable_weight_now()?;
    Some((achievable as f64 * HOLD) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::kv_cache::WAVE_SPAN_BYTES;

    /// The identity: span less the live KV less the floor's reserve.
    #[test]
    fn the_achievable_zone_is_the_span_less_what_stands_in_it() {
        // 100 regions of 16 MiB + a 1 GiB zone = a 2.5 GiB span; 40 live and a
        // 256 MiB reserve leave the weight side 1,632 MiB.
        let got = achievable_weight_bytes(100, 40, 1 << 30, 16 << 20, 256 << 20);
        assert_eq!(got, (1 << 30) + (60 * (16 << 20)) - (256 << 20));
    }

    /// **The reserve is the committed ground, exactly.** No wave in flight
    /// reserves nothing; a standing wave reserves what it holds, narrow or
    /// wide — not the load-time constant's 912 MiB tier and 384 MiB first-wave
    /// K/V, which admission charged on top of its own forward tier.
    #[test]
    fn the_reserve_is_the_committed_ground_and_nothing_more() {
        assert_eq!(reserve_for(0), 0, "no wave, nothing reserved");
        for ground in [WAVE_SPAN_BYTES / 2, WAVE_SPAN_BYTES, 3 * WAVE_SPAN_BYTES] {
            assert_eq!(reserve_for(ground), ground);
        }
    }

    /// **The effective zone already counts every free region**, so a caller may
    /// never add the free list to it.
    ///
    /// Run BV did exactly that — free list plus `effective - floor` — and spent
    /// 1.6 GiB of ground that was the same regions counted twice. The identity
    /// below is the reason: what the weight side could reach *is* where the
    /// boundary stands plus everything not currently live.
    #[test]
    fn the_effective_zone_already_counts_every_free_region() {
        let (total, live, region, extent) = (100usize, 40usize, 16usize << 20, 1usize << 30);
        let effective = achievable_weight_bytes(total, live, extent, region, 0);
        assert_eq!(
            effective,
            (extent + (total - live) * region) as u64,
            "effective = the extent plus the regions not live",
        );
    }

    /// **Claiming a free region costs the weight side exactly that region.**
    ///
    /// This is the identity admission's budget rests on. The free list is not
    /// headroom sitting *beside* the weight zone's — it is the same ground seen
    /// from the other end, so a budget may be `effective - floor` or it may be
    /// the free list, but never their sum and never one netted against the
    /// other. Both of those shapes shipped and both drained the zone: run BV
    /// stood 95 slots open on 1.6 GiB counted twice, and run CA reached 2,314 MiB
    /// of residency against a 4,772 MiB hold by its first directory.
    #[test]
    fn claiming_a_region_lowers_the_effective_zone_by_exactly_that_region() {
        let (total, region, extent) = (100usize, 16usize << 20, 1usize << 30);
        let before = achievable_weight_bytes(total, 40, extent, region, 0);
        let after = achievable_weight_bytes(total, 41, extent, region, 0);
        assert_eq!(
            before - after,
            region as u64,
            "one region claimed, one region of residency gone",
        );
    }

    /// **A lent block lowers the residency by exactly its bytes.** It is netted
    /// out with the reserve, so a 7.6 GiB voice block lent is 7.6 GiB fewer
    /// expert bytes, and returned, none.
    #[test]
    fn a_lent_block_lowers_the_residency_by_exactly_its_bytes() {
        let (total, live, region, extent) = (100usize, 40usize, 16usize << 20, 12usize << 30);
        let block = 7_782_000_000usize;
        let returned = achievable_weight_bytes(total, live, extent, region, 0);
        let lent = achievable_weight_bytes(total, live, extent, region, block);
        assert_eq!(returned - lent, block as u64);
    }

    /// A span already inside its reserve is zero, not a wrap.
    #[test]
    fn a_span_inside_its_reserve_is_zero_not_a_wrap() {
        assert_eq!(achievable_weight_bytes(1, 1, 0, 16 << 20, 1 << 30), 0);
        assert_eq!(achievable_weight_bytes(0, 99, 0, 16 << 20, 0), 0);
    }

    /// Off a reservation there is nothing to defend, and the floor says so
    /// rather than inventing one.
    #[test]
    fn no_reservation_means_no_weight_point() {
        assert_eq!(optimal_weight_bytes(), None);
        assert_eq!(achievable_weight_now(), None);
    }

    /// The floor sits under the achievable residency, never at or above it —
    /// a hold at the ceiling would refuse everything the moment it was read,
    /// and one at zero would defend nothing.
    #[test]
    fn the_hold_leaves_a_range_for_admission_to_work_inside() {
        let achievable = 10_000u64;
        let floor = (achievable as f64 * HOLD) as u64;
        assert!(floor > 0, "a zero floor defends no residency at all");
        assert!(
            floor < achievable,
            "a floor at the ceiling leaves nothing to admit into",
        );
    }
}
