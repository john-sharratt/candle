//! The warm tier's startup fill: a stratified subset of the pack, drawn once.
//!
//! ```text
//! cold    the repacked pack file        authoritative, holds every expert
//! warm    host RAM (this file's pool)   a stratified subset, drawn at startup
//! hot     VRAM                          dynamic cache, eviction = drop
//! ```
//!
//! The draw is made **once**, at startup, with no ranking and no background
//! filler; this file chooses the set every forward starts from, not the steady
//! state. Past the fill the pinned part is the pad's resident region (`pad`,
//! `resident`): the stager relabels it between passes from decode's own
//! misses, and a resident it demotes to churn may be overwritten by a cold
//! read. The pageable part stays as filled. Promoting a host copy into VRAM
//! copies it and leaves it in place, so an eviction from VRAM lands an expert
//! whose slot still holds it back on that copy by doing nothing.
//!
//! # Why a random subset, and why stratified
//!
//! A uniform random subset of size *X*% yields *X*% hit rate on the accesses
//! that reach it, whatever the popularity distribution. The usual objection —
//! pick the hottest, not the random — does not apply, because **VRAM has
//! already done the popularity filtering**: what reaches RAM is the miss stream,
//! which is the long tail, and the tail is far flatter than the head.
//!
//! The sample is taken *per layer* rather than globally. A global draw gives
//! per-layer residency `~ Binomial(experts_per_layer, X)`; at 128 experts and
//! *X* = 40% that is mean 51.2, sd 5.5, so across 48 layers the unluckiest lands
//! near 37 — 29% residency against a 40% average. That matters more here than it
//! would for an ordinary cache, for two reasons: the fill is immutable, so an
//! unlucky layer is slow on *every* forward for the process lifetime rather than
//! for one; and the wave is sequential, so lucky layers cannot compensate —
//! layer *N+1* cannot start until layer *N*'s experts land, and the sweep runs
//! at its worst stage rather than its mean. Stratifying drives that variance to
//! zero for the same fill and one different line in the sampler.

#[cfg(feature = "cuda")]
use super::page_pressure::{press, PAGE_PRESSURE_BYTES};
#[cfg(feature = "cuda")]
use candle::Result;

/// Per-layer geometry: shapes, dtypes, and repacked byte sizes.
///
/// Within a MoE layer, all experts share the same geometry (but different
/// layers may use different dtypes, e.g. Q4_K_M uses Q6_K for first/last).
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub(crate) struct LayerGeometry {
    pub gate_shape: Vec<usize>,
    pub gate_dtype: candle::quantized::GgmlDType,
    pub gate_repacked_size: usize,

    pub up_shape: Vec<usize>,
    pub up_dtype: candle::quantized::GgmlDType,
    pub up_repacked_size: usize,

    pub down_shape: Vec<usize>,
    pub down_dtype: candle::quantized::GgmlDType,
    pub down_repacked_size: usize,

    /// Total repacked bytes for one expert in this layer.
    pub total_repacked_size: usize,
}

/// Per-layer geometry for every MoE layer, from the GGUF references.
///
/// The pack and the warm pool cache the *target* format: for `Off` that is the
/// gemx K/128 repack of the source dtype; for int8 it is the KO twin (repacked
/// once per expert, then reloaded by copy on a miss — no per-miss re-quant).
///
/// A free function rather than a step inside `ExpertCache::new` because the
/// model loader needs the answer **before** the cache exists: the weight zone's
/// slot size comes from these repacked byte counts, and the zone has to be sized
/// and its floor installed before a single expert is uploaded into it.
#[cfg(feature = "cuda")]
pub(crate) fn layer_geometries(
    host_refs: &[Vec<super::types::MmapExpertRef>],
    int8mode: candle::quantized::Int8Mode,
) -> Result<Vec<LayerGeometry>> {
    let mut geoms: Vec<LayerGeometry> = Vec::with_capacity(host_refs.len());
    for layer in host_refs {
        let Some(r) = layer.first() else { continue };
        let tko = |d: candle::quantized::GgmlDType| {
            if int8mode.is_int8() {
                d.to_ko(int8mode)
            } else {
                Ok(d)
            }
        };
        let gate_dtype = tko(r.gate_dtype)?;
        let up_dtype = tko(r.up_dtype)?;
        let down_dtype = tko(r.down_dtype)?;
        let gate_repacked_size =
            candle::quantized::repacked_size_bytes(r.gate_shape[0], r.gate_shape[1], gate_dtype)?;
        let up_repacked_size =
            candle::quantized::repacked_size_bytes(r.up_shape[0], r.up_shape[1], up_dtype)?;
        let down_repacked_size =
            candle::quantized::repacked_size_bytes(r.down_shape[0], r.down_shape[1], down_dtype)?;
        geoms.push(LayerGeometry {
            gate_shape: r.gate_shape.clone(),
            gate_dtype,
            gate_repacked_size,
            up_shape: r.up_shape.clone(),
            up_dtype,
            up_repacked_size,
            down_shape: r.down_shape.clone(),
            down_dtype,
            down_repacked_size,
            total_repacked_size: gate_repacked_size + up_repacked_size + down_repacked_size,
        });
    }
    Ok(geoms)
}

/// Where an expert's bytes are **in addition to** the pack file, which holds
/// every expert always.
///
/// The two fields are independent facts over an always-present base, not a
/// choice between three places. An expert can be in VRAM and RAM at once, and
/// usually is: promoting a warm expert *copies* its bytes to the device rather
/// than moving them, and leaves its host copy where it is.
///
/// # Why a product and not a sum
///
/// The sum — `Vram { slot, ram_backed } | Ram { slot } | Disk` — carries exactly
/// the same four states and exactly the same semantics. The product is preferred
/// because `ram` is a **per-expert fact of the startup fill**, never rewritten,
/// and the sum makes every VRAM transition rewrite it. Five sites construct a VRAM
/// residency (startup fill, demand miss, prefetch, hint, relocation); under the
/// sum each must restate `ram_backed` correctly, and the compiler would force
/// them to supply *a* value but not the *right* one. A relocation between VRAM
/// slots is precisely where a hand-written `ram_backed: None` would silently
/// orphan a live pinned slot for the process lifetime. Here those sites assign
/// `vram` and `ram` is not in the expression, so it cannot be dropped.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ExpertResidency {
    /// Slot in the weight zone, while a device copy exists.
    pub vram: Option<usize>,
    /// Slot in the warm pool. Written at fill and never cleared.
    pub ram: Option<usize>,
}

/// Which `(layer, expert)` the startup fill puts in VRAM, in fill order.
///
/// The pinned layers `0..pinned_layers` come first and whole — they have no
/// warm or pack copy, and the zone's floor prices them, so they always fit.
/// Every slot past them is spread across the evictable layers, one per layer
/// per round ([`deal_level`]), so each layer starts with the same share of its
/// experts on the card.
///
/// # Why spread, not a prefix
///
/// The routers are trained balanced, so every evictable layer asks for about
/// the same number of distinct experts and none is a better use of a slot than
/// another. A flat `(layer, expert)` prefix put whole layers on the card and
/// none of the rest: on Flash-Next at 5,713 slots, layers 0–10 resident whole
/// and layers 11–47 holding nothing. Every miss of the sweep then landed on the
/// deep layers' link time, while ~4,600 slots held all 512 experts of layers
/// 2–10 for a decode that routes ten a layer. Spread, the misses — and the link
/// they use — are spread with them.
///
/// The draw within a layer is deterministic in `seed`, like the warm tier's
/// ([`stratified_membership`]).
pub(crate) fn vram_startup_set(
    num_layers: usize,
    experts_per_layer: usize,
    vram_slots: usize,
    pinned_layers: usize,
    seed: u64,
) -> Vec<(usize, usize)> {
    let total = num_layers * experts_per_layer;
    let mut out = Vec::with_capacity(vram_slots.min(total));
    let pinned = pinned_layers.min(num_layers);
    'pinned: for layer in 0..pinned {
        for expert in 0..experts_per_layer {
            if out.len() == vram_slots {
                break 'pinned;
            }
            out.push((layer, expert));
        }
    }
    let mut remaining = vram_slots.min(total) - out.len();
    let mut decks: Vec<Vec<usize>> = (pinned..num_layers)
        .map(|_| (0..experts_per_layer).collect())
        .collect();
    deal_level(
        &mut decks,
        pinned,
        &mut remaining,
        &mut SplitMix64::new(seed),
        &mut out,
    );
    out
}

/// Hand out up to `remaining` experts from `decks`, one per layer per round,
/// each drawn uniformly from what is left of its layer, appending `(layer,
/// expert)` to `out`. `decks[i]` is layer `first_layer + i`'s undrawn experts.
///
/// So no layer is ever more than one ahead of another that still has
/// candidates, and a remainder lands one per layer from the front.
fn deal_level(
    decks: &mut [Vec<usize>],
    first_layer: usize,
    remaining: &mut usize,
    rng: &mut SplitMix64,
    out: &mut Vec<(usize, usize)>,
) {
    while *remaining > 0 {
        let mut handed_out = 0usize;
        for (deck_idx, deck) in decks.iter_mut().enumerate() {
            if *remaining == 0 {
                break;
            }
            if deck.is_empty() {
                continue;
            }
            // Swap the pick to the end and pop it.
            let j = rng.below(deck.len());
            let last = deck.len() - 1;
            deck.swap(j, last);
            let expert = deck.pop().expect("non-empty");
            out.push((first_layer + deck_idx, expert));
            *remaining -= 1;
            handed_out += 1;
        }
        if handed_out == 0 {
            break;
        }
    }
}

/// Which `(layer, expert)` each warm slot holds, chosen once at startup.
///
/// `slots[i]` is the expert in warm slot `i`.
///
/// # The experts VRAM will not hold come first
///
/// The startup fill puts `vram` ([`vram_startup_set`]) on the card, so those
/// are hits from the first forward and a warm slot spent on one buys nothing
/// until it is evicted. The experts *outside* it are the miss stream, and
/// covering them is the whole purpose of the tier.
///
/// So the draw runs in two passes over disjoint pools: everything outside
/// `vram` first, then — only if slots remain — the rest, as insurance against
/// eviction. A tier that can hold the complement of VRAM covers **every miss**
/// at startup, which is 3,767 of 6,144 experts on Qwen3-30B-A3B rather than all
/// 6,144. That is the property the two-tier cache had for free, by
/// construction, and the first build of this lost by drawing uniformly: it put
/// 36 % of its slots on experts VRAM was already holding.
///
/// # Both passes are stratified per layer
///
/// A global draw gives per-layer residency `~ Binomial`, so across 48 layers the
/// unluckiest lands far below the mean. That matters more here than for an
/// ordinary cache: every forward starts from the fill, and the resident set moves
/// from it only within per-layer bands (`resident::Bands`), so an unlucky layer
/// stays slow; and the wave is sequential, so lucky layers
/// cannot compensate — layer *N+1* cannot start until layer *N*'s experts land.
/// Each pass therefore hands slots out one per layer at a time, so no layer is
/// ever more than one ahead of another that still has candidates. With VRAM
/// spread level too, every layer starts with the same share on the card, the
/// same share in RAM, and the same share on disk alone.
///
/// The choice within a layer is a deterministic draw from `seed`: reproducible
/// across runs of the same build on the same model, which is what makes a
/// regression in warm-tier hit rate attributable to a change rather than to
/// luck.
pub(crate) fn stratified_membership(
    num_layers: usize,
    experts_per_layer: usize,
    warm_slots: usize,
    vram: &[(usize, usize)],
    pinned_layers: usize,
    seed: u64,
) -> Vec<(usize, usize)> {
    if num_layers == 0 || experts_per_layer == 0 || warm_slots == 0 {
        return Vec::new();
    }
    // Layers `0..pinned_layers` are permanently VRAM-resident and never evicted,
    // so a warm copy of one could only ever be read by a load that cannot
    // happen. They are excluded from the draw entirely rather than sorted to the
    // back of it: on the 3.6-35B that is 512 experts, 943 MiB of pinned host
    // memory that would otherwise sit unread for the life of the process while
    // the evictable set — the only set that generates misses — went short.
    let drawable = num_layers.saturating_sub(pinned_layers);
    if drawable == 0 {
        return Vec::new();
    }
    let total = drawable * experts_per_layer;
    let mut remaining = warm_slots.min(total);

    let mut on_card = vec![false; num_layers * experts_per_layer];
    for &(layer, expert) in vram {
        on_card[layer * experts_per_layer + expert] = true;
    }

    let mut out = Vec::with_capacity(remaining);
    let mut rng = SplitMix64::new(seed);
    // Per drawable layer, the experts VRAM does not hold (pass 1) and the ones
    // it does (pass 2). Index `i` here is MoE layer `pinned_layers + i`.
    let (mut outside, mut inside): (Vec<Vec<usize>>, Vec<Vec<usize>>) = (pinned_layers..num_layers)
        .map(|layer| (0..experts_per_layer).partition(|&e| !on_card[layer * experts_per_layer + e]))
        .unzip();
    deal_level(
        &mut outside,
        pinned_layers,
        &mut remaining,
        &mut rng,
        &mut out,
    );
    deal_level(
        &mut inside,
        pinned_layers,
        &mut remaining,
        &mut rng,
        &mut out,
    );
    out
}

/// Whether VRAM holds every expert for the life of the cache: the zone's
/// retraction `floor`, less the guest `block` (which holds no expert while it
/// is lent), still covers all `total` experts.
///
/// **The floor, not the capacity the zone opens at.** The boundary trades
/// expert slots for KV ground down to the floor, so a zone that opens holding
/// every expert loses some the first time a wide prefill buys ground — and a
/// cache built on "nothing is ever evicted" then has no warm copy of the
/// evicted experts and no fault handling for their cold reads. Measured on
/// BlackWorld with Qwen4-35B-A3B (2026-12-15): 10,496 slots held all 10,496
/// experts, a prefill bought 1,154 of them, one cold read was given up and
/// every later forward was refused until restart.
#[cfg(feature = "cuda")]
pub(crate) fn holds_every_expert(floor: usize, block: usize, total: usize) -> bool {
    floor.saturating_sub(block) >= total
}

/// Whether an expert can ever be cold — in neither VRAM nor pinned host
/// memory, so that a worker waits for the stager to read it, and can give it
/// up (`fault`). Never when VRAM holds every expert down to the zone's floor
/// ([`holds_every_expert`]); and never when the warm
/// tier's `members` — at most one slot per expert of the `evictable` set
/// ([`stratified_membership`]) — cover that whole set with no slot `paged`:
/// every evictable expert then holds a resident pad slot, none is ever read
/// from the pack, so no churn copy arises to displace a resident, and an
/// expert evicted from VRAM is always read from pinned memory.
#[cfg(feature = "cuda")]
pub(crate) fn can_go_cold(
    all_resident: bool,
    members: usize,
    evictable: usize,
    paged: usize,
) -> bool {
    !all_resident && (members < evictable || paged > 0)
}

/// SplitMix64 — the fixed-increment generator, used here for a reproducible
/// draw and nothing else.
///
/// Written out rather than pulled from `rand` because the draw must be stable
/// across builds: a dependency bump that changed the algorithm would silently
/// change which experts are warm, and the fill it produces is compared between
/// runs.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `[0, n)`, via the multiply-shift reduction — unbiased enough
    /// for a fill and free of the modulo's rejection loop.
    fn below(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
}

/// Pinned host memory — physically locked RAM the GPU DMA engine can read at
/// full PCIe bandwidth without an OS page fault or a bounce copy.
///
/// Allocated once via `cuMemAllocHost` and divided into fixed-size slots, each
/// holding one expert's record **at the pack's stride**, so a cold read can land
/// directly in a slot with nothing in between.
///
/// # Thread safety
///
/// Filled through `&mut self` before it is shared, then read through `&self`
/// (`slot_ref`, `range`) by every thread that holds it. Past that, the only
/// writes to its slots are the stager's, through raw slot addresses under the
/// pad's slot protocol (`pad`, `stager`): a slot is written only while its
/// label makes it the stager's, never while a reader may hold its address.
#[cfg(feature = "cuda")]
pub(crate) struct WarmPool {
    /// Base pointer from `cuMemAllocHost`.
    base: *mut u8,
    /// Total allocation size in bytes.
    total_size: usize,
    /// Per-slot byte size — the pack's record stride, so it is a multiple of a
    /// direct-I/O sector and every slot base is sector-aligned.
    slot_size: usize,
    /// Number of slots.
    num_slots: usize,
    /// What this pool is *for*, as the process-wide pinned gauge records it.
    ///
    /// Carried rather than assumed because the same pool serves two consumers
    /// with very different sizes and lifetimes: a weight warm tier is gigabytes
    /// chosen by policy, and a cold-read staging ring is a handful of buffers
    /// that are structurally required. Booking the ring as warm tier makes the
    /// host-RAM report attribute a mandatory cost to a discretionary one.
    use_: candle::vram::PinnedUse,
}

/// How far a refused warm-tier allocation steps down before retrying.
#[cfg(feature = "cuda")]
const REFUSAL_STEP_BYTES: usize = 512 * 1024 * 1024;

/// Slots in one [`REFUSAL_STEP_BYTES`] step of `slot_size`-byte slots, rounded
/// up, and never zero so every retry loop makes progress.
#[cfg(feature = "cuda")]
fn step_slots(slot_size: usize) -> usize {
    REFUSAL_STEP_BYTES.div_ceil(slot_size.max(1)).max(1)
}

/// The slot count to try after `slots` of `slot_size` bytes was refused:
/// one step fewer, and always at least one fewer so the retry loop terminates.
#[cfg(feature = "cuda")]
pub(super) fn step_down(slots: usize, slot_size: usize) -> usize {
    slots.saturating_sub(step_slots(slot_size))
}

/// The slot count to grow to from `held` after a round of page pressure: one
/// step more, never past `want`.
#[cfg(feature = "cuda")]
fn step_up(held: usize, want: usize, slot_size: usize) -> usize {
    held.saturating_add(step_slots(slot_size)).min(want)
}

#[cfg(feature = "cuda")]
impl WarmPool {
    /// Allocate as much of `want_slots` as the machine will give.
    ///
    /// The warm tier is a **performance** choice, not a correctness one — the
    /// cold tier holds every expert at any warm size, including zero — so it is
    /// sized by what the machine can spare and `cuMemAllocHost` refusing is the
    /// answer to "was that too much". A refusal steps the request down and tries
    /// again rather than failing the load: pinned pages are non-pageable, so a
    /// refusal is a real answer about the machine and not a hint, but it is an
    /// answer about *this size*, and the next size down is still worth having.
    ///
    /// # The step is 512 MiB, not a fraction
    ///
    /// `want_slots` is already the policy answer — three host-RAM ceilings, one
    /// of which is a hard cap on how much of the machine may be page-locked
    /// (`handle::warm_sizing_from`). The allocator refusing is a *fourth* limit
    /// that the policy cannot see, and the only thing this loop is doing is
    /// finding it. A proportional step overshoots it: halving took a 27B budget
    /// of 50 slots to **25**, and an eighth took Flash-Next's 14.81 GiB request
    /// to 12.96 GiB — 1,436 experts of pinning the policy had found affordable,
    /// on a machine whose driver pins 15.5 GiB in one allocation when idle.
    ///
    /// A fixed [`REFUSAL_STEP_BYTES`] converges on the ceiling from above to
    /// within one step, whatever the tier's size — a refused `cuMemAllocHost`
    /// is cheap — and can never exceed the budget, so the over-pinning guard the
    /// ceilings exist for still holds.
    ///
    /// # Then it grows back under page pressure
    ///
    /// A refusal mid-load is usually not the driver's ceiling but the machine's
    /// state: the pages are held by other processes' idle working sets and the
    /// file cache (Flash-Next's 14.81 GiB request was refused mid-load on a box
    /// whose driver pins 15.5 GiB in one allocation when idle). So once a size is
    /// granted short of `want_slots`, each round writes through
    /// [`PAGE_PRESSURE_BYTES`] of pageable memory — making the OS page others
    /// out — frees it, releases the pool and asks for one step more. It stops
    /// at `want_slots`, or at the first size refused even after pressure, in
    /// which case it takes back the size it held.
    pub(crate) fn new(want_slots: usize, slot_size: usize, use_: candle::vram::PinnedUse) -> Self {
        let Some(mut pool) = Self::stepping_down(want_slots, slot_size, use_) else {
            return Self::empty(use_);
        };
        while pool.num_slots < want_slots {
            let held = pool.num_slots;
            let target = step_up(held, want_slots, slot_size);
            if !press(PAGE_PRESSURE_BYTES) {
                tracing::info!(
                    target: "candle_transformers::expert_lre",
                    held,
                    "warm tier: no pageable GiB to press with; keeping the held size"
                );
                return pool;
            }
            // One pool at a time: holding both would need the old pool's RAM
            // twice over, which is exactly what is not free.
            drop(pool);
            match Self::try_alloc(target, slot_size, use_) {
                Some(grown) => pool = grown,
                None => {
                    tracing::info!(
                        target: "candle_transformers::expert_lre",
                        held,
                        refused = target,
                        "warm tier: refused even after page pressure; keeping the held size"
                    );
                    return Self::stepping_down(held, slot_size, use_)
                        .unwrap_or_else(|| Self::empty(use_));
                }
            }
        }
        pool
    }

    /// The largest pool at or below `want_slots` the driver grants, stepping
    /// down by [`REFUSAL_STEP_BYTES`] per refusal; `None` if not even one slot.
    fn stepping_down(
        want_slots: usize,
        slot_size: usize,
        use_: candle::vram::PinnedUse,
    ) -> Option<Self> {
        let mut slots = want_slots;
        while slots > 0 && slot_size > 0 {
            match Self::try_alloc(slots, slot_size, use_) {
                Some(pool) => return Some(pool),
                None => {
                    let next = step_down(slots, slot_size);
                    tracing::warn!(
                        target: "candle_transformers::expert_lre",
                        slots,
                        next,
                        gib = slots.saturating_mul(slot_size) as f64 / 1e9,
                        "warm tier: cuMemAllocHost refused; stepping down"
                    );
                    slots = next;
                }
            }
        }
        None
    }

    fn try_alloc(
        num_slots: usize,
        slot_size: usize,
        use_: candle::vram::PinnedUse,
    ) -> Option<Self> {
        // A wrapped product would ask `cuMemAllocHost` for a small buffer and
        // then hand out `num_slots` slots over it, which is the same
        // out-of-bounds write the accessors above refuse — reached through
        // arithmetic instead of through an index. `None` is the honest answer
        // and puts it on the stepping-down path in [`Self::new`], which
        // converges on a size that does not wrap.
        let total_size = num_slots.checked_mul(slot_size)?;
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let result = unsafe { cudarc::driver::sys::cuMemAllocHost_v2(&mut ptr, total_size) };
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        // Feed the process-wide gauge: pinned memory is non-pageable, so the
        // host-RAM availability measurement must treat it as structural.
        candle::vram::note_host_pinned_alloc(use_, total_size as u64);
        // The deepest point of the run for free host RAM: the tier is the
        // largest pinned claim the engine makes and everything it needs after
        // this has to fit in what is left. Sampling here is what makes the
        // headroom tunable against a measurement instead of a guess.
        candle::vram::sample_available_low_water();
        tracing::info!(
            target: "candle_transformers::expert_lre",
            slots = num_slots,
            gib = total_size as f64 / 1e9,
            slot_kib = slot_size as f64 / 1024.0,
            "warm tier: pinned host pool allocated"
        );
        Some(Self {
            base: ptr as *mut u8,
            total_size,
            slot_size,
            num_slots,
            use_,
        })
    }

    /// A mutable byte slice for a slot — the destination of the one fill it
    /// ever receives.
    ///
    /// # The bounds hold in release
    ///
    /// This hands out a raw slice over `cuMemAllocHost` memory, so an index or
    /// length past the pool writes into whatever the process has after it —
    /// silently, with no fault to catch it, because pinned host pages are as
    /// writable as any other part of the address space. Every other bound in
    /// this cache is enforced rather than assumed (`claim_dense` against the
    /// weight floor, `copy_to_host_on_stream` against `dst.len()`), and a
    /// `debug_assert` here would be exactly the one that is absent from the
    /// builds that run: the gates and the daemon are `--release`.
    ///
    /// A violation is a bookkeeping bug — `slot_idx` comes from the residency
    /// map and `len` is the pack's record stride, which is also what
    /// `slot_size` was cut to — so it panics rather than returning a `Result`.
    /// There is no recovery to offer a caller whose own indices are wrong, and
    /// a loud abort at the offending call is worth far more than a corrupted
    /// heap discovered later somewhere else.
    #[inline]
    pub(crate) fn slot_mut(&mut self, slot_idx: usize, len: usize) -> &mut [u8] {
        assert!(
            slot_idx < self.num_slots,
            "warm tier: slot {slot_idx} is past the pool's {} slots",
            self.num_slots,
        );
        assert!(
            len <= self.slot_size,
            "warm tier: a {len} B write does not fit slot {slot_idx}'s {} B",
            self.slot_size,
        );
        unsafe {
            let ptr = self.base.add(slot_idx * self.slot_size);
            std::slice::from_raw_parts_mut(ptr, len)
        }
    }

    /// A mutable slice spanning `n_slots` consecutive slots from `first`.
    ///
    /// The bulk fill's destination: the pool is one contiguous allocation, so a
    /// run of slots is a run of bytes, and the whole warm tier can be read in
    /// one batch of positioned reads rather than one call per expert.
    /// [`Self::slot_mut`] would be a lie here — it promises a single slot's
    /// worth and asserts it.
    ///
    /// Bounds-checked in release for the reason given on [`Self::slot_mut`],
    /// and the sum is checked too: `first + n_slots` is the one arithmetic in
    /// this file that can wrap on its way to being compared.
    #[inline]
    pub(crate) fn span_mut(&mut self, first: usize, n_slots: usize) -> &mut [u8] {
        let end = first
            .checked_add(n_slots)
            .expect("warm tier: span end overflows usize");
        assert!(
            end <= self.num_slots,
            "warm tier: span [{first}, {end}) is past the pool's {} slots",
            self.num_slots,
        );
        unsafe {
            let ptr = self.base.add(first * self.slot_size);
            std::slice::from_raw_parts_mut(ptr, n_slots * self.slot_size)
        }
    }

    /// A shared byte slice for a slot — the source of every promotion.
    ///
    /// Bounds-checked in release for the reason given on [`Self::slot_mut`].
    /// A read past the pool is the milder half of the same bug — it feeds an
    /// H2D copy, so it turns unrelated process memory into expert weights
    /// rather than the other way round.
    #[inline]
    pub(crate) fn slot_ref(&self, slot_idx: usize, len: usize) -> &[u8] {
        assert!(
            slot_idx < self.num_slots,
            "warm tier: slot {slot_idx} is past the pool's {} slots",
            self.num_slots,
        );
        assert!(
            len <= self.slot_size,
            "warm tier: a {len} B read exceeds slot {slot_idx}'s {} B",
            self.slot_size,
        );
        unsafe {
            let ptr = self.base.add(slot_idx * self.slot_size);
            std::slice::from_raw_parts(ptr, len)
        }
    }

    /// Address of slot `slot_idx`'s first byte. Pinned memory from
    /// `cuMemAllocHost` is mapped into the device's address space at the same
    /// address (unified addressing), so this is also where a kernel reads it.
    #[inline]
    pub(crate) fn slot_addr(&self, slot_idx: usize) -> u64 {
        assert!(
            slot_idx < self.num_slots,
            "warm tier: slot {slot_idx} is past the pool's {} slots",
            self.num_slots,
        );
        self.base as u64 + (slot_idx * self.slot_size) as u64
    }

    /// The pool's addresses, `[lo, hi)` — what a device-side classifier tests
    /// an entry against to know it names this pool.
    #[inline]
    pub(crate) fn range(&self) -> (u64, u64) {
        (self.base as u64, self.base as u64 + self.total_size as u64)
    }

    /// Total number of slots.
    #[inline]
    pub(crate) fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Bytes held, for the memory report.
    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_size
    }

    /// An empty pool — no warm tier at all, which the invariant permits.
    pub(crate) fn empty(use_: candle::vram::PinnedUse) -> Self {
        Self {
            base: std::ptr::null_mut(),
            total_size: 0,
            slot_size: 0,
            num_slots: 0,
            use_,
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for WarmPool {
    fn drop(&mut self) {
        if !self.base.is_null() {
            let result =
                unsafe { cudarc::driver::sys::cuMemFreeHost(self.base as *mut std::ffi::c_void) };
            if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                tracing::warn!("WarmPool: cuMemFreeHost failed: {:?}", result);
            }
            candle::vram::note_host_pinned_free(self.use_, self.total_size as u64);
        }
    }
}

// SAFETY: the pinned memory is allocated via cuMemAllocHost, which returns a
// host-accessible pointer valid on any thread, and the pool owns it alone.
#[cfg(feature = "cuda")]
unsafe impl Send for WarmPool {}

// SAFETY: the safe accessors that mutate (`slot_mut`, `span_mut`) take `&mut
// self`, which a shared pool (`Arc`) makes unreachable; through `&self` the
// pool only hands out addresses and reads. The writes made after the fill go
// through raw slot addresses under the pad's slot protocol (`pad`, `stager`),
// which writes a slot only while no reader holds its address — not through
// any reference this impl shares.
#[cfg(feature = "cuda")]
unsafe impl Sync for WarmPool {}

#[cfg(test)]
mod tests {
    use super::{can_go_cold, holds_every_expert, step_down, step_up, WarmPool};
    use super::{stratified_membership, vram_startup_set};
    use cudarc::driver::DevicePtr;
    use std::collections::HashSet;

    /// The first `n` experts in flat `(layer, expert)` order — a VRAM set
    /// whose layout the complement tests can name exactly.
    fn prefix(n: usize, experts_per_layer: usize) -> Vec<(usize, usize)> {
        (0..n)
            .map(|i| (i / experts_per_layer, i % experts_per_layer))
            .collect()
    }

    /// **Flash-Next on WhiteWorld's 3090: the pinned layers whole, the rest
    /// level.** 49 rows of 512, 5,713 slots: rows 0–1 take 1,024, and the
    /// 4,689 left over 47 rows are 99 each with the remainder of 36 one apiece
    /// on the first rows — where a flat prefix put rows 2–10 on whole and
    /// nothing past row 11.
    #[test]
    fn the_vram_set_is_the_pinned_layers_then_level_across_the_rest() {
        let set = vram_startup_set(49, 512, 5_713, 2, 7);
        assert_eq!(set.len(), 5_713);
        assert!(
            set[..1_024]
                .iter()
                .enumerate()
                .all(|(i, &(l, e))| (l, e) == (i / 512, i % 512)),
            "the pinned layers fill first, whole and in order"
        );
        let counts = per_layer_counts(&set, 49);
        assert_eq!(&counts[..2], &[512, 512]);
        assert!(counts[2..38].iter().all(|&c| c == 100), "{counts:?}");
        assert!(counts[38..].iter().all(|&c| c == 99), "{counts:?}");
        let unique: HashSet<(usize, usize)> = set.iter().copied().collect();
        assert_eq!(unique.len(), set.len(), "an expert was placed twice");
    }

    /// A card that holds every expert gets every expert once, and one smaller
    /// than the pinned set gets the front of it.
    #[test]
    fn the_vram_set_is_bounded_by_the_model_and_the_card() {
        let all = vram_startup_set(4, 8, 999, 2, 1);
        assert_eq!(all.len(), 32);
        assert_eq!(all.iter().copied().collect::<HashSet<_>>().len(), 32);
        assert_eq!(vram_startup_set(4, 8, 10, 2, 1), prefix(10, 8));
        assert!(vram_startup_set(4, 8, 0, 2, 1).is_empty());
    }

    /// The draw within a layer is reproducible in the seed and reaches the far
    /// end of the layer, like the warm tier's.
    #[test]
    fn the_vram_draw_is_seeded_and_reaches_the_whole_layer() {
        let a = vram_startup_set(6, 64, 2 * 64 + 4 * 16, 2, 3);
        assert_eq!(a, vram_startup_set(6, 64, 2 * 64 + 4 * 16, 2, 3));
        assert_ne!(a, vram_startup_set(6, 64, 2 * 64 + 4 * 16, 2, 4));
        assert!(a[128..].iter().any(|&(_, e)| e >= 32), "{a:?}");
    }

    /// **The complement of a spread VRAM set is spread too.** Every layer's
    /// warm share comes from the experts the card does not hold, so no expert
    /// is in both tiers while another has neither, and the shares stay level.
    #[test]
    fn the_warm_draw_skips_a_spread_vram_set_level_across_layers() {
        let vram = vram_startup_set(10, 32, 2 * 32 + 8 * 8, 2, 11);
        let warm = stratified_membership(10, 32, 8 * 20, &vram, 2, 12);
        let on_card: HashSet<(usize, usize)> = vram.iter().copied().collect();
        assert!(warm.iter().all(|k| !on_card.contains(k)), "{warm:?}");
        let counts = per_layer_counts(&warm, 10);
        assert_eq!(&counts[..2], &[0, 0]);
        assert!(counts[2..].iter().all(|&c| c == 20), "{counts:?}");
    }

    /// Flash-Next on the RTX PRO 5000: 24,064 warm slots, all pinned, for the
    /// 47 evictable layers of 512 — nothing can go cold. One slot short, or
    /// one slot pageable, and something can; a cache holding every expert in
    /// VRAM never can, whatever its warm tier.
    #[test]
    fn only_a_short_or_pageable_warm_tier_leaves_an_expert_cold() {
        assert!(!can_go_cold(false, 24_064, 47 * 512, 0));
        assert!(can_go_cold(false, 24_063, 47 * 512, 0));
        assert!(can_go_cold(false, 24_064, 47 * 512, 1));
        assert!(!can_go_cold(true, 0, 47 * 512, 0));
    }

    /// **A zone that opens holding every expert but can retract below them does
    /// not hold every expert.** BlackWorld's Qwen4-35B-A3B: 41 rows of 256 is
    /// 10,496 experts in a zone of 10,496 slots whose floor is far lower — not
    /// all-resident. A floor of the whole set is, and a lent guest block comes
    /// off the floor first.
    #[test]
    fn only_a_floor_covering_every_expert_holds_every_expert() {
        assert!(!holds_every_expert(385, 0, 41 * 256));
        assert!(!holds_every_expert(10_495, 0, 10_496));
        assert!(holds_every_expert(10_496, 0, 10_496));
        assert!(!holds_every_expert(10_496, 1, 10_496));
        assert!(holds_every_expert(10_497, 1, 10_496));
    }

    /// A refusal costs 512 MiB of slots, rounded up to whole slots: 388 slots
    /// of Flash-Next's 1,384,448-byte stride (536,870,912 / 1,384,448 =
    /// 387.8), and exactly 512 slots of 1 MiB.
    #[test]
    fn a_refusal_steps_down_by_512_mib_of_slots() {
        assert_eq!(step_down(11_484, 1_384_448), 11_096);
        assert_eq!(step_down(1_000, 1 << 20), 488);
    }

    /// Growth under page pressure takes the same 512 MiB step, capped at the
    /// size the policy asked for.
    #[test]
    fn page_pressure_grows_by_512_mib_up_to_the_want() {
        assert_eq!(step_up(11_096, 11_484, 1_384_448), 11_484);
        assert_eq!(step_up(10_000, 11_484, 1_384_448), 10_388);
        assert_eq!(step_up(5, 5, 1 << 20), 5);
    }

    /// Always at least one slot fewer, and never below zero, so the retry loop
    /// terminates at any size.
    #[test]
    fn a_refusal_always_makes_progress() {
        assert_eq!(step_down(10, 1 << 30), 9);
        assert_eq!(step_down(100, 1 << 20), 0);
        assert_eq!(step_down(0, 1 << 20), 0);
    }

    fn per_layer_counts(m: &[(usize, usize)], num_layers: usize) -> Vec<usize> {
        let mut counts = vec![0usize; num_layers];
        for &(layer, _) in m {
            counts[layer] += 1;
        }
        counts
    }

    /// The defect stratification exists to remove: every layer gets the same
    /// count, so no layer is left permanently short by a coin flip at startup.
    #[test]
    fn every_layer_gets_the_same_share() {
        let m = stratified_membership(48, 128, 48 * 40, &[], 0, 0xC0FFEE);
        assert_eq!(m.len(), 48 * 40);
        assert!(per_layer_counts(&m, 48).iter().all(|&c| c == 40));
    }

    /// A total that does not divide evenly spreads the remainder one per layer,
    /// so the spread between the fullest and emptiest layer is never above one.
    #[test]
    fn a_remainder_is_spread_one_per_layer() {
        let m = stratified_membership(48, 128, 48 * 40 + 7, &[], 0, 1);
        let counts = per_layer_counts(&m, 48);
        assert_eq!(m.len(), 48 * 40 + 7);
        assert_eq!(counts.iter().filter(|&&c| c == 41).count(), 7);
        assert_eq!(counts.iter().filter(|&&c| c == 40).count(), 41);
    }

    /// No expert may appear twice: two warm slots holding one expert would
    /// waste a slot and leave `ram` pointing at whichever was written last.
    #[test]
    fn no_expert_is_drawn_twice() {
        let m = stratified_membership(8, 16, 8 * 9, &[], 0, 42);
        let unique: HashSet<(usize, usize)> = m.iter().copied().collect();
        assert_eq!(unique.len(), m.len());
    }

    /// The draw is reproducible from its seed, and a different seed moves it —
    /// so a warm-tier measurement is attributable to a change, not to luck.
    #[test]
    fn the_draw_is_deterministic_in_the_seed() {
        let a = stratified_membership(8, 64, 8 * 10, &[], 0, 7);
        let b = stratified_membership(8, 64, 8 * 10, &[], 0, 7);
        let c = stratified_membership(8, 64, 8 * 10, &[], 0, 8);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    /// Asking for more than the model has yields the whole model once, not a
    /// list with repeats or an over-long one.
    #[test]
    fn asking_for_everything_yields_each_expert_once() {
        let m = stratified_membership(4, 8, 999, &[], 0, 3);
        assert_eq!(m.len(), 32);
        let unique: HashSet<(usize, usize)> = m.iter().copied().collect();
        assert_eq!(unique.len(), 32);
    }

    /// A warm tier of zero is legal — the cold tier holds every expert — and
    /// must produce an empty membership rather than a panic.
    #[test]
    fn a_zero_sized_warm_tier_is_empty_not_an_error() {
        assert!(stratified_membership(48, 128, 0, &[], 0, 1).is_empty());
        assert!(stratified_membership(0, 128, 100, &[], 0, 1).is_empty());
        assert!(stratified_membership(48, 0, 100, &[], 0, 1).is_empty());
        // Every layer pinned: nothing is evictable, so nothing is drawable.
        assert!(stratified_membership(2, 128, 100, &[], 2, 1).is_empty());
    }

    /// The draw covers the whole expert range rather than clustering at the
    /// front — a sampler that always took `0..take` would pass every test above.
    #[test]
    fn the_draw_reaches_the_far_end_of_a_layer() {
        let m = stratified_membership(1, 128, 16, &[], 0, 99);
        assert!(
            m.iter().any(|&(_, e)| e >= 64),
            "every drawn expert came from the first half: {m:?}"
        );
    }

    /// **The pinned prefix is never drawn, in either pass.**
    ///
    /// Those experts are permanently VRAM-resident, so a warm copy could only be
    /// read by a load that cannot happen — and unlike the rest of the VRAM set,
    /// which pass 2 legitimately insures against eviction, there is no eviction to
    /// insure against. A slot spent here is a slot the evictable set does not
    /// get. Asking for more than the drawable set holds must therefore return
    /// only the drawable set, not fall back to the pinned layers.
    #[test]
    fn the_pinned_prefix_is_never_drawn() {
        // 4 layers × 8 experts, layers 0–1 pinned: 16 drawable, ask for all 32.
        let m = stratified_membership(4, 8, 32, &[], 2, 5);
        assert_eq!(m.len(), 16, "the draw reached past the drawable set");
        for &(layer, expert) in &m {
            assert!(
                layer >= 2,
                "warm slot spent on L{layer}E{expert}, which is permanently resident"
            );
        }
        let unique: HashSet<(usize, usize)> = m.iter().copied().collect();
        assert_eq!(unique.len(), 16);
        // Both drawable layers get an equal share, as they do without pinning.
        let counts = per_layer_counts(&m, 4);
        assert_eq!(counts, vec![0, 0, 8, 8]);
    }

    /// The pinned skip composes with the VRAM set rather than replacing it:
    /// the set still orders *which* evictable experts are taken first.
    #[test]
    fn pinning_and_the_vram_set_compose() {
        // 4 layers × 8; layers 0–1 pinned; VRAM holds the first 20 (so layer 2
        // is entirely on the card and layer 3 has 4 on, 4 off).
        let m = stratified_membership(4, 8, 4, &prefix(20, 8), 2, 9);
        assert_eq!(m.len(), 4);
        for &(layer, expert) in &m {
            assert!(layer >= 2, "drew pinned L{layer}E{expert}");
            assert!(
                layer * 8 + expert >= 20,
                "drew L{layer}E{expert}, which VRAM already holds, while the \
                 complement still had candidates"
            );
        }
    }

    /// **The point of skipping the VRAM set.** With room for exactly the
    /// complement of the startup VRAM fill, every warm slot goes to an expert
    /// VRAM will *not* hold — so the whole miss stream is covered and none of
    /// the tier is spent on guaranteed hits.
    #[test]
    fn the_complement_of_vram_is_taken_first() {
        // 4 layers × 8 experts; VRAM takes the first 12 (layer 0 and half of 1).
        let m = stratified_membership(4, 8, 20, &prefix(12, 8), 0, 5);
        assert_eq!(m.len(), 20);
        for &(layer, expert) in &m {
            assert!(
                layer * 8 + expert >= 12,
                "warm slot spent on L{layer}E{expert}, which VRAM already holds"
            );
        }
    }

    /// Once the complement is covered, the remaining slots insure the
    /// VRAM-resident experts against eviction rather than going unused.
    #[test]
    fn slots_past_the_complement_fall_back_to_the_vram_resident() {
        let m = stratified_membership(4, 8, 28, &prefix(12, 8), 0, 5);
        assert_eq!(m.len(), 28);
        let unique: HashSet<(usize, usize)> = m.iter().copied().collect();
        assert_eq!(unique.len(), 28, "an expert was drawn twice across passes");
        // All 20 outside the prefix, plus 8 of the 12 inside it.
        let inside = m.iter().filter(|&&(l, e)| l * 8 + e < 12).count();
        assert_eq!(inside, 8);
    }

    /// The complement pass stays stratified even though the prefix leaves the
    /// layers with unequal pools: a layer that has candidates never falls two
    /// behind one that does.
    #[test]
    fn the_complement_pass_stays_level_across_layers() {
        // VRAM takes layers 0–1 entirely, so only layers 2–3 have candidates.
        let m = stratified_membership(4, 8, 9, &prefix(16, 8), 0, 11);
        let counts = per_layer_counts(&m, 4);
        assert_eq!(counts[0], 0);
        assert_eq!(counts[1], 0);
        assert!(
            counts[2].abs_diff(counts[3]) <= 1,
            "layers 2 and 3 got {} and {}",
            counts[2],
            counts[3]
        );
    }

    /// A layer the VRAM set covers in part splits that layer's pool rather than
    /// rounding it to a whole layer either way.
    #[test]
    fn a_layer_partly_on_the_card_splits_its_pool() {
        // 4 layers × 8; the first 10 on the card ⇒ layer 1 has 2 covered, 6 not.
        let m = stratified_membership(4, 8, 22, &prefix(10, 8), 0, 3);
        assert_eq!(m.len(), 22);
        for &(layer, expert) in &m {
            assert!(layer * 8 + expert >= 10, "L{layer}E{expert} is inside");
        }
        assert_eq!(per_layer_counts(&m, 4)[1], 6);
    }

    /// **The bandwidth denominator for expert promotion and prefetch.**
    ///
    /// Whether prefetching can help at all depends on which side of saturation
    /// the warm→VRAM path runs on, and that cannot be read off the load counts
    /// alone — it needs the achievable ceiling on THIS machine. Measures the
    /// real path: `cuMemAllocHost_v2` pinned source, one whole expert slot per
    /// copy, issued on a stream exactly as `build_slot_from_record_on_stream`
    /// does.
    ///
    /// Reports three numbers, because they answer different questions:
    ///  * **pinned, back-to-back** — the ceiling a perfectly-pipelined copy
    ///    engine could reach.
    ///  * **pinned, one-at-a-time (sync per copy)** — what a demand load that
    ///    something is waiting on actually gets, latency included.
    ///  * **pageable** — the penalty for missing the pinned tier.
    ///
    /// Prints rather than asserts a threshold: this is a property of the host's
    /// PCIe link, not of our code, and a hard number here would just encode one
    /// machine's bus into the test suite.
    #[test]
    #[ignore]
    fn measure_h2d_bandwidth_at_expert_slot_size() {
        use candle::{DType, Device, Tensor};

        // The real geometry: 14.2 MB per expert slot on DeepSeek-V4-Flash.
        const SLOT_BYTES: usize = 14_200_000;
        const COPIES: usize = 64;

        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("[skip] no CUDA device");
            return;
        };
        let Device::Cuda(cuda) = &device else {
            unreachable!("new_cuda yields a cuda device")
        };

        let Some(mut pool) =
            WarmPool::try_alloc(1, SLOT_BYTES, candle::vram::PinnedUse::WeightWarmTier)
        else {
            eprintln!("[skip] could not pin {SLOT_BYTES} bytes");
            return;
        };
        // Touch the source so the pages are resident and the first copy is not
        // paying for a fault that belongs to setup rather than to the link.
        // Through the accessor, so the benchmark measures the same bounded path
        // the pipeline takes rather than a raw slice beside it.
        let src = pool.slot_mut(0, SLOT_BYTES);
        src.fill(0xA5);

        let elems = SLOT_BYTES / 4;
        let dst = Tensor::zeros(elems, DType::F32, &device).expect("device buffer");
        let stream = cuda.cuda_stream();
        let (storage, _) = dst.storage_and_layout();
        // `_guard` keeps the device pointer valid for every copy below.
        let (dst_ptr, _guard) = match &*storage {
            candle::Storage::Cuda(s) => s
                .as_cuda_slice::<f32>()
                .expect("f32 device buffer")
                .device_ptr(&stream),
            _ => unreachable!("cuda tensor"),
        };

        let copy = |n: usize, sync_each: bool| -> f64 {
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                unsafe {
                    cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                        dst_ptr,
                        pool.base as *const std::ffi::c_void,
                        SLOT_BYTES,
                        stream.cu_stream(),
                    );
                }
                if sync_each {
                    stream.synchronize().expect("sync");
                }
            }
            if !sync_each {
                stream.synchronize().expect("sync");
            }
            let secs = t0.elapsed().as_secs_f64();
            (n * SLOT_BYTES) as f64 / secs / 1e9
        };

        // Warm up: the first transfer on a fresh context pays one-off setup.
        let _ = copy(4, false);
        let streamed = copy(COPIES, false);
        let per_copy = copy(COPIES, true);

        let mut pageable_src = vec![0xA5u8; SLOT_BYTES];
        pageable_src[0] = 1;
        let t0 = std::time::Instant::now();
        for _ in 0..COPIES {
            unsafe {
                cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    dst_ptr,
                    pageable_src.as_ptr() as *const std::ffi::c_void,
                    SLOT_BYTES,
                    stream.cu_stream(),
                );
            }
        }
        stream.synchronize().expect("sync");
        let pageable = (COPIES * SLOT_BYTES) as f64 / t0.elapsed().as_secs_f64() / 1e9;

        // ── The other half of the question: what does a synchronous D2H COST,
        // independent of how much data it moves or what the GPU is doing? ──
        //
        // The latency floor of a synchronous small D2H on this driver: the price
        // of any host round trip left on the hot path, as against GPU catch-up
        // (real work, only fixable by making the work cheaper). The expert path
        // makes no routing readback — its routing summary reaches the host
        // through mapped memory with nothing on the device waiting — so this is
        // what that design avoids paying per MoE layer. Draining the queue first
        // and then timing a 512-byte readback isolates the latency with
        // certainty: there is nothing left to catch up on.
        let tiny = Tensor::zeros(128, DType::F32, &device).expect("tiny buffer");
        stream.synchronize().expect("drain");
        let t0 = std::time::Instant::now();
        const READBACKS: usize = 200;
        for _ in 0..READBACKS {
            let _ = tiny.to_vec1::<f32>().expect("readback");
        }
        let per_readback_us = t0.elapsed().as_secs_f64() * 1e6 / READBACKS as f64;

        eprintln!(
            "[h2d] slot={:.1} MB, {COPIES} copies",
            SLOT_BYTES as f64 / 1e6
        );
        eprintln!(
            "[d2h] empty-queue sync readback (512 B) = {per_readback_us:.0} us \
             — the latency floor of any synchronous D2H on this driver"
        );
        eprintln!("[h2d] pinned, back-to-back   = {streamed:.1} GB/s");
        eprintln!(
            "[h2d] pinned, sync per copy  = {per_copy:.1} GB/s  ({:.2} ms per expert)",
            SLOT_BYTES as f64 / per_copy / 1e6
        );
        eprintln!("[h2d] pageable, back-to-back = {pageable:.1} GB/s");
    }

    // ── Pinned-memory bounds ──────────────────────────────────────────────
    //
    // The accessors hand out raw slices over `cuMemAllocHost` memory, where an
    // overrun is a silent write into unrelated process memory rather than a
    // fault. These run in the same `--release` configuration the gates do,
    // which is the whole point of them: a `debug_assert` is absent from every
    // build that matters.
    //
    // The first four need no device — an empty pool has zero slots, so every
    // index is out of bounds, and the overflow is refused before
    // `cuMemAllocHost` is reached.

    #[test]
    #[should_panic(expected = "past the pool's 0 slots")]
    fn an_empty_pool_refuses_a_slot_read() {
        let pool = WarmPool::empty(candle::vram::PinnedUse::WeightWarmTier);
        let _ = pool.slot_ref(0, 0);
    }

    #[test]
    #[should_panic(expected = "past the pool's 0 slots")]
    fn an_empty_pool_refuses_a_slot_write() {
        let mut pool = WarmPool::empty(candle::vram::PinnedUse::WeightWarmTier);
        let _ = pool.slot_mut(0, 0);
    }

    #[test]
    #[should_panic(expected = "span [0, 1) is past the pool's 0 slots")]
    fn an_empty_pool_refuses_a_span() {
        let mut pool = WarmPool::empty(candle::vram::PinnedUse::WeightWarmTier);
        let _ = pool.span_mut(0, 1);
    }

    #[test]
    fn a_wrapping_slot_count_is_refused_before_allocating() {
        // `num_slots * slot_size` wraps to a small number; the checked multiply
        // must answer `None` rather than pin that small buffer and then hand
        // out `num_slots` slots over it.
        assert!(WarmPool::try_alloc(
            usize::MAX / 4 + 1,
            8,
            candle::vram::PinnedUse::WeightWarmTier
        )
        .is_none());
        assert!(
            WarmPool::try_alloc(usize::MAX, 2, candle::vram::PinnedUse::WeightWarmTier).is_none()
        );
    }

    /// The length bound, which needs real pinned memory to have a slot size at
    /// all — hence the device, without which `cuMemAllocHost` answers
    /// `NOT_INITIALIZED` and the test would pass by skipping the thing it
    /// exists to check. Skips only where there is no CUDA device: the bound is
    /// the property under test, not the machine's ability to pin.
    #[test]
    fn a_write_wider_than_its_slot_panics() {
        const SLOT: usize = 4096;
        let Ok(_device) = candle::Device::new_cuda(0) else {
            eprintln!("[skip] no CUDA device");
            return;
        };
        let Some(mut pool) = WarmPool::try_alloc(2, SLOT, candle::vram::PinnedUse::WeightWarmTier)
        else {
            eprintln!("[skip] could not pin {} B", 2 * SLOT);
            return;
        };
        // Exactly a slot is fine, and so is the last slot.
        assert_eq!(pool.slot_mut(0, SLOT).len(), SLOT);
        assert_eq!(pool.slot_mut(1, SLOT).len(), SLOT);
        assert_eq!(pool.span_mut(0, 2).len(), 2 * SLOT);

        // One byte past, and one slot past, both refused. `catch_unwind` rather
        // than `#[should_panic]` so the pool stays alive across both probes and
        // is freed once, by its own `Drop`, at the end of the test.
        let too_wide = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.slot_mut(0, SLOT + 1);
        }));
        assert!(
            too_wide.is_err(),
            "a write one byte past the slot must panic, not run"
        );
        let too_far = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.slot_mut(2, SLOT);
        }));
        assert!(
            too_far.is_err(),
            "a write to the slot after the last must panic, not run"
        );
    }
}
