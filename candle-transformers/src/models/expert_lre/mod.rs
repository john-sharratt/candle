//! Expert cache: four tiers and one device-side expert path.
//!
//! The infrastructure for MoE (Mixture-of-Experts) models whose experts do not
//! all fit in VRAM. Every expert is readable by the GPU at all times, from VRAM
//! (a weight-zone slot), from pinned host memory (a warm-tier or pad slot), or
//! — cold — from the NVMe pack once the stager has staged it into the pad. The
//! live table (`live_table`) names where; `docs/moe_live_dispatch_design.md`
//! §0 is the design.
//!
//! ## Architecture
//!
//! - **The forward thread** (`dispatch`) enqueues each MoE layer — bucketize,
//!   gather, gate / up / down, scatter — and never waits on the host. The expert
//!   GEMMs' worker blocks copy every non-VRAM expert's row tiles into VRAM
//!   scratch and compute them; only a cold expert's workers wait, on a host
//!   store.
//! - **The stager** (`stager`) is the only reader of the pack: it stages each
//!   routed row's cold experts into the pad and publishes them, with no CUDA
//!   call on the way.
//! - **The pipeline thread** (`pipeline`) owns VRAM residency — scores, the
//!   Markov transition matrix, promotion into VRAM with the copy engine,
//!   eviction — off the critical path. It exclusively owns
//!   `ExpertCacheInner` with `&mut self`; the per-expert places it shares with
//!   the stager live behind one lock (`residency`), which also writes the
//!   table, under the reclaim rule (`reclaim`).
//!
//! ## Eviction policy
//!
//! Eviction is a **retarget** — every expert has a copy in the pack, and a host
//! copy stays where it is when its expert is promoted — so it moves no bytes.
//! A promotion takes a free
//! slot, else the best victim [`cache::ExpertCacheInner::rank_victims`] offers
//! that the reclaim rule lets go now: a row with no invocation in flight.
//!
//! ### The eviction key: `score × position × reload tier`, in two recency passes
//!
//!   - **score** — the lightly-decayed access frequency above; the dominant
//!     term, so the cache behaves as LFU with a recency decay.
//!   - **position** — a `[0.25, 1.0]` multiplier that FALLS with forward
//!     (wrapped) reuse distance (`cache::behind_protection`, floor
//!     `FADE_FLOOR`).  Bélády's direction, and computable rather
//!     than predicted: the layer traversal is a cycle, so the distance to an
//!     expert's next use is a subtraction.  The layer about to be routed is
//!     most protected; the layer just executed is the preferred victim.
//!   - **reload tier** — a tilt, not a pass: a pack-only resident's key is
//!     scaled by `PACK_ONLY_PROTECTION` (2.0) and it competes with every
//!     warm-backed one on the same least-used order.  A warm miss is a
//!     host-to-device copy where a pack miss is a page-cache-bypassing NVMe
//!     read an order of magnitude slower.
//!   - **recency** — a pass, not a weight (`RECENCY_PASSES`): every eviction
//!     visits the experts their row did not route on its last visit first,
//!     and the ones it did only for the shortfall, each pass over both
//!     reload tiers.
//!
//! ### Early-layer pinning
//!
//! Experts in the first [`PINNED_LAYERS`] MoE layers are never evicted: they
//! run first every pass with no compute ahead of them to overlap a DMA
//! against, so evicting them guarantees a cold miss at maximum stall.
//!
//! The depth is a **constant**, not a function of capacity. The warm tier's
//! draw skips these layers — they never miss, so a host copy would serve
//! nothing — and on the 3.6-35B that returns 943 MiB of pinned host RAM to the
//! evictable set, the only set that generates misses. Their records are in the
//! pack like every other layer's, which is where the startup fill reads them
//! from. What guarantees the cache can always hold them is the zone's floor —
//! `cache::minimum_resident_slots` prices the pinned set plus a full working
//! layer, and the elastic boundary may not retract below it.
//!
//! ### Evicting behind the wave
//!
//! Every promotion — a demand miss's or a read-ahead copy's — takes empty slots
//! first, then the promotion ring's ranked victims. The ranking scales each
//! resident's frequency by how far behind the wave its layer lies, fading from
//! L−1 (the least protected) back round the wrap to the layers about to run
//! (`cache::behind_protection`), so a mispredicted read-ahead is paid for from
//! the layers the wave has left, not from the ones it is about to route.
//!
//! ## Transition matrix and speculative prefetch
//!
//! An online-learned transition matrix tracks expert→expert routing
//! patterns across adjacent MoE layers.  For each pair of consecutive
//! layers `(L, L+1)`, a `[E × E]` co-occurrence matrix records how often
//! an expert at layer L is followed by each expert at layer L+1.
//!
//! The matrix is built incrementally during inference — no calibration pass
//! required, and no extra compute: it consumes routing IDs only, never live
//! activations, so it is free to evaluate and shared across every token in a
//! wave that routed to the same expert.  At each layer the predictor ranks the
//! likely *non-cached* experts for the next layer: those with a pinned copy are
//! promoted while the current layer computes, cold ones are staged into the pad.
//!
//! The Markov tables are one of three predictors: each row ahead's list is the
//! union of the router look-ahead's votes, the tables' candidates (with their
//! per-source confidence) and recent decode routing, ranked by what each
//! combination of evidence has measured to be worth and cut at a cap
//! ([`blend`]).
//!
//! Correct predictions turn misses into hits.  Incorrect ones occupy a slot the
//! eviction above will reclaim, taken first from layers the wave has already
//! left.
//!
//! Prediction is worth nothing at prefill width, where the next layer routes to
//! most of its experts and there is nothing to guess: a prefill-width row
//! promotes the next row's scored experts instead.
//!
//! ## Module structure
//!
//! | File | Contents |
//! |------|----------|
//! | [`types`]      | Shared data types (`MmapExpertRef`, `ExpertSlot`, stats, messages) |
//! | [`cache`]      | `ExpertCacheInner` — VRAM slots and the eviction policy |
//! | [`compute`]    | `QMatMul` re-export |
//! | [`transition`] | `TransitionMatrix` — online-learned routing predictor |
//! | [`pack`]       | `ExpertPack` — the authoritative cold tier, a section of the model pack |
//! | `section`      | building the expert section from a checkpoint; opening it; its geometry |
//! | [`pinned`]     | `WarmPool` — pinned host memory slots, and the warm draw |
//! | [`warm_tier`]  | `WarmTier` — the warm tier: pinned up to the page-lock ceiling, pageable past it |
//! | `pad`          | `Pad` — the mutable pinned tier cold experts are staged into |
//! | [`page_pressure`] | make the OS release RAM before a page-lock retry |
//! | `live_table`   | the live `[3][rows][E]` table in mapped memory, written by host stores |
//! | `residency`    | where every expert's copies are; the lock that writes the table |
//! | `reclaim`      | tickets, and when a slot may be reused or an entry go to 0 |
//! | `dispatch`     | the device-side expert forward on the forward thread |
//! | `stager`       | the stager thread: pack and pageable reads into the pad |
//! | [`pipeline`]   | the pipeline thread: promotion, prefetch, scores |
//! | `promo`        | the promotion ring the GPU fills missed experts into |
//! | `boundary`     | the elastic weight/KV boundary move |
//! | `slot_image`   | one expert's slot image: offsets, views, uploads |
//! | `startup`      | the startup fill, from the pack |
//! | `read_ahead`, `ahead_pins`, `link_rate` | read-ahead's window, pad pins and the link it is sized from |
//! | `votes`        | the router look-ahead's per-hop votes, beside the summary ring |
//! | `blend`        | one prediction list from votes, Markov and recency, ranked by learned cells |
//! | `fault`        | the word a launch reports a lost cold expert in, and the forward's error |
//! | `belady`, `routing_trace`, `replay` | the residency references and the offline policy replay |
//! | `stack_distance` | the misses a few more slots would catch — the weight side of the gallery's keep trade |
//! | `cpu_pool`     | the host CPU's pool for routed experts (`docs/cpu_expert_compute.md`) |
//! | [`handle`]     | `ExpertCache` public API |

/// The pad pins read-ahead holds for the pad-backed experts it lists.
#[cfg(feature = "cuda")]
mod ahead_pins;
/// Belady's optimal hit rate over a recorded routing — the residency ceiling.
mod belady;
/// One prediction list from the votes, Markov and recency, ranked by what each
/// combination of evidence has been worth.
mod blend;
#[cfg(feature = "cuda")]
mod boundary;
mod cache;
/// Which model an expert belongs to on a card whose cache every model shares:
/// the `(model, row, expert)` key and each model's place in the flat tables.
pub mod card_key;
#[cfg(feature = "cuda")]
mod cold_wait;
pub(crate) mod compute;
/// The host CPU's pool for routed experts: the kernel, the pool, its service
/// thread and the rings it shares with the device.
#[cfg(feature = "cuda")]
pub mod cpu_pool;
#[cfg(feature = "cuda")]
mod dispatch;
/// The elastic warm tier: the pageable part grown and shrunk with the
/// machine's RAM (`docs/elastic_warm_tier.md`).
#[cfg(feature = "cuda")]
mod elastic;
#[cfg(test)]
mod eval;
/// The word a live launch's workers report a lost cold expert in.
#[cfg(feature = "cuda")]
mod fault;
/// Where a wave's MoE invocations launch the graph segment they record into.
#[cfg(feature = "cuda")]
mod flush_schedule;
/// The guest block a device's zone sets aside at boot, stated by the daemon.
#[cfg(feature = "cuda")]
mod guest_block;
/// `pub(crate)` so the layer warm tier can size itself through the same three
/// host-RAM ceilings this one does — see `handle::warm_slots_for`.
pub(crate) mod handle;
/// The last forward's walk through the routed layers, for the telemetry page.
pub mod layer_trace;
/// Lending the guest block on the pipeline thread, and taking it back.
#[cfg(feature = "cuda")]
mod lend_block;
/// The host→device link's rate, measured at startup for read-ahead.
#[cfg(feature = "cuda")]
mod link_rate;
#[cfg(feature = "cuda")]
mod live_table;
#[cfg(all(test, feature = "cuda"))]
mod matmul_baseline;
/// `pub(crate)` so the layer pack shares this one's per-pair repack fingerprint
/// rather than growing a second definition of it — the two sections hold
/// weights repacked by identical code, so a change that invalidates one must
/// invalidate the other.
pub(crate) mod pack;
#[cfg(feature = "cuda")]
mod pad;
#[cfg(feature = "cuda")]
mod page_pressure;
/// `pub(crate)` for [`WarmPool`](pinned::WarmPool) alone, which is a generic
/// pinned-slot allocator with nothing expert-specific in it and is shared with
/// [`layer_stream`](crate::models::layer_stream). Its neighbour
/// `stratified_membership` *is* expert-specific — see
/// `layer_stream::warm` on why a layer tier draws a contiguous run instead.
pub(crate) mod pinned;
#[cfg(feature = "cuda")]
mod pipeline;
#[cfg(feature = "cuda")]
mod promo;
/// Read-ahead's host policy: its depth and its link window.
#[cfg(feature = "cuda")]
mod read_ahead;
/// Whether reading ahead pays: the link time per decode invocation that
/// switches the look-ahead and the read-ahead walk on and off.
#[cfg(feature = "cuda")]
mod read_ahead_gate;
/// The stager's per-read latency, by source.
mod read_latency;
/// The stager's reader queue: demand reads before speculative ones.
#[cfg(feature = "cuda")]
mod read_queue;
#[cfg(feature = "cuda")]
mod reclaim;
/// Evictions their victim's row routes again at its next visit, by claim kind.
mod regret;
/// Offline replay of residency policies over a written routing trace.
#[cfg(test)]
mod replay;
#[cfg(feature = "cuda")]
mod residency;
/// The pinned resident set: re-chosen between waves from decode's host
/// accesses.
mod resident;
/// The routing the pipeline thread served, kept for the residency ceiling.
mod routing_trace;
/// The expert section of a model pack: built from a checkpoint, opened at load.
#[cfg(feature = "cuda")]
pub(crate) mod section;
#[cfg(feature = "cuda")]
mod slot_image;
/// Fletcher-32 fingerprints of the resident expert weights, taken once after
/// the fill so a later corruption can be told from a bad fill.
#[cfg(feature = "cuda")]
pub mod slot_integrity;
/// The slot-tenancy tags bucketize's owner check reads.
#[cfg(feature = "tensor-assert")]
mod slot_owners;
/// LRU stack distances over the routing: the misses a few more slots catch.
#[cfg(feature = "cuda")]
mod stack_distance;
#[cfg(feature = "cuda")]
mod stager;
/// Which invocation of each row the device has begun — the reclaim key.
#[cfg(feature = "cuda")]
mod started;
#[cfg(feature = "cuda")]
mod startup;
mod transition;
mod types;
/// The router look-ahead votes, one ring slot per invocation.
#[cfg(feature = "cuda")]
mod votes;
#[cfg(feature = "cuda")]
pub(crate) mod warm_tier;
mod weight_plan;

// Re-exports — the public API of this module.
pub use crate::models::profile::ProfileSnapshot;
pub use blend::{cell_label, CellTable, CELLS};
#[cfg(feature = "cuda")]
pub use boundary::grow_tally;
#[cfg(feature = "cuda")]
pub use cache::minimum_resident_slots;
/// Shared with the layer cache, which pins the same count for the same reason:
/// the leading layers are reached first on every forward and have the least
/// time to be fetched, so they are the ones worth never fetching at all.
pub use cache::PINNED_LAYERS;
/// The router look-ahead's reach — the rows past a layer it predicts — and the
/// widest launch it runs on: a prompt prefill routes most of every row, which
/// leaves nothing to predict.
#[cfg(feature = "cuda")]
pub(crate) use dispatch::PREFILL_LAUNCH_TOKENS as LOOK_AHEAD_MAX_TOKENS;
#[cfg(all(test, feature = "tensor-assert"))]
pub(crate) use fault::ExpertFault;
#[cfg(feature = "tensor-assert")]
pub(crate) use fault::FaultWord;
#[cfg(feature = "cuda")]
pub use fault::{is_expert_stall, EXPERT_STALL_MARKER};
#[cfg(feature = "cuda")]
pub use guest_block::set_guest_block_bytes;
pub use handle::ExpertCache;
pub use handle::ExpertCacheSetup;
#[cfg(feature = "cuda")]
pub(crate) use handle::STAGED_HOPS;
#[cfg(feature = "cuda")]
pub use handle::{
    last_warm_tier_sizing, WarmTierSizing, CEILING_AVAILABLE, CEILING_HOST_BUDGET, CEILING_NONE,
    CEILING_PINNABLE, WARM_TIER_HEADROOM,
};
pub use read_latency::ReadLatency;
pub use regret::{tag_label, TAGS};
#[cfg(feature = "cuda")]
pub(crate) use slot_image::slot_bytes_for;
pub(crate) use transition::HOPS as LOOK_AHEAD_HOPS;
pub use types::{ExpertSlot, LookAhead, MmapExpertRef, PipelineStats};
pub use weight_plan::{WeightPlan, WeightPlanning};
