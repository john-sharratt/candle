//! Chunked (paged) KV cache backing storage.
//!
//! This module provides `ChunkedKvBacking`, which implements paged KV cache storage
//! with support for:
//! - Arc-based prefix sharing (COW - copy-on-write)
//! - Per-sequence slot allocation
//! - Efficient memory reuse via free lists
//! - Cooperative arena compaction for memory pressure relief
//! - **Quantized storage (Q4_0, Q8_0)** for memory savings
//!
//! # Module Structure
//!
//! - `types` - Core types: ChunkMeta, ChunkWindow, SequenceState, BlockTableState, SealedSequence, SealedChunk
//! - `arena` - Arena storage: Arena, ArenaKey, ArenaStorage, StoragePolicy
//! - `backing` - Main implementation: BackingInner, ChunkedKvBacking, registry
//! - `alloc` - Allocation: ensure_max_blocks, create_arena, alloc_chunk_for_key, ensure_for_*
//! - `io` - I/O operations: read_contiguous, write_contiguous
//! - `chunk_ops` - Chunk operations: migrate_chunk, sealed-block allocation, tier migration
//! - `sequence_ops` - Sequence operations: alloc_sequence, free_sequence, share_prefix, fork_sequence

// The arena layer's functions are transcriptions of CUDA kernel launches —
// pointers, extents, strides, formats, stream — and its queries return the raw
// multi-part tuples the kernels and the block tables are expressed in. Grouping
// either into structs would put a shape between this code and the layout it
// exists to describe, which is what makes it auditable against the `.cu` and the
// `KvHead` record. Same reasoning as `candle_core::quantized::cuda`.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

// Submodules
mod alloc;
mod arena;
mod arena_set;
mod arena_slots;
/// Device work between forwards, on a bump of held ground.
#[cfg(feature = "cuda")]
mod aside;
#[cfg(not(feature = "cuda"))]
mod aside_cpu;
mod backing;
#[cfg(feature = "cuda")]
mod band_addrs;
mod band_codec;
mod block_round_trip;
#[cfg(feature = "cuda")]
pub(crate) mod bump_arena;
mod chunk_ops;
mod cold_keys;
mod cold_logits;
// Quantize-on-evict drives the palette-4 selection/convert CUDA kernels end to
// end — every one of its imports is already `cfg(cuda)`, and there is no CPU
// form of it. Gated whole rather than shot through with per-item cfgs.
#[cfg(feature = "cuda")]
pub mod compact;
pub mod compact_map;
pub mod compact_plan;
// Minting a fresh `KvHead` record for each chunk a compaction relocated. CUDA only for
// the same reason `compact` is: there are no device records without a device.
#[cfg(feature = "cuda")]
mod compact_mint;
#[cfg(feature = "cuda")]
mod compress;
mod compression_policy;
pub(super) mod cpu_selection;
pub mod fletcher_golden;
mod format_census;
mod fresh_arenas;
mod gap;
mod gid_pool;
#[cfg(feature = "cuda")]
mod gpu_chunks;
#[cfg(not(feature = "cuda"))]
#[path = "gpu_chunks_dummy.rs"]
mod gpu_chunks;
mod pin_set;
pub use pin_set::PinSet;
#[cfg(all(test, feature = "cuda"))]
mod gpu_test_lock;
/// The growth direction's decision, split out so a trajectory can be run without
/// a device — see `docs/vram_partition_behavioural_tests.md`.
pub mod growth_policy;
#[cfg(feature = "cuda")]
pub mod guard;
#[cfg(feature = "cuda")]
pub mod guest_heap;
#[cfg(not(feature = "cuda"))]
mod guest_stage_cpu;
mod head_gids;
pub(crate) mod held_extents;
pub mod held_ground;
pub mod held_ledger;
mod io;
/// Whether a slot's K/V is still the K/V it was, and whether everything that
/// references it still legitimately does. Part of the `tensor-assert` harness — it
/// reads resident records back over the bus and hashes the arenas on the device, so
/// it compiles to nothing in a production build.
#[cfg(all(feature = "cuda", feature = "tensor-assert"))]
pub mod kv_integrity;
/// The launchers' scratch reserve, read where a wave is priced.
pub mod launch_scratch;
mod meta_pool;
pub mod migrate;
pub mod migrate_flight;
mod palette_layout;
/// Unconditional: the carve of a bulk prefill launch and the cut that bounds it
/// are host arithmetic the wave plan prices on any machine.
pub mod prefill_kv_stage;
#[cfg(feature = "cuda")]
pub(crate) mod region_pool;
/// Claimed regions coalesced into contiguous runs. Pure address arithmetic,
/// outside the `cuda` gate so it is tested anywhere.
pub mod region_runs;
#[cfg(feature = "tensor-assert")]
mod release_watch;
#[cfg(feature = "cuda")]
pub(crate) mod reservation;
/// Adaptive per-block format selection: each candidate format's sampled
/// reconstruction error against the production thresholds. Outside the `cuda`
/// gate so its CPU mirror and threshold tables are tested anywhere; only the
/// CUDA quantize path runs its GPU sampler.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub mod sampled_selection;
pub mod seal_gather;
#[cfg(test)]
mod selection_batches;
mod sequence_ops;
/// The version-2 signature capture: which layers are signed, and the launch
/// that reads a block's signature layer parts from its R16 Q.
pub mod sig_capture;
mod size_class;
#[cfg(feature = "cuda")]
pub(crate) mod slot_state_arena;
#[cfg(feature = "cuda")]
pub(crate) mod slot_upload_batch;
/// Where the tier may stand and what the KV side may reach. Pure arithmetic, and
/// outside the `cuda` gate so it can be exercised on any machine.
pub mod span_geometry;
/// Fixed-stride slot arenas, dedicated per span tenant: recurrent state, gallery
/// pages, QSA index pages, creep residuals. The bookkeeping is host arithmetic and
/// tested anywhere; the pool that claims regions is CUDA-only.
pub mod tenant_arena;
/// The chunked cache's core types: sealed sequences and chunks, and their
/// per-chunk metadata.
mod types;
/// The whole card cut by what holds each byte, once per wave — the bands the
/// performance page stacks and the batched gates log.
#[cfg(feature = "cuda")]
mod vram_bands;
// `wave_census` is instrumentation for the bump arenas' high-water marks: its
// only caller is `bump_arena`, so it shares that module's gating.
#[cfg(feature = "cuda")]
mod warm_lift;
#[cfg(feature = "cuda")]
mod wave_census;
pub mod wave_plan;
#[cfg(feature = "cuda")]
mod wave_release;
/// Unconditional: the phase spans are measurements, and everything that reads
/// them — the region carve, the row pricing — is integer arithmetic.
pub mod wave_spans;
/// Unconditional: the zone is pure arithmetic over addresses and slot indices,
/// so its invariants — the ones a mis-set boundary would violate — are provable
/// on a machine with no GPU.
pub mod weight_zone;
mod write_placement;

#[cfg(test)]
mod tests;

// Re-export public types
pub use arena_set::ArenaSet;
pub use backing::{global_arena_gpu_bytes, global_arena_memory_report, global_print_arena_table};
pub use backing::{
    is_arena_exhausted, is_device_oom, is_ground_refusal_message, is_span_full, is_tier_refusal,
    is_tier_standing_over_free, tier_refusal_shortfall, KV_DEVICE_OOM_MARKER, SPAN_FULL_MARKER,
    TIER_REFUSED_MARKER, TIER_SHORT_BY, TIER_STANDS_OVER_FREE,
};
pub use backing::{ChunkedKvBacking, DecodeGpuChunkSyncStats, DecodeSlot};
pub use chunk_ops::MIGRATION_STAGING_CAP_BYTES;
pub use chunk_ops::{BlockAllocSpec, ColdChunk};
pub use cold_keys::decode_cold_keys;
pub use cold_logits::{
    cold_key_direct_bands, cold_key_logits, cold_key_logits_into, ColdLogitScratch,
};
#[cfg(feature = "cuda")]
pub use compact::{
    compact_backings, compaction_epoch, compaction_tally, CompactionRefused, CompactionReport,
    CompactionTally, TopArena,
};
pub use compact_map::{rewrite_sealed, CompactionMap, Sweep};
pub use compact_plan::{
    fragmentation, plan_pool, ArenaSlots, ChunkMove, CompactPlan, Fragmentation, GroundLost,
};
#[cfg(feature = "cuda")]
pub use compress::{
    convert_deferred_descs, dequantize_sealed_in_place, quantize_sealed_in_place,
    quantize_sealed_in_place_deferred,
};
pub use compression_policy::{
    production_adaptive_candidates, CompressionPolicy, KvErrorThresholdFactors, LLAMA2_KV_FACTOR,
    LLAMA3_KV_FACTOR, LLAMA_KV_FACTORS, PRODUCTION_K_QREL_HIGH_THRESHOLDS,
    PRODUCTION_K_QREL_LOW_THRESHOLDS, PRODUCTION_LEVEL_TIER, PRODUCTION_V_QREL_HIGH_THRESHOLDS,
    PRODUCTION_V_QREL_LOW_THRESHOLDS, QWEN35_0_8B_KV_FACTORS, QWEN35_9B_KV_FACTORS,
    QWEN35_MOE_KV_FACTORS, QWEN36_MOE_KV_FACTORS, QWEN38_KV_FACTORS, QWEN3_8B_KV_FACTORS,
    QWEN3_MOE_KV_FACTORS, QWEN4EXP_KV_FACTORS, QWEN4EXP_Q2KO_KV_FACTORS, QWEN4_35B_KV_FACTORS,
};
pub use format_census::FormatCensus;
pub use gap::gap_take;
#[cfg(feature = "cuda")]
pub use gap::{
    gap_jobs_within, CatchUpHost, GapCatchUp, GapCycle, GapKind, GapQuantize, GapSealed,
    GapSealedResidence, GapSeq, LeaseRefusal, QuantizeHost,
};
pub use gid_pool::{ChunkGid, ChunkGidPool, ClassOccupancy, GpuArenaClassStats};
pub use gpu_chunks::ChunkPin;
pub use head_gids::HeadGids;
pub use meta_pool::MetaGid;
pub use migrate_flight::{
    clear_compaction_waiting, migrate_in_flight, try_freeze_chunk_locations,
    try_hold_chunk_locations, try_migrate_flight, HeldChunks, LocationFreeze, LocationHold,
    MigrateFlight,
};
pub use sig_capture::SigCapture;
pub use size_class::{
    all_kv_formats, class_for_format, class_for_payload, elems_per_chunk, payload_bytes,
    payload_bytes_for_tag, SizeClass, GID_STRIDE, LADDER,
};
pub use types::{ChunkMeta, CHUNK_SIZE};
pub use types::{
    DecodeTable, DetachedChunks, KvSide, LiveChunkRef, ProvSource, SealedChunk, SealedSequence,
    SigParts, WriterTail, SIG_PART_BYTES,
};
#[cfg(feature = "cuda")]
pub use warm_lift::{lift_warm_to_gpu, LiftSplit, WarmLiftRing, WarmLifted};
pub use weight_zone::{
    RetractPlan, WeightZone, WeightZoneStats, INITIAL_KV_RESERVE, MIN_ELASTIC_RESERVE,
};

// Re-export for use within submodules and tests
pub use arena::ArenaKey;
pub use arena::StoragePolicy;
pub(crate) use arena::{Arena, ArenaStorage, ArenaStorageState};
#[allow(unused_imports)]
pub(crate) use types::{BlockTableState, ChunkWindow, SequenceState};

// Import arena_table types for submodule use, and re-export
// `ArenaLocation` so callers can construct `SealedSequence` (whose
// `location` field is the coarse-grained tier tag).
pub use super::arena_table::ArenaLocation;

pub use alloc::class_promotion_count;
#[cfg(feature = "cuda")]
#[cfg(feature = "cuda")]
pub use aside::aside;
#[cfg(not(feature = "cuda"))]
pub use aside_cpu::aside;
#[cfg(feature = "cuda")]
pub use bump_arena::{
    begin_forward, begin_guest, begin_wave, close_guest_arena, cover_wave_transient,
    end_wave_transient, guest_chain, guest_domain_stats, guest_stage, open_guest_arena,
    persistence_domain_stats, plan_wave_transient, wave_domain_layout, wave_domain_stats,
    wave_is_live, BumpRange, Covering, ForwardOpen, Generation as WaveGeneration, GUEST_ARENA,
    KV_ARENA_MID_WAVE,
};
#[cfg(feature = "cuda")]
pub use guard::{expect_kv_range, expect_kv_range_in};
#[cfg(feature = "cuda")]
pub use guest_heap::{close_guest_heap, open_guest_heap, GuestHeapStats};
#[cfg(not(feature = "cuda"))]
pub use guest_stage_cpu::{guest_chain, guest_stage};
#[cfg(feature = "cuda")]
pub use region_pool::{
    claim_dense, claim_span_region, dense_bytes, empty_sweep_stats, ensure_reservation,
    forget_recent_tiers, freeze_dense, growth_reserve, held_ground_next_claim, held_ground_sites,
    held_ground_stats, held_ground_top_rank, initial_weight_bytes, kv_spare_regions,
    note_prefill_tier, provision_held_ground, quiesce_wait_ns, reclaim_empty_arenas, region_ground,
    region_stats, set_ground_broker, set_kv_free_target, set_prompts_waiting, set_weight_floor,
    set_weight_lent, settle_held_ground, span_end, span_layout, span_partition, span_partition_now,
    span_region_refusal, spare_tally, weight_capacity_bytes, weight_floor_after, GrowthReserve,
    RegionGround, RegionStats, SpanClaims, SpanLayout, SpanPartition, SpanRegion, REGION_BYTES,
};
pub use region_runs::{runs_from, RegionRun};
#[cfg(feature = "cuda")]
pub use slot_state_arena::stats as slot_state_stats;
#[cfg(feature = "cuda")]
pub use tenant_arena::slot_share_bytes;
#[cfg(feature = "cuda")]
pub use tenant_arena::{
    arena_census, arena_held_bytes, arena_regions, arena_top_rank, claim_arena_slots,
    plan_slot_moves, relocate_tensor, tenant_freeable_arenas, ArenaSlot, SlotMove, TenantArenas,
};
pub use tenant_arena::{slot_stride, SlotTenant, SLOT_ALIGN};
#[cfg(feature = "cuda")]
pub use vram_bands::{vram_bands, VramBands};
pub use wave_spans::{WAVE_ATTN_BYTES, WAVE_FFN_BYTES, WAVE_FORWARD_BYTES, WAVE_SPAN_BYTES};
// Accurate KV VRAM budget query for the scheduler's budget-aware eviction.
// Defined in both configurations — `None` when there is no CUDA device to
// budget — so the export is unconditional too.
pub use alloc::vram_budget_available;
