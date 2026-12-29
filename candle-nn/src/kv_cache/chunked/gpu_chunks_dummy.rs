//! Non-CUDA stub for [`GpuChunks`].
//!
//! Provides the same public surface as `gpu_chunks.rs` but all operations
//! are no-ops.  Selected at compile time when the `cuda` feature is absent.

use super::head_gids::HeadGids;
use super::types::{ChunkWindow, KeptRun};
use super::PinSet;
use crate::kv_cache::arena_table::ResolvedArenaInfo;

/// Everything one serialised chunk's headers dereference — the stub's form, which
/// references nothing because the stub serialises nothing. Mirrors the real
/// `gpu_chunks::ChunkPin` so the types a consumer holds do not change with the feature.
#[derive(Clone, Debug)]
pub struct ChunkPin;

/// Serialised byte-size of one `TokenSlice` entry (mirrors the real implementation).
#[allow(dead_code)]
pub(crate) fn token_slice_serialized_size(
    _n_kv_head: usize,
    _head_dim: usize,
    _n_palette: usize,
) -> usize {
    0
}

/// No-op stub for serialize_chunk_window_with_len (CUDA-only in real impl).
#[allow(dead_code)]
pub(crate) fn serialize_chunk_window_with_len(
    _chunk: &ChunkWindow,
    _n_kv_head: usize,
    _head_dim: usize,
    _rope_base: u32,
    _len: u16,
    _arena_info: &[ResolvedArenaInfo],
    _dst: &mut [u8],
) {
}

/// No-op stand-in for the real CUDA-backed slot-state cache.
#[derive(Clone)]
pub(crate) struct GpuChunks;

impl std::fmt::Debug for GpuChunks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuChunks").finish()
    }
}

impl GpuChunks {
    pub(crate) fn new() -> Self {
        Self
    }

    pub(crate) fn as_mut(&mut self) -> GpuChunksGuard<'_> {
        GpuChunksGuard { _inner: self }
    }

    pub(crate) fn raw_device_ptr(&self) -> u64 {
        0
    }

    pub(crate) fn n_chunks(&self) -> usize {
        0
    }

    /// The stub holds no entries, so there is no prefix to keep.
    pub(crate) fn mark_stale_from(&mut self, _idx: usize) {}

    pub(crate) fn stale_from(&self) -> Option<usize> {
        None
    }

    /// The stub holds no entries, so none can go stale, and pins nothing.
    pub(crate) fn mark_entry_stale(&mut self, _idx: usize, _chunk: &ChunkWindow) {}

    /// The stub holds no entries, so it keeps no runs of them.
    pub(crate) fn keep_runs(&mut self, _runs: Vec<KeptRun>) {}

    /// The stub holds no entries, so none is waiting.
    pub(crate) fn stale_entries_sorted(&self) -> Vec<usize> {
        Vec::new()
    }

    pub(crate) fn has_pending_edits(&self) -> bool {
        false
    }

    /// The stub holds no header.
    pub(crate) fn names_ground_of(&self, _idx: usize, _chunk: &ChunkWindow) -> bool {
        false
    }

    /// The stub holds no pins.
    pub(crate) fn pins_alloc(&self, _idx: usize, _gids: &HeadGids) -> bool {
        false
    }

    /// The stub holds no pins, so there is none to take.
    pub(crate) fn repin(&mut self, _idx: usize, _chunk: &ChunkWindow) -> Option<ChunkPin> {
        None
    }

    pub(crate) fn write_idx(&self) -> usize {
        0
    }

    /// The stub holds no device slot, so it never stands on ground to vacate.
    pub(crate) fn asked_to_move(&mut self) -> bool {
        false
    }

    /// Empty, because the stub serialises nothing and so references no chunks.
    /// A consumer holding this across a launch is holding nothing, which is
    /// correct: without the feature there is no launch to outlive.
    pub(crate) fn pins(&self) -> PinSet<ChunkPin> {
        PinSet::new()
    }

    /// No-op stand-in for the CUDA snapshot copy (the pinned stager itself is
    /// CUDA-only, so this path is unreachable without the feature).
    pub(crate) fn snapshot_into_generation(
        &mut self,
        _generation: &candle::quantized::pinned_staging::Generation,
        _write_idx: usize,
        _write_len: u16,
    ) -> candle::Result<u64> {
        candle::bail!("GpuChunks::snapshot_into_generation requires the cuda feature")
    }
}

pub(crate) struct GpuChunksGuard<'a> {
    _inner: &'a mut GpuChunks,
}

impl GpuChunksGuard<'_> {
    pub(crate) fn update_chunk(
        &mut self,
        _chunk_idx: usize,
        _chunk: &ChunkWindow,
        _n_kv_head: usize,
        _head_dim: usize,
        _rope_base: u32,
        _arena_info: &[ResolvedArenaInfo],
    ) -> candle::Result<()> {
        Ok(())
    }

    pub(crate) fn clear(&mut self) {}

    /// The stub holds no pins, so it hands back none.
    pub(crate) fn clear_detached(&mut self) -> PinSet<ChunkPin> {
        PinSet::new()
    }

    pub(crate) fn rebuild_decode(
        &mut self,
        _chunks: &[ChunkWindow],
        _n_kv_head: usize,
        _head_dim: usize,
        _arena_info: &[ResolvedArenaInfo],
        _write_len: u16,
        _write_idx: usize,
        _base_pos: u32,
    ) -> candle::Result<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extend_decode(
        &mut self,
        _chunks: &[ChunkWindow],
        _n_kv_head: usize,
        _head_dim: usize,
        _arena_info: &[ResolvedArenaInfo],
        _write_len: u16,
        _write_idx: usize,
        _base_pos: u32,
        _start: usize,
    ) -> candle::Result<Option<usize>> {
        Ok(None)
    }
}
