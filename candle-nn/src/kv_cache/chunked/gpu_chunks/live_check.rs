//! Refuses to serialise a chunk whose arena is gone.
//!
//! A live gid whose arena has no entry, or a zeroed hole entry, resolves to a
//! base pointer of 0 when its record is written — an in-band value that is
//! legal for an absent palette (raw < 0) but, for a real gid, means the block
//! table outlived its arena. The kernel would dereference ~null
//! (CUDA_ERROR_ILLEGAL_ADDRESS) with nothing to say which chunk. So every entry
//! a serialisation writes is checked as it is written, and the serialisation
//! refuses and names the chunk instead.
//!
//! Checked by the serialisation rather than by a reader walking the whole table
//! after it: an entry the buffer already holds was checked when it was written,
//! and has been held pinned since, so only the entries a sync writes can carry a
//! stale gid in. A reader that re-walked every chunk of every layer whenever any
//! entry changed paid the depth of the sequence on each of them.

use super::*;

/// The first gid of `chunk` whose arena is not live in `arena_info`, as its raw
/// value and its arena index; `None` when every gid resolves.
///
/// Two failure classes, one check: a freed arena (a zeroed hole entry, or none),
/// and a chunk index past the arena's real format-specific capacity — the
/// raw-gid namespace is sized for the densest format, so an in-namespace index
/// can still address past this arena's end (a stale gid recycled across
/// formats).
pub(super) fn dangling_gid(
    chunk: &ChunkWindow,
    arena_info: &[ResolvedArenaInfo],
) -> Option<(i64, usize)> {
    chunk.gids.as_slice().iter().find_map(|gid| {
        let raw = gid.raw();
        if raw < 0 {
            return None;
        }
        let arena = gid.arena_idx();
        let live = arena_info.get(arena).is_some_and(|ai| {
            ai.chunk_byte_stride != 0 && (gid.chunk_idx() as u32) < ai.chunk_capacity
        });
        (!live).then_some((raw, arena))
    })
}

/// Refuse entry `i` when [`dangling_gid`] finds a gid of its chunk no arena
/// holds.
pub(super) fn refuse_dangling(
    i: usize,
    chunk: &ChunkWindow,
    arena_info: &[ResolvedArenaInfo],
) -> candle::Result<()> {
    match dangling_gid(chunk, arena_info) {
        None => Ok(()),
        Some((raw, arena)) => candle::bail!(
            "slot-state serialisation: chunk {i} (gid {raw}, offset {}, tokens {}) names \
             arena {arena}, which is freed — the block table lost its backing (freed with \
             live KV)",
            chunk.offset,
            chunk.usage
        ),
    }
}
