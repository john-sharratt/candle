//! Bringing sealed units from the log into the warm tier without placing them
//! hot (`docs/kv_quantize_in_the_gap.md` §5).
//!
//! What a projection may choose is far more than the slot holds, and what it
//! then chooses should lift at the link's speed, not the disk's. So the
//! scheduler asks for its likely units to be warmed — the knowledge base's
//! resident sections, which a decode step may bring into the range at any
//! moment (`scheduler::kb_residency`): each one that holds only a cold copy is
//! read from the log and rebuilt in host RAM, one layer at a time, and
//! installed as the residence's warm copy. Nothing touches the device.
//!
//! Best-effort by design: a unit already warm or hot, or retired, is skipped;
//! one the log cannot read is passed over with a warning, and once `room` bytes
//! are spent the rest of the list is dropped. The caller asks again later.

use candle_nn::kv_cache::{ChunkedKvBacking, ColdChunk, SealedSequence};

use crate::persistence::content_hash::turn_stream_id;
use crate::persistence::resume::{
    recover_section_grid, recover_turn_grid, ChunkImage, TurnChunkGrid,
};
use crate::persistence::streams::{StreamDecl, StreamId, TurnDecl};
use crate::persistence::warm_asks::WarmUnit;
use crate::persistence::{PersistenceError, SubstratePersistence};
use crate::projection::Conversation;
use crate::substrate::{ResidenceIndex, Substrate};

/// What one warming pass did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Warmed {
    /// Units brought from cold into warm.
    pub units: usize,
    /// Their warm bytes.
    pub bytes: u64,
    /// Units already warm or hot, retired, not cold-backed, or another
    /// substrate's: nothing to do.
    pub skipped: usize,
    /// Units left for want of room.
    pub dropped: usize,
    /// Units the log could not give back.
    pub failed: usize,
}

/// How a cold unit's grid is read back.
enum Source {
    Turn(TurnDecl),
    Section,
}

/// What stands where a unit was asked for.
enum Found {
    /// Its cold copy alone, to be read from this stream.
    Cold(ResidenceIndex, StreamId, Source),
    /// Nothing to do.
    Skip,
    /// The log does not declare it.
    Undeclared,
}

/// Where `unit` stands in `substrate`.
///
/// A retired unit's residence is dead but keeps its cold reference, and
/// compaction sheds the chunks it names with their segment
/// (`maintenance::Shed`): reading it opens a file that is gone, and an install
/// onto a dead residence takes nothing anyway.
fn find(substrate: &Substrate, unit: WarmUnit) -> Found {
    let (residence, tier, stream) = match unit {
        WarmUnit::Turn(key) => (
            substrate.turn_residence(key.timeline, key.index),
            substrate.turn_tier_state(key.timeline, key.index),
            turn_stream_id(key.timeline.raw(), key.index.0),
        ),
        // Another substrate's section by this id is another stream's.
        WarmUnit::Section(id, stream) if substrate.section_stream(id) != Some(stream) => {
            return Found::Skip;
        }
        WarmUnit::Section(id, stream) => (
            substrate.section_residence(id),
            substrate.section_tier_state(id),
            stream,
        ),
    };
    let Some(residence) = residence else {
        return Found::Skip;
    };
    let cold_only = tier.is_some_and(|t| t.cold && !t.warm && !t.hot);
    if substrate.residence(residence).is_dead() || !cold_only {
        return Found::Skip;
    }
    // The unit's stream by its id, as the cold-to-hot load finds it: one map
    // lookup, never a walk of every stream.
    let Some(held) = substrate.stream_of(stream) else {
        return Found::Undeclared;
    };
    match (unit, &held.decl) {
        (WarmUnit::Turn(key), Some(StreamDecl::Turn(decl))) => {
            let decl = TurnDecl {
                turn_index: key.index.0,
                ..decl.clone()
            };
            Found::Cold(residence, stream, Source::Turn(decl))
        }
        (WarmUnit::Turn(_), _) => Found::Undeclared,
        (WarmUnit::Section(..), _) => Found::Cold(residence, stream, Source::Section),
    }
}

/// The chunk grid of `source`'s stream, read from the log.
fn read_grid(
    p: &mut SubstratePersistence,
    substrate: &Substrate,
    stream: StreamId,
    source: &Source,
    n_layers: usize,
) -> Result<TurnChunkGrid, PersistenceError> {
    match source {
        Source::Turn(decl) => recover_turn_grid(p, substrate, decl, n_layers),
        Source::Section => recover_section_grid(p, substrate, stream, n_layers),
    }
}

/// A chunk image as the warm rebuild reads it, borrowed.
fn cold_view(image: &ChunkImage) -> ColdChunk<'_> {
    let p = &image.payload;
    ColdChunk {
        offset: p.offset,
        token_count: image.token_count,
        k_fmt: &p.k_formats,
        v_fmt: &p.v_formats,
        k_pal: &p.k_pal,
        v_pal: &p.v_pal,
        k_scale: &p.k_scale,
        v_scale: &p.v_scale,
        kv_bytes: &p.kv_bytes,
    }
}

impl Conversation {
    /// Warm every one of `units` that holds only a cold copy, spending at most
    /// `room` warm bytes, in the order given. `backings` are the engine's
    /// per-layer backings, in layer order. See the module docs.
    pub fn warm_from_cold(
        &self,
        backings: &[ChunkedKvBacking],
        units: &[WarmUnit],
        room: u64,
    ) -> Warmed {
        let mut out = Warmed::default();
        let n_layers = backings.len();
        let mut spent = 0u64;
        for (i, &unit) in units.iter().enumerate() {
            let substrate = self.read();
            let (residence, stream, source) = match find(&substrate, unit) {
                Found::Cold(residence, stream, source) => (residence, stream, source),
                Found::Skip => {
                    out.skipped += 1;
                    continue;
                }
                Found::Undeclared => {
                    out.failed += 1;
                    continue;
                }
            };
            let need: u64 = substrate
                .stream_of(stream)
                .map_or(0, |s| s.chunks.values().map(|loc| loc.payload_len).sum());
            if spent + need > room {
                out.dropped += units.len() - i;
                break;
            }
            let grid = match self
                .persistence
                .call(|p| read_grid(p, &substrate, stream, &source, n_layers))
            {
                Ok(grid) if grid.n_layers() == n_layers && !grid.is_empty() => grid,
                Ok(_) => {
                    tracing::warn!(
                        target: "candle_conversation::persistence::tier",
                        ?unit,
                        "cold → warm: the log holds no full chunk grid for this unit"
                    );
                    out.failed += 1;
                    continue;
                }
                Err(e) => {
                    tracing::warn!(
                        target: "candle_conversation::persistence::tier",
                        ?unit,
                        "cold → warm: reading the unit from the log failed: {e}"
                    );
                    out.failed += 1;
                    continue;
                }
            };
            let warm: candle::Result<Vec<SealedSequence>> = backings
                .iter()
                .zip(grid.iter_layers())
                .map(|(backing, images)| {
                    let views: Vec<ColdChunk<'_>> = images.iter().map(cold_view).collect();
                    backing.warm_from_cold(&views)
                })
                .collect();
            let warm = match warm {
                Ok(warm) => warm,
                Err(e) => {
                    tracing::warn!(
                        target: "candle_conversation::persistence::tier",
                        ?unit,
                        "cold → warm: rebuilding the unit in host RAM failed: {e}"
                    );
                    out.failed += 1;
                    continue;
                }
            };
            let bytes: u64 = warm
                .iter()
                .flat_map(|s| s.chunks.iter())
                .map(|c| c.byte_size)
                .sum();
            substrate.install_warm(residence, warm);
            spent += bytes;
            out.units += 1;
            out.bytes += bytes;
        }
        out
    }
}
