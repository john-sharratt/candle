//! Tests for where the writer boundary sits, and for what the append path does to
//! it.
//!
//! A sealed partial inside the writer region moves
//! the boundary past it, so it cannot be taken for the writer and swallow the
//! next write. An append does the same without any caller having to remember.

#[cfg(feature = "cuda")]
use super::*;

#[cfg(all(test, feature = "cuda"))]
pub(super) mod writer_region_tests {
    use super::*;

    use crate::kv_cache::arena_table::{ArenaFormatTag, N_PALETTE};

    use crate::kv_cache::chunked::gid_pool::ChunkGid;

    /// A window of `usage` tokens whose K bands are `tag` — V is F16 beside an
    /// R16 K, as a live writer's is, and `tag` otherwise.
    pub(in super::super) fn window(usage: u32, tag: ArenaFormatTag) -> ChunkWindow {
        let v = if tag == ArenaFormatTag::R16 {
            ArenaFormatTag::F16
        } else {
            tag
        };
        ChunkWindow {
            gids: HeadGids::uniform(ChunkGid::detached(0), 1),
            usage,
            lead: 0,
            offset: 0,
            k_pal: Arc::new(Vec::new()),
            v_pal: Arc::new(Vec::new()),
            k_scale: Arc::new(Vec::new()),
            v_scale: Arc::new(Vec::new()),
            k_fmt: Arc::new(vec![tag.as_u8(); N_PALETTE]),
            v_fmt: Arc::new(vec![v.as_u8(); N_PALETTE]),
            meta: None,
            sig_parts: None,
        }
    }

    pub(in super::super) fn layer(windows: Vec<ChunkWindow>, writer_start: usize) -> SequenceState {
        let mut s = SequenceState::new(None);
        for w in windows {
            s.push_chunk(w);
        }
        s.set_writer_start_idx(writer_start);
        s
    }

    /// The measured shape: a tail restored above the boundary — sealed full
    /// chunks, a sealed partial with room left in it, and the fresh writer the
    /// seal pushed. The partial is the first chunk with room, so it would be
    /// taken for the writer and swallow the next write; the boundary goes past
    /// it, and the fresh writer is the writer again.
    #[test]
    fn a_sealed_partial_in_the_writer_region_moves_the_boundary_past_it() {
        use ArenaFormatTag::*;
        let mut s = layer(
            vec![
                window(32, Q8_KS),
                window(32, Q3_0),
                window(25, Q3_0),
                window(0, R16),
            ],
            0,
        );
        assert_eq!(
            s.decode_write_chunk_idx(),
            2,
            "the sealed partial is taken for the writer"
        );
        assert!(s.seal_unwritable_writer_region());
        assert_eq!(s.writer_start_idx(), 3);
        assert_eq!(s.decode_write_chunk_idx(), 3);
    }

    /// Every path that appends to a table goes through `extend_chunks` — a
    /// restored writer tail, a view folded back into its parent — and any of
    /// them can carry a chunk a mid-turn seal quantized. The append itself
    /// keeps the boundary past it, so no caller has to remember to.
    #[test]
    fn extending_with_a_sealed_partial_moves_the_boundary_past_it() {
        use ArenaFormatTag::*;
        let mut s = layer(vec![window(32, Q8_KS)], 1);
        s.extend_chunks(vec![window(32, Q3_0), window(25, Q3_0), window(0, R16)]);
        assert_eq!(s.writer_start_idx(), 3);
        assert_eq!(s.decode_write_chunk_idx(), 3);
    }

    /// A region the stores can write keeps its boundary; a sealed chunk below
    /// the boundary is not the region's business.
    #[test]
    fn a_writable_region_keeps_its_boundary() {
        use ArenaFormatTag::*;
        let mut s = layer(vec![window(32, Q8_KS), window(32, R16), window(7, R16)], 1);
        assert!(!s.seal_unwritable_writer_region());
        assert_eq!(s.writer_start_idx(), 1);
    }
}
