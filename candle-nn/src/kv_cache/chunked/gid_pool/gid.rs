//! The typed chunk identifier that holds one reference to a piece in a pool.
//!
//! A pooled gid names a piece's permanent entry (`piece`), which counts its
//! references and says where it stands, so cloning and dropping are single atomic
//! operations with no allocation per gid, and a piece that moves has moved for
//! every gid that names it. Dropping the last reference returns the slot to its
//! pool. A detached gid carries its own count and never touches a pool, so sentinel
//! handles and test fixtures clone like any other.

use super::piece::{drop_one, piece};
use super::*;

/// What a [`ChunkGid`] names.
#[derive(Debug)]
pub(super) enum GidBacking {
    /// A piece in a real arena, by its entry.
    Pooled(u32),
    /// Sentinel or test gid no pool backs: its raw id and a count of its own. This
    /// does heap-allocate per `::detached()` call, but those calls are rare (error
    /// paths, resume codecs, test fixtures).
    Detached(i64, Arc<AtomicU16>),
}

/// Strongly-typed chunk global identifier with automatic pooling.
///
/// `Clone` takes a reference; `Drop` lets one go and recycles the slot when it was
/// the last. **Its place is read at each use**: [`Self::raw`], [`Self::arena_idx`]
/// and [`Self::chunk_idx`] answer where the piece stands now, and a compaction may
/// stand it elsewhere between two of them unless its locations are held
/// (`migrate_flight`). Two of them from one place are taken with one [`Self::raw`].
pub struct ChunkGid {
    pub(super) backing: GidBacking,
}

impl ChunkGid {
    /// The gid that holds the one reference `name` was made with.
    pub(super) fn named(name: u32) -> Self {
        Self {
            backing: GidBacking::Pooled(name),
        }
    }

    /// Create a detached Gid not backed by any live allocation pool.
    ///
    /// Used for sentinel handles (e.g. `id = -1`) in error paths,
    /// resume codecs, and tests. Detached gids carry their own
    /// per-gid refcount, so `Clone` / `strong_count` / `is_shared`
    /// still work — but `Drop` doesn't touch any production pool.
    pub fn detached(id: i64) -> Self {
        Self {
            backing: GidBacking::Detached(id, Arc::new(AtomicU16::new(1))),
        }
    }

    /// The piece's entry, the same for as long as anything holds it and wherever it
    /// stands. `None` for a detached gid.
    #[inline]
    pub(super) fn name(&self) -> Option<u32> {
        match self.backing {
            GidBacking::Pooled(name) => Some(name),
            GidBacking::Detached(..) => None,
        }
    }

    /// Whether both name one piece. Reads neither's place.
    #[inline]
    pub fn is_same_piece(&self, other: &Self) -> bool {
        match (&self.backing, &other.backing) {
            (GidBacking::Pooled(a), GidBacking::Pooled(b)) => a == b,
            (GidBacking::Detached(a, _), GidBacking::Detached(b, _)) => a == b,
            _ => false,
        }
    }

    /// The device address of the `KvHead` record this gid names, which a move of it
    /// keeps right; 0 for any other piece and for a detached gid.
    #[inline]
    pub fn record_address(&self) -> u64 {
        self.name().map_or(0, |name| piece(name).address())
    }

    /// Say the piece is a `KvHead` record that stands at `address`. `false` for a
    /// detached gid, which has no piece to keep it.
    pub(in super::super) fn set_record_address(&self, address: u64) -> bool {
        let Some(name) = self.name() else {
            return false;
        };
        piece(name).set_address(address);
        true
    }

    /// Refcount of this gid (logical, not Arc-related).
    ///
    /// Used for COW detection: a count of 1 means exclusively owned;
    /// `> 1` means shared (another `ChunkRef` / `SealedChunk` / view
    /// also holds a clone).
    pub fn strong_count(&self) -> usize {
        match &self.backing {
            GidBacking::Pooled(name) => piece(*name).refs(),
            GidBacking::Detached(_, c) => c.load(Ordering::Relaxed) as usize,
        }
    }

    /// `true` when another holder shares this gid (COW needed on write).
    pub fn is_shared(&self) -> bool {
        self.strong_count() > 1
    }

    /// `true` when this is the sole owner.
    pub fn is_unique(&self) -> bool {
        self.strong_count() == 1
    }

    /// Where the piece stands, `arena * GID_STRIDE + slot`.
    #[inline]
    pub fn raw(&self) -> i64 {
        match &self.backing {
            GidBacking::Pooled(name) => piece(*name).place(),
            GidBacking::Detached(id, _) => *id,
        }
    }

    /// `true` when this is the empty/sentinel slot (raw id == -1).
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self.backing, GidBacking::Detached(-1, _))
    }

    /// Arena index this gid's piece stands in.
    #[inline]
    pub fn arena_idx(&self) -> usize {
        self.raw() as usize / GID_STRIDE
    }

    /// Chunk offset within its arena.
    #[inline]
    pub fn chunk_idx(&self) -> usize {
        self.raw() as usize % GID_STRIDE
    }

    /// Arena routing key (format + location) this gid was allocated
    /// from. Returns `None` for detached/sentinel gids.
    pub fn route_key(&self) -> Option<ArenaKey> {
        match &self.backing {
            GidBacking::Pooled(name) => piece(*name).key(),
            GidBacking::Detached(..) => None,
        }
    }
}

impl Clone for ChunkGid {
    fn clone(&self) -> Self {
        let backing = match &self.backing {
            GidBacking::Pooled(name) => {
                piece(*name).add();
                GidBacking::Pooled(*name)
            }
            GidBacking::Detached(id, c) => {
                c.fetch_add(1, Ordering::Relaxed);
                GidBacking::Detached(*id, Arc::clone(c))
            }
        };
        Self { backing }
    }
}

impl Drop for ChunkGid {
    fn drop(&mut self) {
        match &self.backing {
            GidBacking::Pooled(name) => drop_one(*name),
            // Per-gid refcount; we never recycle into a pool, so the only
            // side-effect is the decrement itself.
            GidBacking::Detached(_, c) => {
                c.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

impl fmt::Debug for ChunkGid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChunkGid").field("id", &self.raw()).finish()
    }
}

/// The same piece, or detached gids of one raw id.
impl PartialEq for ChunkGid {
    fn eq(&self, other: &Self) -> bool {
        match (&self.backing, &other.backing) {
            (GidBacking::Pooled(a), GidBacking::Pooled(b)) => a == b,
            _ => self.raw() == other.raw(),
        }
    }
}

impl Eq for ChunkGid {}
