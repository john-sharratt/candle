//! A paged VRAM arena for the provenance gallery, keeping each turn's version-2
//! signatures resident on the GPU between reprojections.
//!
//! A turn's tokens occupy fixed-size pages, each one a slot in the device
//! reservation. An evicted or re-sealed turn releases only its own slots, and an
//! arena with nothing left in it hands its region back to the span. Residency is
//! keyed by stream, so every conversation on the card shares one arena, and each
//! turn records who holds it, so a conversation's turns can be given up when it
//! unloads. The substrate keeps the encoded signatures as the colder tier, so an
//! evicted turn is rebuilt on demand rather than kept on the card, and a machine
//! with memory to spare keeps its pages on the host too, so it goes back in one copy.
//!
//! - `accounting`: the bytes the gallery holds and can give back.
//! - `compaction`: packing pages toward the low end of the span.
//! - `evict`: giving up turns by recency and keep time.
//! - `eviction`, `keep_price`: the keep trade's rule, and its weight side's price.
//! - `held`: who holds a turn, and which tokens and groups it holds.
//! - `host_copy`: every uploaded turn's pages in pageable host memory.
//! - `index_cache`: reusing a scan's index while its turns are unchanged.
//! - `lock_score`: the phase-lock score over a pool made resident whole, the
//!   tokens its keep keeps.
//! - `reverse`, `forward`: reverse attention over the pool's signatures, and
//!   phase 3 over its turns' Q2_K K pages, both on pages staged for the launch.
//! - `staged`: pages a launch reads without the gallery holding them.
//! - `reports`: the footprint, miss and address views.
//! - `residency`: making turns resident, uploading them when needed.
//! - `resident_turn`: a turn's pages and its bookkeeping.
//! - `setup`: construction and geometry.
//! - Tests: `tests_arena`.

mod batch_ensure;
mod belief_arena;
mod dedup;
pub(crate) mod eviction;
mod forward;
mod groups;
mod held_merge;
mod held_scan;
mod holder;
mod host_copy;
mod index_entries;
mod installed_codebook;
pub(crate) mod keep_price;
mod lease;
mod lock_score;
mod page_io;
mod pages;
mod probe_rows;
mod released;
mod reverse;
mod scan;
mod scan_plan;
pub mod scan_split;
mod staged;
mod token_stats;
mod token_votes;
mod transient;
mod turn_sigs;

pub use belief_arena::BeliefArena;
pub use dedup::{Codebook, Keep, KeepMask};
pub use forward::{
    merge_partials, segments, ForwardScan, PairForward, Segment, FORWARD_QUESTION_ROWS,
    FORWARD_TEMPS, FORWARD_TEMP_VALUES, SEG_PAGES,
};
pub use groups::GroupSet;
pub use held_merge::split_rows;
pub use held_scan::{HeldScan, ScanAnswer, ScanReply};
pub use holder::{Holder, HolderKind};
pub use installed_codebook::NAMING_TOKENS;
pub use lock_score::{HeldLockTurn, LockScores, LockTurn, LOCK_LAUNCH_ROWS, LOCK_QUESTION_ROWS};
pub use pages::{page_words, pages_for, transpose_to_pages, GROUP_WORDS, PAGE_TOKENS};
pub use released::release;
pub use reverse::{ordered_float, ReverseScan, ReverseStage};
pub use scan::{PagedSegment, PagedWindow};
pub use scan_plan::ScanPlan;
pub use token_stats::TokenStats;
pub use token_votes::TokenVotes;
pub use turn_sigs::{TurnSigs, SIGN_WORDS_PER_TOKEN};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use std::result::Result as StdResult;

use arc_swap::ArcSwap;
use candle::{Device, Result};
use candle_nn::kv_cache::{
    arena_held_bytes, arena_regions, claim_arena_slots, plan_slot_moves, ArenaSlot, SlotTenant,
    SpanRegion,
};

use crate::persistence::streams::StreamId;

use super::sig_v2::SIG_LAYERS;
use dedup::Dedup;
use eviction::{index_cache_budget, index_cache_evictions, past_keep, preloads_on, Resident};
use host_copy::HostCopies;
use lease::IndexLease;

/// How long a cached scan index stays once no scan stores or reuses it — a
/// reader that stopped scanning, not one between reprojections, which come
/// every 64 decoded tokens (`docs/gallery_residency.md` §5).
const INDEX_IDLE_MS: u64 = 60_000;

/// How often a reused index records its turns' use. What reads it — the keep
/// trade's `keep_within`, hours on every card measured — does not resolve five
/// seconds, and recording it is a walk of every turn under the residency lock.
const TOUCH_EVERY_MS: u64 = 5_000;

/// Paged VRAM gallery arena. Clone-free; share via `Arc<GalleryArena>`.
///
/// **Lock order:** `residency` → the slot arenas' own lock. A page claim and a
/// `PageRun` drop take the slot arenas' lock under `residency`; nothing in the slot
/// arenas ever calls back into the gallery, so the two never deadlock.
pub struct GalleryArena {
    residency: Mutex<HashMap<StreamId, ResidentTurn>>,
    lru_clock: AtomicU64,
    /// Bumped on every residency mutation (insert / evict / drop / move) — a
    /// count of churn, reported per scan. Not what validates a cached index:
    /// that is per turn ([`ResidentTurn::run_id`]), so an upload for one
    /// conversation does not invalidate another's index.
    residency_gen: AtomicU64,
    /// Source of [`ResidentTurn::run_id`]s.
    next_run_id: AtomicU64,
    /// `T*` in nanoseconds, `u64::MAX` for none — see [`Self::set_keep_within`].
    keep_within_ns: AtomicU64,
    /// The least host cost of an upload per page byte, microseconds, as `f64`
    /// bits (`evict::fold_upload`).
    upload_us_per_byte: AtomicU64,
    /// Device bytes the cached indices may hold together
    /// ([`index_cache_budget`] of this arena's card).
    index_cache_bytes: u64,
    /// Whether this arena's card is large enough for the startup preload
    /// ([`eviction::preloads_on`]).
    preloads: bool,
    /// Per-scan indices (page_ptr / page entries / seg prefixes) keyed by segment
    /// fingerprint, reused when the same segment set is rescanned and every turn
    /// it references still holds the run it was built against — skipping the
    /// rebuild each reprojection. Keyed (not a single slot) so the several
    /// belief groups scanned per reprojection don't evict each other; an index
    /// goes when it is stale or idle past [`INDEX_IDLE_MS`], and, as a
    /// backstop, the least recently used when the cache is past
    /// [`Self::index_cache_bytes`].
    ///
    /// Validated per turn, not by a device-wide generation: with ingest sealing
    /// turns concurrently, a global generation moved on every scan, and a
    /// dialogue's 7.4M-token index was rebuilt from scratch each reprojection
    /// (1.8–2.2 s) for uploads that touched none of its turns. [`Self::changes`]
    /// only says when that check can be skipped; it never rebuilds an index.
    ///
    /// Written under this lock, which only a build or a stale index takes.
    /// Scans read [`Self::indexes`].
    index_cache: Mutex<HashMap<u64, Arc<scan::PagedIndex>>>,
    /// [`Self::index_cache`] as scans read it, without a lock, with the indices
    /// that left the cache while a scan might still hold them (`lease`).
    indexes: ArcSwap<Vec<(u64, Arc<scan::PagedIndex>)>>,
    /// Counts every change to a resident turn an index could name — evicted,
    /// dropped, moved or re-uploaded — ahead of the change. A new upload names
    /// no index's turn and does not count (`lease`).
    changes: AtomicU64,
    /// When the arena began, what [`scan::PagedIndex::touched_ms`] and
    /// [`scan::PagedIndex::used`] count from.
    born: Instant,
    /// One page of zeros: what a scan's index points a (page, group) at when
    /// the page does not hold that group — only ever a group the window's own
    /// segment weighs zero (`docs/gallery_residency.md` §4). Claimed on first
    /// need and never evicted.
    zero_page: Mutex<Option<ArenaSlot>>,
    /// The dedup overlay: the codebook and every turn's mask.
    dedup: Dedup,
    /// Every uploaded turn's pages in host memory, on a machine that keeps them.
    /// Its lock is taken under `residency`, and takes nothing.
    host: HostCopies,
    device: Device,
}

mod accounting;
mod compaction;
mod evict;
mod held;
mod index_cache;
mod reports;
mod residency;
mod resident_turn;
mod setup;
#[cfg(test)]
mod tests_arena;
#[cfg(test)]
mod tests_forward;
#[cfg(test)]
mod tests_lock_score;
#[cfg(test)]
mod tests_reverse;

pub use compaction::*;
use held::*;
pub use reports::*;
use resident_turn::*;
#[cfg(test)]
use tests_arena::*;
