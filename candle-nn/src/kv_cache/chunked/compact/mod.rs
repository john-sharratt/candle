//! The compaction pass: plan, copy, follow, publish.
//!
//! Packs every GPU KV pool toward the lowest physical addresses it can reach, so
//! the arena frontier falls and the weight side gets its ground back. A gid names a
//! piece and not its place, so a piece that moves has moved for every holder at one
//! store (`docs/kv_fixed_names.md`). What holds an address is followed: the resident
//! records on the card, the live slots' decode buffers by marks. The order is fixed:
//! census, copy, records, a device-wide barrier, publish, marks, and only then are
//! emptied arenas released.
//!
//! - `clock`: the planning's share of a pass's time, and the claims'.
//! - `plan`: each pool's plan cap and the batch the claims go in.
//! - `pass`: the pass itself, from census to publish.
//! - `moves`: the slots a pass moves, from claim to publish.
//! - `copy`: the single-launch copy of moved slots, with its collision check.
//! - `follow`: the records' band addresses rewritten on the card.
//! - `whole`: mostly full arenas moved by their base address, no gid rewritten.
//! - `verify`: the post-copy byte comparison.
//! - `provision`: fresh low arenas for the frontier's pools.
//! - `readonly`: source slots declared immutable for the pass.
//! - `report`: what a pass did.
//! - `tally`: cumulative outcomes since boot.
//! - `tests_compact`: planner, extent and collision tests.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use ahash::AHashSet;
use candle::Result;

use super::arena::ArenaKey;
use super::backing::ChunkedKvBacking;
use super::compact_plan::{
    by_source_rank, census_subset, plan_pool, ArenaSlots, ChunkMove, CompactPlan,
};
use super::fresh_arenas::FreshArenas;
#[cfg(feature = "cuda")]
use super::gap::GapCycle;
#[cfg(feature = "cuda")]
use super::migrate_flight::retain_unheld;
use super::size_class::SizeClass;
#[cfg(feature = "cuda")]
use super::size_class::GID_STRIDE;
use crate::kv_cache::ArenaLocation;
use follow::SLOT_EXTENT;

mod clock;
mod copy;
mod follow;
mod moves;
mod pass;
mod plan;
mod provision;
mod readonly;
mod report;
mod tally;
#[cfg(test)]
mod tests_compact;
mod verify;
#[cfg(feature = "cuda")]
mod whole;

#[cfg(test)]
use copy::*;
pub use pass::*;
use plan::*;
#[cfg(all(feature = "cuda", feature = "tensor-assert"))]
use readonly::*;
pub use report::*;
pub use tally::*;
