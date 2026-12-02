//! The paged belief scan: it builds a small per-scan index over the resident
//! gallery arena and launches the version-2 scan kernel
//! (`docs/provenance_selection_v2.md` §9.3).
//!
//! The gallery records stay resident in the arena. A scan uploads only the
//! addressing — the page addresses for each signed layer, one entry per page and
//! segment, the segment prefixes — and the probe's int8 rows.
//!
//! - `build_index`: building the per-scan index.
//! - `index_cache`: reusing and leasing cached indices.
//! - `index_types`: the scan's types and device arrays.
//! - `launch`: launching the kernel and reading back its output.
//! - `scan_api`: the public scan entry points.
//! - `tests_index_lifecycle`: index cache lifecycle tests.
//! - `tests_scan_parity`: the scan against its CPU reference.
//! - `tests_support`: shared fixtures.
//! - `tests_votes`: vote, dedup and statistics tests.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use candle::cuda_backend::cudarc::driver::result::memcpy_dtoh_async;
use candle::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::cuda_backend::staged::segment;
use candle::cuda_backend::Held;
use candle::{CudaDevice, Device, Result};
use candle_kernels::provenance::{run_bdp_v2_scan, BdpStats};
use candle_kernels::simple::launch_error::take_pending_launch_error;
use core::ffi::c_void;

use crate::persistence::streams::StreamId;
use crate::scheduler::profile;

use super::super::sig_v2::ProbeRows;
use super::super::tally::needle_tally_segments;
use super::super::vote_law::VoteLaw;
use super::batch_ensure::Wanted;
use super::index_entries::IndexEntries;
use super::lease::ScanHold;
use super::pages::{GROUP_WORDS, PAGE_TOKENS};
use super::probe_rows::RowCache;
use super::scan_plan::ScanPlan;
use super::scan_split::{self, LaunchTiming};
use super::token_votes::widen_rows;
use super::{
    Ensured, GalleryArena, GroupSet, Holder, IndexMiss, Keep, KeepMask, TokenStats, TokenVotes,
    TurnSigs,
};

mod build_index;
mod index_cache;
mod index_types;
mod launch;
mod scan_api;
#[cfg(test)]
use launch::*;
#[cfg(test)]
mod tests_index_lifecycle;
#[cfg(test)]
mod tests_scan_parity;
#[cfg(test)]
mod tests_support;
#[cfg(test)]
mod tests_votes;

pub use index_types::*;
