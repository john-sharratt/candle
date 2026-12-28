//! Persisted streams — turns or sections — brought from the log onto the card, however
//! many a caller wants, in one load.
//!
//! The streams' batches are packed into as few runs of the pipeline as its pinned
//! buffer allows ([`load_run`](super::load_run)), and every layer's part of the work is
//! done beside the others': a layer's backing is its own, so opening the slots, placing
//! the blocks and taking the finished sequences each go a layer a thread
//! (`candle::step_pool`).
//!
//! **A stream that cannot be loaded fails alone.** A record that does not decode, or a
//! read that fails, is its stream's; the others of the run land as if it had not been
//! among them. Only what is the device's — a copy, the scatter — fails them all.

use std::time::Instant;

use candle::{step_pool, Device, Result};
use candle_nn::kv_cache::{ChunkedKvBacking, SealedSequence};
use rayon::prelude::*;

use super::chunk_plan::ChunkedReadPlan;
use super::cold_load::{ColdLoadStager, PINNED_PREALLOC_BYTES};
use super::cold_source::ColdSource;
use super::load_run::pack_runs;
use super::pipeline::{bind_to_device, run_pipeline, StreamSlots};
use crate::scheduler::profile;

/// A stream to load: its planned read ([`SubstratePersistence::cold_read`], sized by
/// [`cold_buffer_size`]), and the chunks each layer has of it.
///
/// [`SubstratePersistence::cold_read`]: super::SubstratePersistence::cold_read
pub struct StreamLoad<'a> {
    pub plan: &'a ChunkedReadPlan,
    pub chunks_per_layer: usize,
}

/// The batch size a cold read for `stager` is planned at: its pinned buffer's actual
/// capacity, so a stream past it is cut into batches that each fit. `0` means the
/// buffer is not yet allocated: plan for the size the first `buffer_mut()` allocates.
pub fn cold_buffer_size(stager: &ColdLoadStager) -> usize {
    match stager.capacity() {
        0 => PINNED_PREALLOC_BYTES,
        cap => cap,
    }
}

/// The scratch slots a load fills, `[layer][stream]`, freed when it ends however it
/// ends.
struct Slots<'a> {
    backings: &'a [ChunkedKvBacking],
    by_layer: Vec<Vec<usize>>,
}

impl Drop for Slots<'_> {
    fn drop(&mut self) {
        for (backing, slots) in self.backings.iter().zip(&self.by_layer) {
            for &slot in slots {
                let _ = backing.free_sequence(slot);
            }
        }
    }
}

impl<'a> Slots<'a> {
    /// A slot a stream on every layer, each with room for its chunks.
    fn open(backings: &'a [ChunkedKvBacking], loads: &[StreamLoad<'_>]) -> Result<Self> {
        let mut slots = Self {
            backings,
            by_layer: vec![Vec::with_capacity(loads.len()); backings.len()],
        };
        step_pool::run(|| {
            backings
                .par_iter()
                .zip(&mut slots.by_layer)
                .try_for_each(|(backing, slots)| {
                    bind_to_device(backing)?;
                    for load in loads {
                        // Kept before it is filled, so a failure frees it.
                        let slot = backing.alloc_sequence()?;
                        slots.push(slot);
                        if load.plan.n_records > 0 {
                            backing.ensure_capacity_for_blocks(slot, load.chunks_per_layer)?;
                        }
                    }
                    Ok::<(), candle::Error>(())
                })
        })?;
        Ok(slots)
    }

    /// Stream `s`'s slot on every layer.
    fn of(&self, s: usize) -> Vec<usize> {
        self.by_layer.iter().map(|slots| slots[s]).collect()
    }

    /// What each slot holds, `[layer][stream]`.
    fn record(&self) -> Result<Vec<Vec<SealedSequence>>> {
        step_pool::run(|| {
            self.backings
                .par_iter()
                .zip(&self.by_layer)
                .map(|(backing, slots)| {
                    bind_to_device(backing)?;
                    slots.iter().map(|&s| backing.record_turn(s)).collect()
                })
                .collect()
        })
    }
}

/// Load every one of `loads` through `source`: a [`SealedSequence`] a layer for each, in
/// the order of `backings`, or why that stream was not loaded. A stream with no chunk
/// records is an empty sequence a layer.
///
/// Memory bound: the stager's pinned buffer and a staging of the same size on the card,
/// whatever is loaded. Everything here runs on the caller's threads, never the log
/// owner's.
pub fn load_streams_into_hot(
    backings: &[ChunkedKvBacking],
    device: &Device,
    source: &ColdSource,
    loads: &[StreamLoad<'_>],
    stager: &mut ColdLoadStager,
) -> Result<Vec<Result<Vec<SealedSequence>>>> {
    if loads.is_empty() {
        return Ok(Vec::new());
    }
    let t_total = Instant::now();
    let _span = profile::span("cold:load");
    let opening = profile::span("cold:open_slots");
    let slots = Slots::open(backings, loads)?;
    opening.end();
    let streams: Vec<StreamSlots> = loads
        .iter()
        .enumerate()
        .map(|(s, load)| StreamSlots {
            slots: slots.of(s),
            chunks_per_layer: load.chunks_per_layer,
        })
        .collect();

    let runs = pack_runs(
        loads.iter().enumerate().map(|(s, l)| (s, l.plan)),
        cold_buffer_size(stager),
    );
    let mut faults: Vec<Option<String>> = vec![None; loads.len()];
    let (mut reads_ms, mut alloc_ms, mut migrate_ms, mut n_units) = (0, 0, 0, 0);
    for run in &runs {
        let stats = run_pipeline(source, backings, device, run, stager, &streams, &mut faults)?;
        reads_ms += stats.reads_ms;
        alloc_ms += stats.alloc_ms;
        migrate_ms += stats.migrate_ms;
        n_units += stats.n_units;
    }

    let recording = profile::span("cold:record");
    let mut by_layer: Vec<_> = slots.record()?.into_iter().map(Vec::into_iter).collect();
    recording.end();
    let out: Vec<Result<Vec<SealedSequence>>> = faults
        .into_iter()
        .map(|fault| {
            let sealed: Vec<SealedSequence> =
                by_layer.iter_mut().filter_map(Iterator::next).collect();
            match fault {
                None => Ok(sealed),
                Some(why) => Err(candle::Error::Msg(why)),
            }
        })
        .collect();

    tracing::debug!(
        target: "candle_conversation::persistence::tier",
        streams = loads.len(),
        failed = out.iter().filter(|r| r.is_err()).count(),
        n_chunks_total = loads.iter().map(|l| l.plan.n_records).sum::<usize>(),
        bytes = loads.iter().map(|l| l.plan.total_bytes).sum::<usize>(),
        runs = runs.len(),
        n_units,
        reads_ms,
        alloc_ms,
        migrate_ms,
        total_ms = t_total.elapsed().as_millis() as u64,
        "streams loaded from the log"
    );
    Ok(out)
}
