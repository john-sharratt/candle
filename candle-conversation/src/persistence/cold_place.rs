//! The placing of a cold load's records: each decoded as its bytes land, and a layer's
//! blocks claimed in the arenas once the layer's last record has.
//!
//! **A layer is placed in one call.** Its records lie together on disk, so layers
//! complete one after another as the reads progress; placing every unit's records as
//! they landed split a layer across as many calls as units it spans, each paying the
//! arena walk, the metadata push and the record upload for a block or two.
//!
//! **And the layers are placed side by side.** Each has a backing of its own, and the
//! reads finish long before the placing does, so whatever has landed when a round begins
//! is decoded and placed over the step's threads (`candle::step_pool`): one thread at it
//! was most of what a cold load took (`load_run`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use candle::{step_pool, Result};
use candle_nn::kv_cache::{BlockAllocSpec, ChunkedKvBacking, KvFormat};
use crossbeam::channel::{Receiver, Sender};
use rayon::prelude::*;

use super::cold_golden::GoldenCheck;
use super::load_run::{LoadRun, RunLayout, RunRecord};
use super::pipeline::{bind_to_device, StreamSlots, UnitDone, UnitWork};
use super::record::{decode_record, ChunkPayload};
use crate::scheduler::profile;

/// One placed record ready for the migrate plan.
pub(super) struct RecordMigrate {
    /// Byte offset of the record's `kv_bytes` in the pinned scratch /
    /// GPU staging (same layout).
    pub src_offset: i64,
    /// Destination per-sub-band `(device_ptr, byte_len)` pairs in the
    /// freshly-allocated arena chunks.
    pub dst_ptrs: Vec<(i64, i64)>,
}

/// What a run's placing leaves: the goldens to check and the time it took.
pub(super) struct Placed {
    pub goldens: Vec<GoldenCheck>,
    pub took: Duration,
}

/// A record decoded: the block to claim for it, and where its bytes are.
struct Decoded {
    layer: usize,
    spec: BlockAllocSpec,
    golden: GoldenCheck,
}

/// A layer of one part, complete: what to place in its stream's slot.
struct Block {
    part: usize,
    specs: Vec<BlockAllocSpec>,
    src_offsets: Vec<i64>,
}

fn formats(tags: &[u8], side: char) -> Result<Vec<KvFormat>> {
    tags.iter()
        .map(|&t| {
            KvFormat::from_tag(t)
                .ok_or_else(|| candle::Error::Msg(format!("cold load: bad {side} format tag {t}")))
        })
        .collect()
}

/// `r`'s record, whose bytes in `buf` have all landed.
fn decode(buf: &[u8], r: &RunRecord<'_>, chunks_per_layer: usize) -> Result<Decoded> {
    let bytes = &buf[r.buf_offset..r.buf_offset + r.record.record_size as usize];
    // `payload` borrows from `bytes`, so the header's length is the distance
    // between them.
    let (header, payload, _total) = decode_record(bytes)
        .map_err(|e| candle::Error::Msg(format!("cold load: a record did not decode: {e}")))?;
    let header_bytes = payload.as_ptr() as usize - bytes.as_ptr() as usize;
    let (meta, kv_range) = ChunkPayload::decode_with_kv_range(payload)
        .map_err(|e| candle::Error::Msg(format!("cold load: a payload did not decode: {e}")))?;
    let chunk = r.record.chunk_idx as usize;
    Ok(Decoded {
        layer: chunk / chunks_per_layer,
        golden: GoldenCheck {
            chunk_idx: chunk as u32,
            stored: header.crc,
            src_offset: (r.buf_offset + header_bytes + kv_range.start) as i64,
            len: kv_range.len() as i64,
        },
        spec: BlockAllocSpec {
            block_idx: chunk % chunks_per_layer,
            k_formats: formats(&meta.k_formats, 'k')?,
            v_formats: formats(&meta.v_formats, 'v')?,
            k_pal: Arc::new(meta.k_pal),
            v_pal: Arc::new(meta.v_pal),
            k_scale: Arc::new(meta.k_scale),
            v_scale: Arc::new(meta.v_scale),
            offset: meta.offset,
            usage: r.record.token_count as u32,
        },
    })
}

/// Claim `block`'s chunks in `slot` of `backing`, and say where each record goes.
fn place(backing: &ChunkedKvBacking, slot: usize, block: &Block) -> Result<Vec<RecordMigrate>> {
    let (mut pool_us, mut register_us, mut push_us) = (0, 0, 0);
    let (gids, arenas) = backing.alloc_sealed_blocks_bulk(
        slot,
        &block.specs,
        &mut pool_us,
        &mut register_us,
        &mut push_us,
    )?;
    let us = Duration::from_micros;
    profile::record("cold:place:pool", us(pool_us));
    profile::record("cold:place:register", us(register_us));
    // From the gids just claimed and the arenas as they stood then: no state read, and
    // nothing to tell apart, since fresh claims are unique.
    let dst = backing.resolve_block_ptrs_from_hgids(&gids, &block.specs, &arenas)?;
    Ok(block
        .src_offsets
        .iter()
        .zip(dst)
        .map(|(&src_offset, dst_ptrs)| RecordMigrate {
            src_offset,
            dst_ptrs,
        })
        .collect())
}

/// Place `run`'s records as `done` says their bytes have landed in `buf`, handing the
/// units on through `dispatch` with what is ready to be scattered.
///
/// A record that does not decode, a unit that was not read and a layer that found no
/// room are their stream's fault: it goes in `faults`, and nothing more of that stream
/// is placed. Its blocks already placed go with its slot.
#[allow(clippy::too_many_arguments)]
pub(super) fn place_run(
    backings: &[ChunkedKvBacking],
    run: &LoadRun<'_>,
    layout: &RunLayout<'_>,
    buf: &[u8],
    streams: &[StreamSlots],
    faults: &mut [Option<String>],
    done: Receiver<UnitDone>,
    dispatch: Sender<UnitWork>,
) -> Result<Placed> {
    let n_layers = backings.len();
    let stream_of = |part: usize| run.parts[part].stream;
    let mut wait = layout.record_units.clone();
    let mut goldens = Vec::with_capacity(layout.records.len());
    let mut took = Duration::ZERO;

    // `[part][layer]`: the records still to land, and those that have.
    let mut pending = vec![vec![0usize; n_layers]; run.parts.len()];
    for r in &layout.records {
        let s = stream_of(r.part);
        let layer = r.record.chunk_idx as usize / streams[s].chunks_per_layer.max(1);
        match pending[r.part].get_mut(layer) {
            Some(n) => *n += 1,
            None => {
                faults[s].get_or_insert_with(|| {
                    format!(
                        "cold load: chunk {} is of layer {layer}, of {n_layers}",
                        r.record.chunk_idx
                    )
                });
            }
        }
    }
    let mut landed: Vec<Vec<Option<Block>>> = (0..run.parts.len())
        .map(|_| (0..n_layers).map(|_| None).collect())
        .collect();

    let mut left = layout.units.len();
    while left > 0 {
        // Everything that has landed by now goes in one round.
        let first = done
            .recv()
            .map_err(|_| candle::Error::Msg("cold load: the readers are gone".into()))?;
        let round: Vec<UnitDone> = std::iter::once(first).chain(done.try_iter()).collect();
        left -= round.len();
        let t = Instant::now();
        let mut ready: Vec<usize> = Vec::new();
        for unit in &round {
            if let Some(why) = &unit.error {
                faults[stream_of(layout.units[unit.unit].part)]
                    .get_or_insert_with(|| format!("cold load: a read failed: {why}"));
            }
            for &r in &layout.unit_records[unit.unit] {
                wait[r] -= 1;
                if wait[r] == 0 {
                    ready.push(r);
                }
            }
        }
        ready.retain(|&r| faults[stream_of(layout.records[r].part)].is_none());

        let decoding = profile::span("cold:decode");
        let decoded: Vec<Result<Decoded>> = step_pool::run(|| {
            ready
                .par_iter()
                .map(|&r| {
                    let r = &layout.records[r];
                    decode(buf, r, streams[stream_of(r.part)].chunks_per_layer)
                })
                .collect()
        });
        decoding.end();
        // `[layer]`: the blocks whose last record landed in this round.
        let mut complete: Vec<Vec<Block>> = (0..n_layers).map(|_| Vec::new()).collect();
        for (&r, decoded) in ready.iter().zip(decoded) {
            let part = layout.records[r].part;
            let d = match decoded {
                Ok(d) => d,
                Err(e) => {
                    faults[stream_of(part)].get_or_insert_with(|| e.to_string());
                    continue;
                }
            };
            let block = landed[part][d.layer].get_or_insert_with(|| Block {
                part,
                specs: Vec::with_capacity(pending[part][d.layer]),
                src_offsets: Vec::with_capacity(pending[part][d.layer]),
            });
            block.src_offsets.push(d.golden.src_offset);
            block.specs.push(d.spec);
            goldens.push(d.golden);
            pending[part][d.layer] -= 1;
            if pending[part][d.layer] == 0 {
                complete[d.layer].extend(landed[part][d.layer].take());
            }
        }

        let placing = profile::span("cold:place");
        let placed: Vec<(usize, Result<Vec<RecordMigrate>>)> = step_pool::run(|| {
            backings
                .par_iter()
                .zip(&complete)
                .enumerate()
                .flat_map_iter(|(layer, (backing, blocks))| {
                    let bound = match blocks.is_empty() {
                        true => Ok(()),
                        false => bind_to_device(backing).map_err(|e| e.to_string()),
                    };
                    blocks.iter().map(move |block| {
                        let stream = stream_of(block.part);
                        let put = bound
                            .clone()
                            .map_err(candle::Error::Msg)
                            .and_then(|()| place(backing, streams[stream].slots[layer], block));
                        (stream, put)
                    })
                })
                .collect()
        });
        placing.end();
        let mut records = Vec::new();
        for (stream, placed) in placed {
            match placed {
                Ok(placed) => records.extend(placed),
                Err(e) => {
                    faults[stream].get_or_insert_with(|| e.to_string());
                }
            }
        }
        took += t.elapsed();
        // Sent whether or not a record is ready: one that ends in a later unit has
        // bytes in these.
        let _ = dispatch.send(UnitWork {
            units: round.into_iter().map(|u| u.unit).collect(),
            records,
        });
    }
    profile::record("cold:alloc_stage", took);
    Ok(Placed { goldens, took })
}
