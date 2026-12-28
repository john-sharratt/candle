//! The pipeline a cold load's runs go through.
//!
//! Drives one [`LoadRun`] through three concurrent actors so that disk reads,
//! host-to-device transfers, and the `kv_migrate` scatter all run in parallel at
//! the granularity of a 1 MiB sub-stripe (= [`super::chunk_plan::UNIT_BYTES`]):
//!
//! - **Reader pool** (16 OS threads, each pinned to one DirectFile
//!   handle) — pulls [`ReadWork`] items off a shared queue and does a
//!   positioned direct-I/O read into the pinned scratch.
//! - **Placer** ([`cold_place`](super::cold_place)) — receives unit-completion
//!   events, decodes records whose bytes are now fully landed, claims each
//!   completed layer's blocks and resolves their device addresses, the layers
//!   side by side.
//! - **GPU dispatcher** (the calling thread, which owns the CUDA context) —
//!   receives [`UnitWork`] messages, queues a `memcpy_htod` per unit on the CUDA
//!   stream, accumulates the migrate plan, and fires one `kv_migrate` at the end.
//!
//! ## Anchoring
//!
//! A record is processed only when **the last of its units** has been read. Unit
//! completions can arrive out of order, so the placer counts down each record's
//! units to find which records just unblocked.
//!
//! ## CUDA-stream ordering
//!
//! The dispatcher queues all per-unit `memcpy_htod`s on the device's
//! main inference stream in the order it receives `UnitWork`. The
//! single `kv_migrate` at the end therefore sees all bytes in
//! staging by stream-ordering: every HtoD that the migrate sources
//! from was queued earlier on the same stream.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use candle::cuda_backend::cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use candle::cuda_backend::{Held, WrapErr};
use candle::Device;
use candle_nn::kv_cache::{kv_migrate, ChunkedKvBacking, MigrationPlan};
use crossbeam::channel::{unbounded, Receiver};

use super::chunk_plan::{SourceLog, UNIT_BYTES};
use super::cold_golden::verify_goldens;
use super::cold_load::ColdLoadStager;
use super::cold_place::{place_run, RecordMigrate};
use super::cold_source::ColdSource;
use super::load_run::{LoadRun, RunUnit};
use crate::scheduler::profile;

/// Cross-thread raw pointer to the pinned scratch's base. Bundled into
/// a `Send + Sync` wrapper because the bare `*mut u8` would block the
/// pipeline's spawn'd closures from capturing it. Safety: the pipeline
/// protocol guarantees no two threads write the same byte range
/// concurrently — readers write disjoint unit regions, the placer
/// only reads, the dispatcher only reads (and the device-side DMA is
/// queued by then).
///
/// All access to the underlying pointer goes through methods that take
/// `self` (by value) — accessing the raw `.0` field directly inside a
/// `move ||` closure triggers Rust 2021 disjoint-capture, which would
/// re-capture just the `*mut u8` field (bypassing the `Send` impl).
#[derive(Copy, Clone)]
struct PinnedPtr(*mut u8);
unsafe impl Send for PinnedPtr {}
unsafe impl Sync for PinnedPtr {}

impl PinnedPtr {
    /// Construct a `&mut [u8]` slice at `[offset, offset + length)`.
    /// Caller is responsible for non-overlapping access across threads.
    unsafe fn slice_mut<'a>(self, offset: usize, length: usize) -> &'a mut [u8] {
        std::slice::from_raw_parts_mut(self.0.add(offset), length)
    }

    /// Construct an immutable `&[u8]` slice at `[offset, offset + length)`.
    unsafe fn slice<'a>(self, offset: usize, length: usize) -> &'a [u8] {
        std::slice::from_raw_parts(self.0.add(offset), length)
    }
}

/// Where a stream's blocks go: its slot on every layer, and the chunks each layer has.
pub struct StreamSlots {
    pub slots: Vec<usize>,
    pub chunks_per_layer: usize,
}

/// Make `backing`'s device current on this thread, for one that claims in it.
///
/// A CUDA context is current per thread, and claiming a block fills its record on the
/// device: on a thread that never bound one that fails
/// `CUDA_ERROR_INVALID_CONTEXT`.
pub(super) fn bind_to_device(backing: &ChunkedKvBacking) -> candle::Result<()> {
    match backing.device() {
        Device::Cuda(d) => d
            .cuda_context()
            .bind_to_thread()
            .map_err(|e| candle::Error::Msg(format!("cold load: binding a thread: {e}"))),
        _ => Ok(()),
    }
}

/// Work item dispatched to a reader thread.
struct ReadWork {
    unit: usize,
    file_offset: u64,
    dest_offset: usize,
    length: usize,
    source: SourceLog,
}

/// Reader → placer notification carrying the unit and why it was not read, if it
/// was not.
pub(super) struct UnitDone {
    pub unit: usize,
    pub error: Option<String>,
}

/// Placer → dispatcher message: these units' bytes have landed, and the records
/// they completed layers with have their places.
pub(super) struct UnitWork {
    pub units: Vec<usize>,
    pub records: Vec<RecordMigrate>,
}

/// Per-stage wall-clock breakdown produced by [`run_pipeline`].
///
/// All times are in milliseconds, measured from the pipeline's start
/// instant. They are *not* additive: the stages overlap by design.
#[derive(Clone, Copy, Debug, Default)]
pub struct PipelineStats {
    /// Wall-clock from pipeline start to when **the last disk read
    /// finished**, captured on the reader side, so it's unaffected by
    /// the placer's latency. Reader-bound floor: this is the I/O time.
    pub reads_ms: u64,
    /// The placer's rounds: decoding, claiming and resolving.
    pub alloc_ms: u64,
    /// Time the dispatcher spent in `kv_migrate` — which calls
    /// `stream.synchronize()` internally, so this captures the
    /// runtime of any GPU op still in flight at that point (the
    /// migrate kernel itself, plus whatever HtoDs haven't finished).
    pub migrate_ms: u64,
    /// Number of 1 MiB units in the run.
    pub n_units: u32,
}

/// Run the pipelined cold-load for one [`LoadRun`]. The pinned
/// scratch (in `stager`) is filled by reader workers; the blocks
/// land in the slots `streams` names, by the run's stream indexes; the
/// kv_migrate scatter happens at the end of the pipeline.
///
/// What goes wrong with one stream is told in `faults`, at its index, and the
/// others go on; a stream with a fault already is not placed.
///
/// Returns once `kv_migrate`'s drop syncs (i.e. all GPU work for this
/// run has completed and the pinned scratch is free for reuse
/// by the next).
pub fn run_pipeline(
    source: &ColdSource,
    backings: &[ChunkedKvBacking],
    device: &Device,
    run: &LoadRun<'_>,
    stager: &mut ColdLoadStager,
    streams: &[StreamSlots],
    faults: &mut [Option<String>],
) -> candle::Result<PipelineStats> {
    if run.total_bytes == 0 {
        return Ok(PipelineStats::default());
    }
    let t_run = Instant::now();
    let layout = run.lay_out(UNIT_BYTES);

    let dev = match device {
        Device::Cuda(d) => d,
        _ => return Err(candle::Error::Msg("pipeline requires CUDA device".into())),
    };
    // Leased for the pipeline's GPU work: the staging allocation, the per-unit
    // copies and the migrate launches below.
    let stream = dev.cuda_stream();

    // Ensure pinned scratch is sized; capture its raw base pointer
    // for cross-thread reader access.
    let _ = stager.buffer_mut(run.total_bytes);
    let pinned_ptr = PinnedPtr(stager.buffer_ptr_mut());

    // One big GPU staging buffer mirroring the pinned scratch layout.
    // Per-unit memcpy_htod fills sub-ranges; the migrate plan sources
    // contiguous record ranges from staging_base + record.src_offset.
    // Held ground, given back once the run's last migrate has synchronised:
    // a run is at most the 64 MiB pinned scratch it mirrors, and taking it
    // from the pool put up to that much outside the reservation per run.
    let mut staging: Held<u8> = unsafe { Held::alloc_on(&stream, run.total_bytes)? };
    let staging_base: i64 = {
        let (p, _g) = staging.device_ptr(&stream);
        p as i64
    };

    let (work_tx, work_rx) = unbounded::<ReadWork>();
    let (done_tx, done_rx) = unbounded::<UnitDone>();
    let (dispatch_tx, dispatch_rx) = unbounded::<UnitWork>();

    // Pre-load all read work. Reader pool drains the queue.
    for (idx, u) in layout.units.iter().enumerate() {
        let _ = work_tx.send(ReadWork {
            unit: idx,
            file_offset: u.unit.file_offset,
            dest_offset: u.unit.buf_offset,
            length: u.unit.length,
            source: u.source,
        });
    }
    drop(work_tx);

    let t_total = Instant::now();
    // Shared "wall-clock time of the latest read completion across all
    // reader threads". Each reader does `fetch_max` after its read; after the
    // scope, the final value is the moment the last disk read returned. This
    // decouples the read metric from the placer's and the dispatcher's latency.
    let reads_done_at_ms = Arc::new(AtomicU64::new(0));

    let (migrate_ms, placed) = std::thread::scope(|s| {
        // ── Reader pool ────────────────────────────────────────────
        for handle_idx in 0..source.readers().min(layout.units.len()) {
            let work_rx = work_rx.clone();
            let done_tx = done_tx.clone();
            let reads_done_at_ms = Arc::clone(&reads_done_at_ms);
            s.spawn(move || {
                while let Ok(work) = work_rx.recv() {
                    // Every source in the plan gets a handle when the plan is
                    // made (`SubstratePersistence::cold_read`); a miss is a
                    // bug, but told as a read error rather than by
                    // panicking the reader thread.
                    let Some(direct) = source.direct(work.source) else {
                        let _ = done_tx.send(UnitDone {
                            unit: work.unit,
                            error: Some(format!("no open handle for {:?}", work.source)),
                        });
                        continue;
                    };
                    // SAFETY: per-unit dest regions are disjoint
                    // (units are byte ranges, not overlapping). No
                    // other thread writes to this region until
                    // UnitDone is sent. Going through `slice_mut`
                    // (rather than `pinned_ptr.0.add(...)`) keeps the
                    // closure's capture as the whole PinnedPtr.
                    let dest = unsafe { pinned_ptr.slice_mut(work.dest_offset, work.length) };
                    let result = direct.read_at_with_handle(handle_idx, work.file_offset, dest);
                    let now_ms = t_total.elapsed().as_millis() as u64;
                    reads_done_at_ms.fetch_max(now_ms, Ordering::Relaxed);
                    let _ = done_tx.send(UnitDone {
                        unit: work.unit,
                        error: result.err().map(|e| e.to_string()),
                    });
                }
            });
        }
        drop(done_tx);

        // ── Placer ─────────────────────────────────────────────────
        let layout = &layout;
        // SAFETY: pinned scratch is alive for the whole pipeline run, and the placer
        // reads a record's bytes only once every unit of it is done.
        let buf: &[u8] = unsafe { pinned_ptr.slice(0, run.total_bytes) };
        let placer = s.spawn(move || {
            place_run(
                backings,
                run,
                layout,
                buf,
                streams,
                faults,
                done_rx,
                dispatch_tx,
            )
        });

        // ── This thread: GPU dispatcher ────────────────────────────
        let dispatched = dispatcher_main(
            device,
            &stream,
            pinned_ptr,
            &layout.units,
            staging_base,
            &mut staging,
            dispatch_rx,
        );

        let placed = placer
            .join()
            .unwrap_or_else(|_| Err(candle::Error::Msg("cold load: the placer panicked".into())));
        Ok::<_, candle::Error>((dispatched?, placed?))
    })?;

    // Every record's golden, checked where its bytes now are, before the
    // staging that holds them goes back.
    let t_golden = Instant::now();
    let _mismatched = verify_goldens(device, staging_base, &placed.goldens)?;
    profile::record("cold:golden", t_golden.elapsed());

    // The staging goes back to the held ground fenced on the stream, so the
    // next holder of its range waits for this run's copies and migrate;
    // the migrate has already synchronised, so the pinned scratch the copies
    // read from is free for the next run too.
    drop(staging);

    let reads_ms = reads_done_at_ms.load(Ordering::Relaxed);
    // The run beside its stages: whether a cold load's time went to the disk, the
    // scatter, or the fixed cost of standing a run up.
    profile::record("cold:run", t_run.elapsed());
    profile::record("cold:reads", Duration::from_millis(reads_ms));
    profile::record("cold:migrate", Duration::from_millis(migrate_ms));
    Ok(PipelineStats {
        reads_ms,
        alloc_ms: placed.took.as_millis() as u64,
        migrate_ms,
        n_units: layout.units.len() as u32,
    })
}

/// Copy each unit to the staging as it lands, then scatter every placed record.
/// Returns the milliseconds the scatter took.
fn dispatcher_main(
    device: &Device,
    stream: &Arc<CudaStream>,
    pinned_ptr: PinnedPtr,
    units: &[RunUnit],
    staging_base: i64,
    staging: &mut CudaSlice<u8>,
    dispatch_rx: Receiver<UnitWork>,
) -> candle::Result<u64> {
    let mut migrate_plan = MigrationPlan::new();
    while let Ok(work) = dispatch_rx.recv() {
        for u in work.units {
            let unit = &units[u].unit;
            // SAFETY: reader has finished writing this unit's bytes
            // (UnitDone → placer → UnitWork ordering).
            let src: &[u8] = unsafe { pinned_ptr.slice(unit.buf_offset, unit.length) };
            let mut dst_view = staging.slice_mut(unit.buf_offset..unit.buf_offset + unit.length);
            stream.memcpy_htod(src, &mut dst_view).w()?;
        }
        for rec in &work.records {
            let mut cur_src = staging_base + rec.src_offset;
            for &(dst_ptr, dst_len) in &rec.dst_ptrs {
                migrate_plan.push(cur_src, dst_ptr, dst_len);
                cur_src += dst_len;
            }
        }
    }

    let t_migrate = Instant::now();
    kv_migrate(device, &migrate_plan)?;
    Ok(t_migrate.elapsed().as_millis() as u64)
}
