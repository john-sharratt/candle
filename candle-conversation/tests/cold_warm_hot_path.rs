//! Full cold → warm → hot round-trip integration test.
//!
//! Validates the complete tier lifecycle end-to-end without involving a
//! model or inference path. Drives the real substrate, real persistence
//! redo log (on disk, in a tempdir), real `ChunkedKvBacking` arenas with
//! real `ChunkGid` allocations, and the real `PersistenceThread`.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │ phase 1 — open substrate, install a section, seed N turns hot   │
//! │ phase 2 — PersistenceThread cycles: hot → warm, warm → cold     │
//! │ phase 3 — purge hot (evict_from_hot with empty keep set)        │
//! │ phase 4 — warm → hot (elevate_to_hot, WarmLift)                 │
//! │ phase 5 — drop everything, simulating daemon shutdown           │
//! │ phase 6 — reopen substrate from the same tempdir + reload       │
//! │ phase 7 — cold → hot + warm (elevate_to_hot, ColdRecall)        │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! After every transition the test re-gathers the turn's encoded chunk
//! bytes from VRAM via [`seal_to_chunk_images`] and asserts they are
//! byte-identical to the snapshot taken right after the initial seed.
//! This catches any corruption / clipping / re-encoding drift along the
//! full hot↔warm↔cold path.
//!
//! Skipped without an available CUDA device.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use candle::cuda_backend::cudarc::driver::CudaStream;
use candle::quantized::pinned_staging::PinnedBuf;
use candle::{DType, Device, Tensor};
use candle_conversation::persistence::cold_load::ColdLoadStager;
use candle_conversation::persistence::content_hash::turn_stream_id;
use candle_conversation::persistence::elevate::{elevate_to_hot, evict_from_hot};
use candle_conversation::persistence::streams::StreamId;
use candle_conversation::persistence::thread::PersistenceThread;
use candle_conversation::persistence::transfer::seal_to_chunk_images;
use candle_conversation::persistence::warm_asks::WarmUnit;
use candle_conversation::persistence::warm_ledger::WarmLedger;
use candle_conversation::projection::{
    Conversation, GroupId, LayerId, SectionId, TimelineAllocator, TimelineId, TurnIndex, TurnKey,
};
use candle_conversation::substrate::residence::{drain_reclaimed, own_device_frees};
use candle_conversation::substrate::TierState;
use candle_conversation::turn::Role;
use candle_nn::kv_cache::{
    quantize_sealed_in_place, ChunkedKvBacking, CompressionPolicy, KvFormat, QuantFormat,
    SealedSequence, WarmLiftRing,
};
use candle_transformers::models::profile::pipeline_snapshot_and_reset;
use half::bf16;

mod common;
use common::open_conversation;

/// **One persistence pass at a time in this binary.**
///
/// The hot→warm drain is not a per-test resource. Every `PersistenceThread`
/// stages its DtoH through a `MIGRATION_STAGING_CAP_BYTES` pinned buffer and a
/// span of the persistence domain, and both are process-wide and capped — so a
/// test whose migration loses that race installs no warm copy and then asserts
/// on the tier state it did not reach. Observed exactly that way: 21 of 21 green
/// serially, two of them failing together in parallel with
/// `TierState { hot: true, warm: false }` — a fixture precondition reporting
/// contention as a broken transition.
///
/// The arena readings themselves are per-backing and safe alongside other tests
/// (see `gpu_arenas`); it is the drain that has to be exclusive.
fn persistence_serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

const N_LAYERS: usize = 2;
const N_KV_HEAD: usize = 2;
const HEAD_DIM: usize = 16;
const N_TOKENS_PER_TURN: usize = 32;
const N_TURNS: usize = 3;
const CHUNK_SIZE: usize = 32;
const ARENA_CAPACITY: usize = 256;

/// `head_dim` for the quant-blend test. Q8_0 / R16 require `head_dim`
/// to be a multiple of the 32-element block size, and with `N_PALETTE
/// = 4` sub-bands, sub_head_dim = head_dim / 4 must also be ≥ 32 for
/// the per-(h,p) quant blocks to land cleanly. 128 / 4 = 32 — exactly
/// one block per sub-band, matching the R16 unit-test pattern.
const QUANT_HEAD_DIM: usize = 128;

/// **These tests share one GPU, so they may not share it at the same time.**
///
/// Every test here seeds real turns into a real device arena and measures what
/// the tiering did with the VRAM. The arena and the persist-staging span are
/// process-wide, so two tests running concurrently spend the same budget and
/// move each other's tier state — which surfaces as
/// `transient span exhausted — 576 B at offset 67108864 exceeds the 67108864 B
/// budget` in whichever test lost the race, or as a fixture precondition
/// failing (`a turn must be hot+warm ... got hot: true, warm: false`) because
/// another test evicted underneath it.
///
/// It is a *random* failure: 21 of 21 pass under `--test-threads=1` and a
/// different two or four fail on each parallel run. That was invisible for as
/// long as an earlier failure aborted the run before this target was reached.
///
/// So a device comes with the right to use it. The guard is held for the body
/// of the test, and a poisoned lock is taken anyway — one panicking test has
/// already reported itself, and turning that into twenty more failures hides
/// which one it was.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

struct Gpu {
    device: Device,
    _turn: MutexGuard<'static, ()>,
}

impl std::ops::Deref for Gpu {
    type Target = Device;
    fn deref(&self) -> &Device {
        &self.device
    }
}

fn cuda_device_or_skip() -> Option<Gpu> {
    match Device::cuda_if_available(0) {
        Ok(device @ Device::Cuda(_)) => Some(Gpu {
            device,
            _turn: ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner),
        }),
        _ => None,
    }
}

fn make_backings(device: &Device) -> Vec<ChunkedKvBacking> {
    (0..N_LAYERS)
        .map(|_| {
            ChunkedKvBacking::new(4, N_KV_HEAD, HEAD_DIM, DType::BF16, device, ARENA_CAPACITY)
                .unwrap()
        })
        .collect()
}

fn cuda_stream(device: &Device) -> candle::cuda_backend::StreamLease {
    match device {
        Device::Cuda(d) => d.cuda_stream(),
        _ => unreachable!("test gated on a CUDA device"),
    }
}

/// Distinct deterministic byte pattern per turn; the `pattern_base`
/// shifts every value so two turns with different bases produce
/// byte-disjoint K/V grids.
fn pattern_kv(pattern_base: u32) -> Vec<bf16> {
    let total = N_KV_HEAD * N_TOKENS_PER_TURN * HEAD_DIM;
    (0..total)
        .map(|i| bf16::from_f32(((pattern_base as usize + i) as f32) * 0.001))
        .collect()
}

/// Seed one synthetic turn: allocate per-layer GPU chunks, write a
/// deterministic K/V tensor into them, record the turn into the
/// substrate. Returns the freshly-appended `TurnIndex`.
///
/// `block_end = 1` so the persisted `TurnDecl` records exactly one
/// chunk per layer — required for the cold-reload demux to round-trip
/// correctly.
fn seed_turn(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    pattern_base: u32,
) -> TurnIndex {
    let mut sealed_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
    for backing in backings {
        let slot = backing.alloc_sequence().unwrap();
        backing
            .ensure_for_offset(slot, 0, N_TOKENS_PER_TURN)
            .unwrap();
        let data = pattern_kv(pattern_base);
        let k = Tensor::from_vec(
            data,
            (1, N_KV_HEAD, N_TOKENS_PER_TURN, HEAD_DIM),
            &Device::Cpu,
        )
        .unwrap()
        .to_device(device)
        .unwrap();
        let v = k.clone();
        backing.write_contiguous(slot, 0, &k, &v).unwrap();
        backing.set_len(slot, N_TOKENS_PER_TURN);
        sealed_per_layer.push(backing.record_turn(slot).unwrap());
    }
    // Total tokens = 32, block_size = 32 ⇒ 1 chunk per layer.
    let block_end = (N_TOKENS_PER_TURN / CHUNK_SIZE) as u64;
    let idx = conv
        .record_turn(
            timeline,
            Role::User,
            candle_conversation::substrate::TurnPartWrite {
                token_count: N_TOKENS_PER_TURN,
                block_end,
                sealed_gpu: Some(Arc::new(sealed_per_layer)),
                ..Default::default()
            },
            |seqs| Ok(seqs.to_vec()),
        )
        .unwrap();
    // Persist the Tokens record as every production seal path does — the
    // startup integrity check treats a token-less turn as damage to repair.
    let ids: Vec<u32> = (0..N_TOKENS_PER_TURN as u32).collect();
    conv.persist_tokens_only(turn_stream_id(timeline.raw(), idx.0), &ids)
        .unwrap();
    idx
}

/// Seed a synthetic section (pinned-hot KV) so we can verify it
/// survives the in-process tier transitions. Sections don't have a
/// cold tier today, so they don't survive a substrate restart — the
/// test only asserts pre-restart.
fn seed_section(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    section: SectionId,
    pattern_base: u32,
) {
    let mut sealed_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
    for backing in backings {
        let slot = backing.alloc_sequence().unwrap();
        backing
            .ensure_for_offset(slot, 0, N_TOKENS_PER_TURN)
            .unwrap();
        let data = pattern_kv(pattern_base);
        let k = Tensor::from_vec(
            data,
            (1, N_KV_HEAD, N_TOKENS_PER_TURN, HEAD_DIM),
            &Device::Cpu,
        )
        .unwrap()
        .to_device(device)
        .unwrap();
        let v = k.clone();
        backing.write_contiguous(slot, 0, &k, &v).unwrap();
        backing.set_len(slot, N_TOKENS_PER_TURN);
        sealed_per_layer.push(backing.record_turn(slot).unwrap());
    }
    let tokens = Arc::new(vec![0u32; N_TOKENS_PER_TURN]);
    conv.update(|s| {
        s.set_section_full(
            section,
            StreamId::default(),
            N_TOKENS_PER_TURN,
            sealed_per_layer.clone(),
            Arc::clone(&tokens),
        )
    });
}

/// Gather a turn's hot-tier bytes per layer via the same path
/// `persist_turn_chunks` uses — `seal_to_chunk_images`. Each layer's
/// per-chunk encoded `kv_bytes` are concatenated so a single
/// `assert_eq!(left, right)` is enough to flag any drift in
/// alignment, encoding, or chunk windowing.
fn snapshot_turn_bytes(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    idx: TurnIndex,
) -> Vec<Vec<u8>> {
    let sealed = conv
        .read()
        .turn_sealed_of(timeline, idx)
        .expect("turn must be hot");
    let mut out = Vec::with_capacity(sealed.len());
    for (backing, seq) in backings.iter().zip(sealed.iter()) {
        let images = seal_to_chunk_images(backing, device, seq).unwrap();
        let mut bytes = Vec::new();
        for img in &images {
            bytes.extend_from_slice(&img.payload.kv_bytes);
        }
        out.push(bytes);
    }
    out
}

fn snapshot_section_bytes(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    section: SectionId,
) -> Vec<Vec<u8>> {
    let sealed = conv
        .read()
        .section_sealed_of(section)
        .expect("section must be hot");
    let mut out = Vec::with_capacity(sealed.len());
    for (backing, seq) in backings.iter().zip(sealed.iter()) {
        let images = seal_to_chunk_images(backing, device, seq).unwrap();
        let mut bytes = Vec::new();
        for img in &images {
            bytes.extend_from_slice(&img.payload.kv_bytes);
        }
        out.push(bytes);
    }
    out
}

fn turn_state(conv: &Conversation, key: TurnKey) -> TierState {
    conv.read()
        .turn_tier_state(key.timeline, key.index)
        .expect("turn must be tracked")
}

/// Give a reloaded turn its warm copy the way a running daemon does: a turn
/// with a cold copy never takes one from hot (`pending_warm` skips it — the log
/// already holds those bytes), so it is warmed from the log on request
/// (`Conversation::warm_from_cold`) while it holds the cold copy alone.
/// The next elevate then reads warm.
fn warm_from_cold(conv: &Conversation, backings: &[ChunkedKvBacking], key: TurnKey) {
    assert_eq!(
        turn_state(conv, key),
        TierState {
            hot: false,
            warm: false,
            cold: true,
        },
        "{key:?} is warmed from the log while it holds only its cold copy"
    );
    let warmed = conv.warm_from_cold(backings, &[WarmUnit::Turn(key)], u64::MAX);
    assert_eq!(warmed.units, 1, "{key:?} warmed from the log: {warmed:?}");
}

/// Quantize the seeded turn the way the scheduler's gap does
/// (`Scheduler::quantize_a_native_residence`): the residence pending its warm
/// copy that still holds native chunks, each layer quantized under `policy` and
/// swapped in over the hot copy it was read from. The persistence pass only
/// copies, and leaves a turn the gap still owes as it stands.
fn gap_quantize(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    policy: &CompressionPolicy,
) {
    let (residence, hot, _) = conv
        .read()
        .native_pending_warm()
        .expect("the seeded turn, still native");
    let stream = cuda_stream(device);
    let mut pinned: Option<PinnedBuf> = None;
    let quantized: Vec<SealedSequence> = backings
        .iter()
        .zip(hot.iter())
        .map(|(backing, seq)| {
            quantize_sealed_in_place(backing, &[seq], policy, device, &stream, &mut pinned)
                .expect("gap quantize")
                .pop()
                .expect("one sequence in, one out")
        })
        .collect();
    stream.synchronize().expect("the quantize lands");
    assert!(
        conv.read()
            .install_gap_quantized(residence, &hot, quantized),
        "the quantized copy is swapped in over the hot copy it read"
    );
    assert!(
        conv.read().native_pending_warm().is_none(),
        "nothing native is left for the gap"
    );
}

fn section_state(conv: &Conversation, section: SectionId) -> TierState {
    conv.read()
        .section_tier_state(section)
        .expect("section must be tracked")
}

#[test]
fn full_cold_warm_hot_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    // ── Phase 1: open persistence on disk, seed section + turns ──────────
    //
    // The Conversation owns a real SubstratePersistence pointed at the
    // tempdir; the redo log lives there for the duration. Backings are
    // real GPU arenas, the turns' chunks are real ChunkGids.
    let layer_id = LayerId::from_raw(1).unwrap();
    let group_id = GroupId::from_raw(1).unwrap();
    let timeline = TimelineAllocator::new().next();
    let section = SectionId::new(42);

    // Per-turn pattern bases, chosen so each turn's bytes are disjoint
    // and a stale read from any one would surface as a hard mismatch.
    let pattern_bases: Vec<u32> = (0..N_TURNS)
        .map(|i| 1000 + (i as u32) * 1_000_000)
        .collect();
    let section_pattern_base: u32 = 7_777_777;

    let (snapshots, section_snapshot, turn_keys) = {
        let conv = open_conversation(&dir);
        let backings = make_backings(&device);

        conv.register_timeline(timeline, layer_id, group_id);

        // Pinned section — its hot residence must survive every
        // pre-restart tier transition.
        seed_section(&conv, &backings, &device, section, section_pattern_base);

        // N_TURNS synthetic turns, each with distinct K/V patterns.
        let turn_keys: Vec<TurnKey> = pattern_bases
            .iter()
            .map(|&base| {
                let idx = seed_turn(&conv, &backings, &device, timeline, base);
                TurnKey::new(timeline, idx)
            })
            .collect();

        // Snapshot all hot bytes BEFORE any tier transition — this is
        // the canonical reference for every later byte check.
        let snapshots: Vec<(TurnKey, Vec<Vec<u8>>)> = turn_keys
            .iter()
            .map(|&k| {
                (
                    k,
                    snapshot_turn_bytes(&conv, &backings, &device, k.timeline, k.index),
                )
            })
            .collect();
        let section_snapshot = snapshot_section_bytes(&conv, &backings, &device, section);

        // Sanity: snapshots are non-trivially sized and per-turn
        // patterns are actually distinct (otherwise the byte equality
        // checks below could pass via coincidence).
        for (_, layers) in &snapshots {
            assert_eq!(layers.len(), N_LAYERS, "snapshot has all layers");
            for layer_bytes in layers {
                assert!(!layer_bytes.is_empty(), "snapshot layer is non-empty");
            }
        }
        for i in 0..snapshots.len() {
            for j in (i + 1)..snapshots.len() {
                assert_ne!(
                    snapshots[i].1, snapshots[j].1,
                    "distinct pattern_base → distinct bytes"
                );
            }
        }

        // ── Phase 2: persistence cycle ──────────────────────────────────
        //
        // Spawn the PersistenceThread, then shutdown to force exactly
        // one full drain pass (run_pass → final commit → exit). After
        // this returns, every turn should be hot + warm + cold.
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        // Post-persist: the persistence thread uses
        // `install_warm_and_hot`, so each turn ends up hot+warm+cold.
        // Hot stays populated with the (possibly-quantized) GPU
        // SealedSequences; warm holds the format-preserving CPU copy.
        for &key in &turn_keys {
            let st = turn_state(&conv, key);
            assert!(
                st.hot && st.warm && st.cold,
                "post-persist {key:?} should be hot+warm+cold (hot stays via \
                 install_warm_and_hot), got {st:?}"
            );
        }
        // Section: still hot (pinned). Warm/cold not applicable.
        let sec = section_state(&conv, section);
        assert!(sec.hot, "section stays pinned hot through persistence");
        assert_eq!(
            snapshot_section_bytes(&conv, &backings, &device, section),
            section_snapshot,
            "section bytes unchanged by persistence cycle"
        );

        // ── Phase 3: explicit hot purge drops the now-redundant hot ─────
        //
        // Under install_warm_and_hot, persist leaves hot populated. An
        // explicit evict_from_hot is the way the scheduler/working-set
        // policy releases VRAM when a residence isn't in the active
        // projection.
        let purged = evict_from_hot(&conv, &[], &[]);
        assert_eq!(
            purged.count, N_TURNS,
            "explicit purge should drop all N_TURNS hot residences"
        );
        for &key in &turn_keys {
            let st = turn_state(&conv, key);
            assert!(
                !st.hot && st.warm && st.cold,
                "post-purge {key:?} should be cold-marker (warm+cold only), got {st:?}"
            );
        }
        let sec = section_state(&conv, section);
        assert!(sec.hot, "section unaffected by hot purge");

        // ── Phase 4: warm → hot ─────────────────────────────────────────
        //
        // elevate_to_hot routes each turn through the WarmLift leg: one warm
        // lift for every layer, through the pinned ring on the device's main
        // stream. Single substrate write lock to install.
        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        let report = elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &turn_keys,
        )
        .unwrap();
        assert_eq!(report.warm_to_hot, N_TURNS, "all turns took the warm path");
        assert_eq!(report.cold_to_hot, 0, "no cold work — warm was present");
        assert_eq!(report.missing, 0);
        assert_eq!(report.failed, 0);

        // Bytes must round-trip byte-identical across the warm→hot leg.
        for (key, original) in &snapshots {
            let st = turn_state(&conv, *key);
            assert!(
                st.hot && st.warm && st.cold,
                "post warm→hot {key:?} should be hot+warm+cold, got {st:?}"
            );
            let now = snapshot_turn_bytes(&conv, &backings, &device, key.timeline, key.index);
            assert_eq!(&now, original, "warm→hot leg corrupted bytes for {key:?}");
        }
        // Section bytes also still intact.
        assert_eq!(
            snapshot_section_bytes(&conv, &backings, &device, section),
            section_snapshot,
            "section bytes unchanged after warm→hot of turns"
        );

        // Hand snapshots out of the phase scope so they survive the
        // upcoming drop of `conv` + `backings`.
        (snapshots, section_snapshot, turn_keys)
    };
    // ── Phase 5: simulate daemon shutdown ────────────────────────────────
    //
    // `conv` + `backings` are out of scope; the substrate + persistence +
    // GPU arenas all drop. Files in `dir` are flushed by shutdown (the
    // PersistenceThread::shutdown above ran the final commit). Nothing
    // in-process holds substrate state.
    let _ = section_snapshot; // sections don't survive restart (no cold tier today).

    // ── Phase 6: reopen on the same tempdir, reload from log ─────────────
    let conv = open_conversation(&dir);
    let backings = make_backings(&device);

    // Re-register the same timeline so the reloader can attach turns to it.
    // (`reconstruct_from_log` calls register_timeline internally for each
    //  recovered TurnDecl, but doing it up-front is idempotent and matches
    //  how the daemon's startup path sets up timelines.)
    conv.register_timeline(timeline, layer_id, group_id);

    let restored = conv.reconstruct_from_log(N_LAYERS, None).unwrap();
    assert_eq!(
        restored, N_TURNS,
        "all persisted turns recovered from the redo log"
    );

    // Each restored turn must land cold-marker: cold = Some, hot/warm = None.
    for &key in &turn_keys {
        let st = turn_state(&conv, key);
        assert!(
            !st.hot && !st.warm && st.cold,
            "post-reload {key:?} should be cold-only, got {st:?}"
        );
    }

    // ── Phase 7: cold → hot ──────────────────────────────────────────────
    //
    // elevate_to_hot routes each turn through the ColdRecall leg:
    // recover_turn_chunks pulls the grid out of the redo log and load_to_hot
    // scatters it into fresh VRAM arenas. The recall lands hot only — the
    // cold record stays the turn's host copy, so no warm copy is made.
    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &turn_keys,
    )
    .unwrap();
    assert_eq!(report.cold_to_hot, N_TURNS, "all turns took the cold path");
    assert_eq!(report.warm_to_hot, 0, "warm was empty post-reload");
    assert_eq!(report.missing, 0);
    assert_eq!(report.failed, 0);

    // Final corruption check: bytes survived the full disk round-trip.
    for (key, original) in &snapshots {
        let st = turn_state(&conv, *key);
        assert!(
            st.hot && !st.warm && st.cold,
            "post cold→hot {key:?} should be hot+cold (a recall makes no warm copy), got {st:?}"
        );
        let now = snapshot_turn_bytes(&conv, &backings, &device, key.timeline, key.index);
        assert_eq!(
            &now, original,
            "cold→hot leg corrupted bytes for {key:?} — the full round-trip is broken"
        );
    }
}

/// **Cold → warm on request, then warm → hot, byte for byte.**
///
/// Turns reloaded cold-only are warmed from the log without touching the
/// device (`Conversation::warm_from_cold`, what
/// `PersistenceTrigger::warm` runs at the next pass): each lands
/// warm + cold and not hot. Asked again they are skipped; asked with no room
/// they are dropped. The warm copies then lift to hot through the warm path,
/// and the bytes equal those the turns were sealed with.
#[test]
fn cold_to_warm_on_request_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let layer_id = LayerId::from_raw(1).unwrap();
    let group_id = GroupId::from_raw(1).unwrap();
    let timeline = TimelineAllocator::new().next();
    let pattern_bases: Vec<u32> = (0..N_TURNS)
        .map(|i| 3000 + (i as u32) * 1_000_000)
        .collect();

    let (snapshots, turn_keys) = {
        let conv = open_conversation(&dir);
        let backings = make_backings(&device);
        conv.register_timeline(timeline, layer_id, group_id);
        let turn_keys: Vec<TurnKey> = pattern_bases
            .iter()
            .map(|&base| {
                TurnKey::new(
                    timeline,
                    seed_turn(&conv, &backings, &device, timeline, base),
                )
            })
            .collect();
        let snapshots: Vec<(TurnKey, Vec<Vec<u8>>)> = turn_keys
            .iter()
            .map(|&k| {
                (
                    k,
                    snapshot_turn_bytes(&conv, &backings, &device, k.timeline, k.index),
                )
            })
            .collect();
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();
        (snapshots, turn_keys)
    };

    let conv = open_conversation(&dir);
    let backings = make_backings(&device);
    conv.register_timeline(timeline, layer_id, group_id);
    assert_eq!(conv.reconstruct_from_log(N_LAYERS, None).unwrap(), N_TURNS);
    for &key in &turn_keys {
        let st = turn_state(&conv, key);
        assert!(
            !st.hot && !st.warm && st.cold,
            "reloaded {key:?} cold-only, got {st:?}"
        );
    }

    // No room: every turn is dropped, none touched.
    let units: Vec<WarmUnit> = turn_keys.iter().map(|&k| WarmUnit::Turn(k)).collect();
    let none = conv.warm_from_cold(&backings, &units, 0);
    assert_eq!((none.units, none.dropped), (0, N_TURNS));
    for &key in &turn_keys {
        assert!(!turn_state(&conv, key).warm, "nothing warmed without room");
    }

    let warmed = conv.warm_from_cold(&backings, &units, u64::MAX);
    assert_eq!(
        warmed.units, N_TURNS,
        "every cold-only turn warmed: {warmed:?}"
    );
    assert_eq!((warmed.failed, warmed.dropped, warmed.skipped), (0, 0, 0));
    assert!(warmed.bytes > 0);
    for &key in &turn_keys {
        let st = turn_state(&conv, key);
        assert!(
            !st.hot && st.warm && st.cold,
            "{key:?} warm + cold, not hot, got {st:?}"
        );
    }

    let again = conv.warm_from_cold(&backings, &units, u64::MAX);
    assert_eq!(
        (again.units, again.skipped),
        (0, N_TURNS),
        "a warm turn is skipped"
    );

    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &turn_keys,
    )
    .unwrap();
    assert_eq!(report.warm_to_hot, N_TURNS, "the lift took the warm path");
    assert_eq!(report.cold_to_hot, 0);
    for (key, original) in &snapshots {
        let now = snapshot_turn_bytes(&conv, &backings, &device, key.timeline, key.index);
        assert_eq!(&now, original, "cold → warm → hot changed {key:?}'s bytes");
    }
}

/// **A retired turn is never read back from the log.**
///
/// Retention kills a turn's residence but leaves its cold reference, and
/// compaction sheds the chunks that reference names together with their
/// segment, so a read of it opens a file that is gone. The warming pass skips
/// the retired turn — not read, not failed — and warms the rest.
#[test]
fn cold_to_warm_skips_a_retired_turn() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let layer_id = LayerId::from_raw(1).unwrap();
    let group_id = GroupId::from_raw(1).unwrap();
    let timeline = TimelineAllocator::new().next();

    let turn_keys = {
        let conv = open_conversation(&dir);
        let backings = make_backings(&device);
        conv.register_timeline(timeline, layer_id, group_id);
        let turn_keys: Vec<TurnKey> = (0..N_TURNS)
            .map(|i| {
                let base = 7000 + (i as u32) * 1_000_000;
                TurnKey::new(
                    timeline,
                    seed_turn(&conv, &backings, &device, timeline, base),
                )
            })
            .collect();
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();
        turn_keys
    };

    let conv = open_conversation(&dir);
    let backings = make_backings(&device);
    conv.register_timeline(timeline, layer_id, group_id);
    assert_eq!(conv.reconstruct_from_log(N_LAYERS, None).unwrap(), N_TURNS);
    let retired = turn_keys[0];
    conv.tombstone_turn(retired.timeline, retired.index.0)
        .unwrap();
    assert!(
        turn_state(&conv, retired).cold,
        "the retired turn keeps its cold reference"
    );

    let units: Vec<WarmUnit> = turn_keys.iter().map(|&k| WarmUnit::Turn(k)).collect();
    let warmed = conv.warm_from_cold(&backings, &units, u64::MAX);
    assert_eq!(
        (warmed.units, warmed.skipped, warmed.failed, warmed.dropped),
        (N_TURNS - 1, 1, 0, 0),
        "the retired turn skipped, the rest warmed: {warmed:?}"
    );
    assert!(!turn_state(&conv, retired).warm, "nothing warmed onto it");
}

// ════════════════════════════════════════════════════════════════════════════
// Quant blend round-trip
// ════════════════════════════════════════════════════════════════════════════

/// Compress a freshly-sealed sequence into `format`, in place.
///
/// This is the production quantize path with the format forced, and it is now
/// the *only* way to change what a chunk's bands are: a slot move is
/// byte-verbatim (an arena is a run of untyped byte slots), so there is no
/// way to re-point a GID into an arena of the target format. Going through the real kernel also makes these fixtures exercise
/// the path production takes.
fn compress_sealed_to(
    backing: &ChunkedKvBacking,
    sealed: SealedSequence,
    format: KvFormat,
    device: &Device,
) -> SealedSequence {
    let KvFormat::Quantized(qf) = format else {
        // A float target is what the backing already produced.
        return sealed;
    };
    let policy = CompressionPolicy {
        override_k_quant: Some(qf),
        override_v_quant: Some(qf),
        ..CompressionPolicy::default()
    };
    let Device::Cuda(cuda) = device else {
        panic!("compress_sealed_to requires a CUDA device");
    };
    let stream = cuda.cuda_context().new_stream().unwrap();
    let mut pinned = None;
    candle_nn::kv_cache::quantize_sealed_in_place(
        backing,
        &[&sealed],
        &policy,
        device,
        &stream,
        &mut pinned,
    )
    .expect("forced quantize must succeed")
    .pop()
    .expect("one sequence in, one out")
}

fn make_backings_f16(device: &Device, head_dim: usize) -> Vec<ChunkedKvBacking> {
    make_backings_in_format(device, head_dim, None)
}

/// Backings whose sealed chunks land in `format`, or F16 when `None`.
///
/// The seeding helpers used to write F16 and then re-point every GID into an
/// arena of the target format. That is no longer expressible, and was never
/// quite honest: a slot move is byte-verbatim and does not convert
/// (an arena is a run of untyped byte slots). Configuring the backing produces
/// chunks genuinely tagged with the target format, which is what the cold-load
/// round-trip is actually about.
fn make_backings_in_format(
    device: &Device,
    head_dim: usize,
    format: Option<KvFormat>,
) -> Vec<ChunkedKvBacking> {
    let f = format.unwrap_or(KvFormat::Float(DType::F16));
    (0..N_LAYERS)
        .map(|_| {
            ChunkedKvBacking::new_with_format(4, N_KV_HEAD, head_dim, f, f, device, ARENA_CAPACITY)
                .unwrap()
        })
        .collect()
}

/// Seed a turn, optionally compressing it into `target_format` through the
/// production quantize path.
fn seed_turn_with_format(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    head_dim: usize,
    n_tokens: usize,
    pattern_base: u32,
    target_format: Option<KvFormat>,
) -> TurnIndex {
    use half::f16;

    let mut sealed_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
    for backing in backings {
        let slot = backing.alloc_sequence().unwrap();
        backing.ensure_for_offset(slot, 0, n_tokens).unwrap();
        let total = N_KV_HEAD * n_tokens * head_dim;
        // F16 (not BF16) to make F16→R16 migration sound — R16's
        // storage element is F16 and the migrate path expects matching
        // source dtype.
        let data: Vec<f16> = (0..total)
            .map(|i| f16::from_f32(((pattern_base as usize + i) as f32) * 0.0001))
            .collect();
        let k = Tensor::from_vec(data, (1, N_KV_HEAD, n_tokens, head_dim), &Device::Cpu)
            .unwrap()
            .to_device(device)
            .unwrap();
        let v = k.clone();
        backing.write_contiguous(slot, 0, &k, &v).unwrap();
        backing.set_len(slot, n_tokens);
        let mut sealed = backing.record_turn(slot).unwrap();
        if let Some(target) = target_format {
            sealed = compress_sealed_to(backing, sealed, target, device);
        }
        sealed_per_layer.push(sealed);
    }
    let block_end = (n_tokens / CHUNK_SIZE) as u64;
    let idx = conv
        .record_turn(
            timeline,
            Role::User,
            candle_conversation::substrate::TurnPartWrite {
                token_count: n_tokens,
                block_end,
                sealed_gpu: Some(Arc::new(sealed_per_layer)),
                ..Default::default()
            },
            |seqs| Ok(seqs.to_vec()),
        )
        .unwrap();
    // Tokens record — production seals always persist it; the startup
    // integrity check treats a token-less turn as damage to repair.
    let ids: Vec<u32> = (0..n_tokens as u32).collect();
    conv.persist_tokens_only(turn_stream_id(timeline.raw(), idx.0), &ids)
        .unwrap();
    idx
}

/// Same as the BF16 byte-snapshot helper, but parameterised on the
/// device so the quant-blend test can re-gather post each transition.
fn snapshot_bytes_at(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    idx: TurnIndex,
) -> Vec<Vec<u8>> {
    let sealed = conv
        .read()
        .turn_sealed_of(timeline, idx)
        .expect("turn must be hot");
    let mut out = Vec::with_capacity(sealed.len());
    for (backing, seq) in backings.iter().zip(sealed.iter()) {
        let images = seal_to_chunk_images(backing, device, seq).unwrap();
        let mut bytes = Vec::new();
        for img in &images {
            bytes.extend_from_slice(&img.payload.kv_bytes);
        }
        out.push(bytes);
    }
    out
}

/// Quant-blend through the **warm tier** (hot→warm→hot leg only).
///
/// Three turns share a single conversation, each in a different KV
/// format: native F16, R16 (raw F16 in quantized arena layout), and
/// Q8_0 (block-quantized). The test seeds → persistence cycle → purge
/// hot → elevate warm→hot, and asserts byte-identical bytes at every
/// step. All three formats round-trip cleanly through warm.
///
/// The post-restart cold→hot leg for Quantized formats is covered
/// separately by [`quant_blend_cold_round_trip`] (currently
/// `#[ignore]`d — see that test's doc for the open production bug).
#[test]
fn quant_blend_warm_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(2).unwrap();
    let group_id = GroupId::from_raw(2).unwrap();
    let timeline = TimelineAllocator::new().next();

    // Per-turn formats: a mix that exercises the three storage paths
    // simultaneously.
    let formats: &[(u32, Option<KvFormat>, &str)] = &[
        (10_001, None, "F16 native"),
        (
            30_003,
            Some(KvFormat::Quantized(QuantFormat::Q8_0)),
            "Q8_0 quant",
        ),
        (
            20_002,
            Some(KvFormat::Quantized(QuantFormat::R16)),
            "R16 raw",
        ),
    ];

    {
        let conv = open_conversation(&dir);
        let backings = make_backings_f16(&device, QUANT_HEAD_DIM);

        conv.register_timeline(timeline, layer_id, group_id);

        // Seed each turn in its target format. After this loop the
        // substrate has three turns in mixed formats, all hot.
        let turn_keys: Vec<TurnKey> = formats
            .iter()
            .map(|&(base, target, label)| {
                let idx = seed_turn_with_format(
                    &conv,
                    &backings,
                    &device,
                    timeline,
                    QUANT_HEAD_DIM,
                    N_TOKENS_PER_TURN,
                    base,
                    target,
                );
                eprintln!("seeded {label} turn at {idx:?}");
                TurnKey::new(timeline, idx)
            })
            .collect();

        // Snapshot the *post-migration* bytes — those are what every
        // later transition must preserve.
        let snapshots: Vec<(TurnKey, Vec<Vec<u8>>)> = turn_keys
            .iter()
            .map(|&k| {
                (
                    k,
                    snapshot_bytes_at(&conv, &backings, &device, k.timeline, k.index),
                )
            })
            .collect();

        // Cross-turn disjointness — different format AND different
        // pattern_base, so the encoded bytes must differ.
        for i in 0..snapshots.len() {
            for j in (i + 1)..snapshots.len() {
                assert_ne!(
                    snapshots[i].1, snapshots[j].1,
                    "format/pattern blend should produce disjoint encoded bytes"
                );
            }
        }

        // Persistence cycle → all three tiers populated.
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        for &key in &turn_keys {
            let st = turn_state(&conv, key);
            assert!(
                st.hot && st.warm && st.cold,
                "quant-blend persist {key:?} should be hot+warm+cold post install_warm_and_hot, got {st:?}"
            );
        }

        // Explicit eviction drops hot for the warm→hot elevate test below.
        let purged = evict_from_hot(&conv, &[], &[]);
        assert_eq!(purged.count, formats.len(), "all hot residences evicted");

        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        let report = elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &turn_keys,
        )
        .unwrap();
        assert_eq!(report.warm_to_hot, formats.len());

        // Warm → hot must preserve every format's bytes exactly.
        for (key, original) in &snapshots {
            let now = snapshot_bytes_at(&conv, &backings, &device, key.timeline, key.index);
            assert_eq!(
                &now, original,
                "warm→hot drifted bytes for mixed-format {key:?}"
            );
        }

        let _ = (snapshots, turn_keys);
    }
}

/// Parameterised single-format cold round-trip. Validates that every
/// covered KV format round-trips byte-identical through the full
/// hot→warm→cold + restart + cold→hot pipeline. Pins the fix for the
/// `arena_byte_size` under-reporting bug per-format, so a regression
/// surfaces with a specific format name rather than getting buried
/// inside the blend test.
fn single_format_cold_round_trip(label: &str, target_format: Option<KvFormat>) {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let layer_id = LayerId::from_raw(20 + label.len() as u32).unwrap();
    let group_id = GroupId::from_raw(20 + label.len() as u32).unwrap();
    let timeline = TimelineAllocator::new().next();

    let snapshot = {
        let conv = open_conversation(&dir);
        let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
        conv.register_timeline(timeline, layer_id, group_id);
        let idx = seed_turn_with_format(
            &conv,
            &backings,
            &device,
            timeline,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            424_242,
            target_format,
        );
        let snap = snapshot_bytes_at(&conv, &backings, &device, timeline, idx);
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();
        snap
    };

    let conv = open_conversation(&dir);
    let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
    conv.register_timeline(timeline, layer_id, group_id);
    conv.reconstruct_from_log(N_LAYERS, None).unwrap();

    let key = TurnKey::new(timeline, TurnIndex(0));
    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[key],
    )
    .unwrap();
    assert_eq!(
        report.cold_to_hot, 1,
        "{label}: cold→hot promotion missed turn"
    );

    let restored = snapshot_bytes_at(&conv, &backings, &device, timeline, TurnIndex(0));
    assert_eq!(
        restored, snapshot,
        "{label}: cold→hot round-trip dropped or corrupted bytes — \
         the under-reported byte_size regression is back"
    );
    // Every per-sub-band slot's stride contributed: the gather blob
    // for QUANT_HEAD_DIM=128, n_kv_head=2 has 16 sub-bands per chunk.
    // We don't pin a specific length here (formats differ) but we
    // can assert it's substantially larger than a single sub-band's
    // stride — catches a future regression that quietly reverts the
    // arena_byte_size dedup.
    for layer_bytes in &restored {
        assert!(
            layer_bytes.len() >= 1088 * 2,
            "{label}: post-cold-load layer bytes ({}) suspiciously small \
             — likely arena_byte_size dedup regressed",
            layer_bytes.len()
        );
    }
}

#[test]
fn cold_round_trip_f16_native() {
    single_format_cold_round_trip("F16 native", None);
}

#[test]
fn cold_round_trip_r16() {
    single_format_cold_round_trip("R16", Some(KvFormat::Quantized(QuantFormat::R16)));
}

#[test]
fn cold_round_trip_q8_0() {
    single_format_cold_round_trip("Q8_0", Some(KvFormat::Quantized(QuantFormat::Q8_0)));
}

#[test]
fn cold_round_trip_q4_0() {
    single_format_cold_round_trip("Q4_0", Some(KvFormat::Quantized(QuantFormat::Q4_0)));
}

/// **Regression for the cold-marker filter bug.** A turn that lives
/// only in the cold tier (post-restart, before any elevation has
/// run) must still resolve as "tracked" via the substrate's
/// `turn_tier_state` accessor. The SubmitTurn handler uses this to
/// decide whether to include the turn in the projection's elevate +
/// inject list. Filtering on `turn_sealed_of` instead (the pre-fix
/// behaviour) would silently drop every resumed-from-disk turn
/// because `hot` is `None` until elevation lands — so the model
/// never sees prior turns of a resumed conversation.
#[test]
fn cold_marker_turn_passes_existence_check() {
    use candle_conversation::substrate::TierState;
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let layer_id = LayerId::from_raw(40).unwrap();
    let group_id = GroupId::from_raw(40).unwrap();
    let timeline = TimelineAllocator::new().next();

    // Seed + persist + drop.
    {
        let conv = open_conversation(&dir);
        let backings = make_backings(&device);
        conv.register_timeline(timeline, layer_id, group_id);
        let _ = seed_turn(&conv, &backings, &device, timeline, 999_999);
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();
    }

    // Reopen + reload. Turn is now cold-marker only.
    let conv = open_conversation(&dir);
    let backings = make_backings(&device);
    conv.register_timeline(timeline, layer_id, group_id);
    conv.reconstruct_from_log(N_LAYERS, None).unwrap();

    let key = TurnKey::new(timeline, TurnIndex(0));

    // The exact two accessors the projection-result filter uses,
    // each tested against a cold-marker turn:
    //
    // `turn_sealed_of` — the BUGGY filter — returns None because hot
    //                    is None. Filtering here would drop the turn.
    assert!(
        conv.read().turn_sealed_of(timeline, key.index).is_none(),
        "cold-marker turn has no hot bytes by definition"
    );
    // `turn_tier_state` — the FIXED filter — returns Some because
    //                     the turn is tracked (cold tier populated).
    let state = conv.read().turn_tier_state(timeline, key.index);
    assert_eq!(
        state,
        Some(TierState {
            hot: false,
            warm: false,
            cold: true,
        }),
        "cold-marker turn must be tracked (cold tier present) so the \
         projection filter can decide to elevate it"
    );

    // Now run the elevate path the SubmitTurn handler runs after the
    // filter — proves the cold-marker turn actually does land hot
    // when the filter lets it through.
    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[key],
    )
    .unwrap();
    assert_eq!(report.cold_to_hot, 1);
    assert_eq!(report.missing, 0);

    // A cold recall lands hot only: the cold record is the turn's host copy,
    // so no warm copy is made for it.
    let post = conv.read().turn_tier_state(timeline, key.index).unwrap();
    assert_eq!(
        post,
        TierState {
            hot: true,
            warm: false,
            cold: true,
        },
        "post-elevate the turn is hot and still cold"
    );
}

/// Focused diagnostic — round-trip a single Q8_0 chunk through the
/// cold tier and dump byte sizes at every step. Used during the
/// debugging of [`quant_blend_cold_round_trip`]; left in as a
/// regression for the cold→hot Quantized scatter path.
#[test]
fn cold_load_q8_single_chunk_diagnostic() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let layer_id = LayerId::from_raw(9).unwrap();
    let group_id = GroupId::from_raw(9).unwrap();
    let timeline = TimelineAllocator::new().next();

    let snapshot = {
        let conv = open_conversation(&dir);
        let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
        conv.register_timeline(timeline, layer_id, group_id);

        let idx = seed_turn_with_format(
            &conv,
            &backings,
            &device,
            timeline,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            123_456,
            Some(KvFormat::Quantized(QuantFormat::Q8_0)),
        );
        let key = TurnKey::new(timeline, idx);

        let snap = snapshot_bytes_at(&conv, &backings, &device, timeline, idx);
        eprintln!(
            "seed-time snapshot: layer 0 has {} bytes, first 16 = {:?}",
            snap[0].len(),
            &snap[0][..16.min(snap[0].len())]
        );
        let nonzero = snap[0].iter().filter(|b| **b != 0).count();
        eprintln!(
            "seed-time layer 0 nonzero bytes: {nonzero}/{}",
            snap[0].len()
        );

        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        // install_warm_and_hot keeps hot populated alongside warm.
        // The cold-load roundtrip below validates byte-identity from
        // disk; this assertion just confirms all three tiers are live.
        let st = turn_state(&conv, key);
        assert!(
            st.hot && st.warm && st.cold,
            "post-persist {key:?} should be hot+warm+cold (install_warm_and_hot), got {st:?}"
        );
        let _ = key;
        snap
    };

    // Reopen + reload + cold→hot.
    let conv = open_conversation(&dir);
    let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
    conv.register_timeline(timeline, layer_id, group_id);
    let restored = conv.reconstruct_from_log(N_LAYERS, None).unwrap();
    assert_eq!(restored, 1);

    // Inspect the recovered chunk grid before elevation runs.
    let recovered = conv
        .recover_turn_chunks(timeline, TurnIndex(0), N_LAYERS)
        .unwrap()
        .expect("Some");
    let layer0_kv_bytes_len: usize = recovered
        .layer(0)
        .iter()
        .map(|c| c.payload.kv_bytes.len())
        .sum();
    eprintln!(
        "recovered layer 0 has {} chunks, total kv_bytes = {}",
        recovered.layer(0).len(),
        layer0_kv_bytes_len
    );
    if let Some(first_chunk) = recovered.layer(0).first() {
        eprintln!(
            "recovered chunk 0 kv_bytes len = {}, first 16 = {:?}",
            first_chunk.payload.kv_bytes.len(),
            &first_chunk.payload.kv_bytes[..16.min(first_chunk.payload.kv_bytes.len())]
        );
    }

    let key = TurnKey::new(timeline, TurnIndex(0));
    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[key],
    )
    .unwrap();
    assert_eq!(report.cold_to_hot, 1, "{report:?}");
    assert_eq!(report.failed, 0);

    let post_cold = snapshot_bytes_at(&conv, &backings, &device, timeline, TurnIndex(0));
    eprintln!(
        "post cold→hot snapshot: layer 0 has {} bytes, first 16 = {:?}",
        post_cold[0].len(),
        &post_cold[0][..16.min(post_cold[0].len())]
    );
    let nonzero = post_cold[0].iter().filter(|b| **b != 0).count();
    eprintln!(
        "post cold→hot layer 0 nonzero bytes: {nonzero}/{}",
        post_cold[0].len()
    );

    assert_eq!(
        post_cold, snapshot,
        "cold→hot must preserve Q8 bytes byte-identical"
    );
}

/// Quant-blend through the **cold tier** (full hot→warm→cold + restart
/// + cold→hot leg).
///
/// Seeds three turns in distinct KV formats (F16 native, R16, Q8_0),
/// persists them through the redo log, drops the conversation, then
/// reopens from disk and elevates cold→hot. Every format must
/// round-trip byte-identical: same chunk count, same byte payload at
/// every sub-band slot, same total chunk bytes.
///
/// This is the regression for the `HeadGids::arena_byte_size`
/// dedup-by-arena-idx-only bug: under-reported `byte_size` caused
/// `seal_to_chunk_images` to silently drop 15/16 of each chunk's
/// sub-band bytes on the persistence gather, and the cold-load
/// scatter delivered correct bytes only to sub-band 0. Production
/// daemon symptom: resumed conversations losing context turn-by-turn
/// as the projection cycled prior turns through the cold path.
#[test]
fn quant_blend_cold_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(5).unwrap();
    let group_id = GroupId::from_raw(5).unwrap();
    let timeline = TimelineAllocator::new().next();

    let formats: &[(u32, Option<KvFormat>, &str)] = &[
        (10_001, None, "F16 native"),
        (
            30_003,
            Some(KvFormat::Quantized(QuantFormat::Q8_0)),
            "Q8_0 quant",
        ),
        (
            20_002,
            Some(KvFormat::Quantized(QuantFormat::R16)),
            "R16 raw",
        ),
    ];

    let (snapshots, turn_keys) = {
        let conv = open_conversation(&dir);
        let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
        conv.register_timeline(timeline, layer_id, group_id);

        let turn_keys: Vec<TurnKey> = formats
            .iter()
            .map(|&(base, target, _)| {
                let idx = seed_turn_with_format(
                    &conv,
                    &backings,
                    &device,
                    timeline,
                    QUANT_HEAD_DIM,
                    N_TOKENS_PER_TURN,
                    base,
                    target,
                );
                TurnKey::new(timeline, idx)
            })
            .collect();

        let snapshots: Vec<(TurnKey, Vec<Vec<u8>>)> = turn_keys
            .iter()
            .map(|&k| {
                (
                    k,
                    snapshot_bytes_at(&conv, &backings, &device, k.timeline, k.index),
                )
            })
            .collect();

        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        (snapshots, turn_keys)
    };

    // Reopen, reload from cold, elevate cold→hot+warm, byte-compare.
    let conv = open_conversation(&dir);
    let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
    conv.register_timeline(timeline, layer_id, group_id);

    let restored = conv.reconstruct_from_log(N_LAYERS, None).unwrap();
    assert_eq!(restored, formats.len(), "all mixed-format turns recovered");

    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &turn_keys,
    )
    .unwrap();
    assert_eq!(
        report.cold_to_hot,
        formats.len(),
        "all turns took cold path"
    );
    assert_eq!(report.failed, 0);
    assert_eq!(report.missing, 0);

    for (key, original) in &snapshots {
        let now = snapshot_bytes_at(&conv, &backings, &device, key.timeline, key.index);
        assert_eq!(
            &now, original,
            "cold→hot drifted bytes for mixed-format {key:?} — \
             per-(h,p) format preservation broken across log round-trip"
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Edge cases
// ════════════════════════════════════════════════════════════════════════════

/// Edge cases the happy-path test doesn't exercise:
/// - elevating a **missing** turn key (one that doesn't exist) reports
///   `missing` and doesn't poison the batch.
/// - **idempotent re-elevate**: an already-hot residence routes through
///   `already_hot` and does no work.
/// - **partial selection**: only some turns elevated; non-selected
///   residences stay in whatever tier they were.
/// - **keep-set evict**: `evict_from_hot` with a non-empty keep set
///   drops only the unkept turns; kept turns stay hot.
#[test]
fn elevate_edge_cases() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(3).unwrap();
    let group_id = GroupId::from_raw(3).unwrap();
    let timeline = TimelineAllocator::new().next();

    let conv = open_conversation(&dir);
    let backings = make_backings(&device);
    conv.register_timeline(timeline, layer_id, group_id);

    // Seed 3 turns, run one persistence cycle, then evict to warm-only.
    let keys: Vec<TurnKey> = (0..3)
        .map(|i| {
            let idx = seed_turn(
                &conv,
                &backings,
                &device,
                timeline,
                50_000 + i as u32 * 7_777,
            );
            TurnKey::new(timeline, idx)
        })
        .collect();
    let snapshots: Vec<Vec<Vec<u8>>> = keys
        .iter()
        .map(|k| snapshot_turn_bytes(&conv, &backings, &device, k.timeline, k.index))
        .collect();

    let persist = PersistenceThread::spawn(
        conv.clone(),
        Arc::new(backings.clone()),
        device.clone(),
        None,
        WarmLedger::new().join(),
    );
    persist.shutdown();
    // With install_warm_and_hot, hot stays populated after persist.
    // Explicitly evict to set up the warm→hot promotion scenario the
    // following cases exercise.
    let purged = evict_from_hot(&conv, &[], &[]);
    assert_eq!(purged.count, 3, "explicit purge drops all 3 hot residences");

    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();

    // ── Case 1: missing key + valid keys mixed ───────────────────────────
    let bogus = TurnKey::new(TimelineId::from_raw(999).unwrap(), TurnIndex(42));
    let mixed_keys = vec![keys[0], bogus, keys[1]];
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &mixed_keys,
    )
    .unwrap();
    assert_eq!(report.warm_to_hot, 2, "two valid keys promoted");
    assert_eq!(report.missing, 1, "bogus key counted as missing");
    assert_eq!(report.failed, 0);
    // Bytes for the two promoted turns survived the warm→hot leg.
    let now0 = snapshot_turn_bytes(&conv, &backings, &device, keys[0].timeline, keys[0].index);
    let now1 = snapshot_turn_bytes(&conv, &backings, &device, keys[1].timeline, keys[1].index);
    assert_eq!(now0, snapshots[0], "promoted key 0 bytes intact");
    assert_eq!(now1, snapshots[1], "promoted key 1 bytes intact");
    // Non-selected key 2 stays in warm-only.
    let st2 = turn_state(&conv, keys[2]);
    assert!(
        !st2.hot && st2.warm && st2.cold,
        "non-selected key stays warm-only, got {st2:?}"
    );

    // ── Case 2: idempotent re-elevate ────────────────────────────────────
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[keys[0], keys[1]],
    )
    .unwrap();
    assert_eq!(report.already_hot, 2, "both already hot from previous pass");
    assert_eq!(report.warm_to_hot, 0);
    assert_eq!(report.cold_to_hot, 0);
    assert_eq!(report.failed, 0);

    // ── Case 3: keep-set evict ───────────────────────────────────────────
    //
    // Drop hot for everyone EXCEPT keys[0]. evict_from_hot's keep set
    // protects the listed residences.
    let evicted = evict_from_hot(&conv, &[], &[keys[0]]);
    assert_eq!(
        evicted.count, 1,
        "only key 1 evicted (key 0 kept, key 2 was already warm-only)"
    );
    assert!(turn_state(&conv, keys[0]).hot, "keep-set protected key 0");
    assert!(
        !turn_state(&conv, keys[1]).hot,
        "key 1 evicted to warm-only"
    );
    assert!(!turn_state(&conv, keys[2]).hot, "key 2 still warm-only");

    // ── Case 4: partial elevate after keep-set evict ─────────────────────
    //
    // Re-elevate just keys[2]; keys[1] stays warm-only and keys[0]
    // stays hot (already there). Verifies the elevate path doesn't
    // touch keys outside its input set.
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[keys[2]],
    )
    .unwrap();
    assert_eq!(report.warm_to_hot, 1, "only keys[2] elevated");
    assert_eq!(report.already_hot, 0);
    assert!(turn_state(&conv, keys[0]).hot, "key 0 untouched, still hot");
    assert!(
        !turn_state(&conv, keys[1]).hot,
        "key 1 not in input set, stays warm-only"
    );
    assert!(turn_state(&conv, keys[2]).hot, "key 2 just promoted");

    // Final byte integrity check across all three.
    for (k, original) in keys.iter().zip(snapshots.iter()) {
        if turn_state(&conv, *k).hot {
            let now = snapshot_turn_bytes(&conv, &backings, &device, k.timeline, k.index);
            assert_eq!(
                &now, original,
                "post edge-case dance, hot bytes for {k:?} drifted"
            );
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Multi-chunk turn (more than one chunk per layer)
// ════════════════════════════════════════════════════════════════════════════

/// Validates the round-trip on a turn that spans **multiple chunks**
/// per layer (2 chunks of 32 tokens each = 64 tokens). Exercises the
/// `chunks_per_layer > 1` path in the persistence demux + cold-tier
/// `StoredSequence` reconstruction.
#[test]
fn multi_chunk_turn_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let n_tokens = 2 * CHUNK_SIZE; // two chunks per layer
    let chunks_per_layer = n_tokens / CHUNK_SIZE;
    assert_eq!(chunks_per_layer, 2);

    let layer_id = LayerId::from_raw(4).unwrap();
    let group_id = GroupId::from_raw(4).unwrap();
    let timeline = TimelineAllocator::new().next();

    let (snapshot, key) = {
        let conv = open_conversation(&dir);
        let backings = make_backings(&device);
        conv.register_timeline(timeline, layer_id, group_id);

        // Seed one turn with 2 chunks per layer. Use the parameterised
        // seed helper so the block-range math is right.
        let idx = seed_turn_with_format(
            &conv, &backings, &device, timeline, HEAD_DIM, n_tokens, 123_456, None,
        );
        let key = TurnKey::new(timeline, idx);

        // Per-layer snapshot must have two chunks' worth of encoded
        // bytes concatenated.
        let snapshot = snapshot_turn_bytes(&conv, &backings, &device, timeline, idx);
        for layer_bytes in &snapshot {
            assert!(
                !layer_bytes.is_empty(),
                "multi-chunk layer should have bytes"
            );
        }

        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        let st = turn_state(&conv, key);
        assert!(st.hot && st.warm && st.cold);

        let purged = evict_from_hot(&conv, &[], &[]);
        assert_eq!(purged.count, 1, "explicit purge drops post-persist hot");

        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        let report = elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &[key],
        )
        .unwrap();
        assert_eq!(report.warm_to_hot, 1);

        let now = snapshot_turn_bytes(&conv, &backings, &device, timeline, idx);
        assert_eq!(now, snapshot, "warm→hot drift on multi-chunk turn");

        (snapshot, key)
    };

    // Restart + cold→hot+warm with a multi-chunk turn.
    let conv = open_conversation(&dir);
    let backings = make_backings(&device);
    conv.register_timeline(timeline, layer_id, group_id);
    let restored = conv.reconstruct_from_log(N_LAYERS, None).unwrap();
    assert_eq!(restored, 1);

    let st = turn_state(&conv, key);
    assert!(!st.hot && !st.warm && st.cold);

    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[key],
    )
    .unwrap();
    assert_eq!(report.cold_to_hot, 1, "multi-chunk turn took cold path");

    let now = snapshot_turn_bytes(&conv, &backings, &device, key.timeline, key.index);
    assert_eq!(
        now, snapshot,
        "multi-chunk cold→hot drift — demux of {chunks_per_layer} chunks/layer broken"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// Archive lifecycle: ConvState records survive a restart
// ════════════════════════════════════════════════════════════════════════════

/// End-to-end archive lifecycle through the real persistence layer.
/// Seeds a turn, sets the conversation's `archived` flag, drops the
/// in-RAM substrate, reopens from the same tempdir, runs the reload,
/// and asserts the archive state survived. Then unarchives and
/// verifies that survives a second restart too.
///
/// Pins the contract that the daemon's `POST /v1/conversations/
/// {id}/archive` and `/unarchive` endpoints rely on — without this
/// the X button would set the in-RAM flag and the next refresh
/// (which goes through the reload) would forget it.
#[test]
fn archive_state_survives_restart() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(50).unwrap();
    let group_id = GroupId::from_raw(50).unwrap();
    let timeline = TimelineAllocator::new().next();

    // ── Phase 1: seed a turn + persist + mark archived ─────────────────
    {
        let conv = open_conversation(&dir);
        let backings = make_backings(&device);
        conv.register_timeline(timeline, layer_id, group_id);
        let _ = seed_turn(&conv, &backings, &device, timeline, 100_001);

        // Drive the persistence thread once so the turn's records
        // are durable before we test reload.
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        // Initially the conversation is not archived.
        assert!(!conv.is_conversation_archived(timeline));

        // Archive it — writes a ConvState record + updates in-RAM.
        // The write goes through `append_record` which only stages
        // bytes; we need to commit before the conv drops or the
        // reload will not see it. (Production has the persistence
        // thread's tick + per-turn-seal trigger to take care of this
        // routinely — here we drive it explicitly.)
        conv.set_conversation_archived(timeline, true).unwrap();
        // A branch rides the same record, and the archive after it must not
        // lose it: each record carries the whole state.
        conv.set_conversation_branches(
            timeline,
            &[("candle".to_string(), "zen/work".to_string())].into(),
        );
        conv.commit_persistence().unwrap();
        assert!(conv.is_conversation_archived(timeline));
    }

    // ── Phase 2: reopen, reload, archive state survives ────────────────
    {
        let conv = open_conversation(&dir);
        conv.register_timeline(timeline, layer_id, group_id);
        conv.reconstruct_from_log(N_LAYERS, None).unwrap();
        assert!(
            conv.is_conversation_archived(timeline),
            "archived flag must survive the restart-reload"
        );
        let branch_of = |conv: &Conversation| {
            conv.conversation_state(timeline)
                .and_then(|s| s.branches.get("candle").cloned())
        };
        assert_eq!(branch_of(&conv).as_deref(), Some("zen/work"));

        // Unarchive — last-writer-wins on the next reload.
        conv.set_conversation_archived(timeline, false).unwrap();
        conv.commit_persistence().unwrap();
        assert!(!conv.is_conversation_archived(timeline));
    }

    // ── Phase 3: second restart — unarchive survives ──────────────────
    {
        let conv = open_conversation(&dir);
        conv.register_timeline(timeline, layer_id, group_id);
        conv.reconstruct_from_log(N_LAYERS, None).unwrap();
        assert!(
            !conv.is_conversation_archived(timeline),
            "unarchive must also survive — last-writer-wins on ConvState"
        );
        assert_eq!(
            conv.conversation_state(timeline)
                .and_then(|s| s.branches.get("candle").cloned())
                .as_deref(),
            Some("zen/work"),
            "the unarchive record carried the branch forward"
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Quantize-on-evict — hot → warm → cold pipeline driven by a CompressionPolicy
// ════════════════════════════════════════════════════════════════════════════
//
// These tests mirror the `quant_blend_*` / `single_format_*` patterns
// above but exercise the policy-driven path: hot is seeded as F16, the
// gap quantizes it per-(head, palette) under a `CompressionPolicy`
// (`gap_quantize`), the `PersistenceThread` copies the quantized form,
// and the warm/cold tiers end up holding the compressed bytes. A turn
// still native under a policy is the gap's, and the pass leaves it hot. Identity-checks are at the
// post-persist boundary (the redo log must faithfully roundtrip the
// quantized form), not against the original F16 source — quantization
// is lossy by definition.

fn make_backings_adaptive(
    device: &Device,
    head_dim: usize,
    policy: &CompressionPolicy,
) -> Vec<ChunkedKvBacking> {
    (0..N_LAYERS)
        .map(|_| {
            ChunkedKvBacking::new_with_format_adaptive(
                4,
                N_KV_HEAD,
                head_dim,
                KvFormat::Float(DType::F16),
                KvFormat::Float(DType::F16),
                device,
                ARENA_CAPACITY,
                Some(*policy),
            )
            .unwrap()
        })
        .collect()
}

/// Quantize-on-evict: hot → warm with `Some(policy)` should yield a
/// turn that is hot+warm+cold like the no-policy path, but the warm
/// chunks come back smaller because the per-(h, p) selection picked
/// a quantized format for each sub-band rather than carrying full
/// F16 through.
#[test]
fn quantize_on_evict_full_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(70).unwrap();
    let group_id = GroupId::from_raw(70).unwrap();
    let timeline = TimelineAllocator::new().next();
    let policy = CompressionPolicy::new(5);

    let conv = open_conversation(&dir);
    let backings = make_backings_adaptive(&device, QUANT_HEAD_DIM, &policy);
    conv.register_timeline(timeline, layer_id, group_id);

    let idx = seed_turn_with_format(
        &conv,
        &backings,
        &device,
        timeline,
        QUANT_HEAD_DIM,
        N_TOKENS_PER_TURN,
        500_001,
        None, // leave the seed in F16 so the policy can quantize it
    );
    let key = TurnKey::new(timeline, idx);

    // A pass before the gap leaves the native turn as it stands.
    let persist = PersistenceThread::spawn(
        conv.clone(),
        Arc::new(backings.clone()),
        device.clone(),
        Some(policy),
        WarmLedger::new().join(),
    );
    persist.shutdown();
    let st = turn_state(&conv, key);
    assert!(
        st.hot && !st.warm && !st.cold,
        "a turn the gap still owes is left hot alone, got {st:?}"
    );

    // The gap quantizes it; the next pass copies the quantized form.
    gap_quantize(&conv, &backings, &device, &policy);
    let persist = PersistenceThread::spawn(
        conv.clone(),
        Arc::new(backings.clone()),
        device.clone(),
        Some(policy),
        WarmLedger::new().join(),
    );
    persist.shutdown();

    // Post-persist: hot+warm+cold, the hot copy kept by `install_warm_and_hot`.
    let st = turn_state(&conv, key);
    assert!(
        st.hot && st.warm && st.cold,
        "quantize-on-evict {key:?} should land hot+warm+cold (install_warm_and_hot), got {st:?}"
    );
}

/// The post-eviction warm bytes must be strictly smaller than what
/// the format-preserving migration would have produced for the same
/// hot source. Runs the same seed pattern twice — once with a
/// CompressionPolicy, once without — and compares the resulting
/// cold-log record sizes (the redo log captures whatever the warm
/// tier carries, so it's a faithful proxy for warm byte count).
#[test]
fn quantize_on_evict_actually_compresses() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let timeline = TimelineAllocator::new().next();
    let layer_id = LayerId::from_raw(71).unwrap();
    let group_id = GroupId::from_raw(71).unwrap();
    let policy = CompressionPolicy::new(5);

    // Helper closure — runs one full seed+persist cycle and returns
    // the on-disk Chunk record byte total (sum of all Chunk record
    // `record_size`s across both layers).
    let run_cycle = |policy_opt: Option<CompressionPolicy>| -> u64 {
        let tmpdir = tempfile::tempdir().unwrap();
        let dir = tmpdir.path().to_path_buf();
        let conv = open_conversation(&dir);
        let backings = match policy_opt {
            Some(ref p) => make_backings_adaptive(&device, QUANT_HEAD_DIM, p),
            None => make_backings_f16(&device, QUANT_HEAD_DIM),
        };
        conv.register_timeline(timeline, layer_id, group_id);
        let _ = seed_turn_with_format(
            &conv,
            &backings,
            &device,
            timeline,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            600_011,
            None,
        );
        if let Some(policy) = &policy_opt {
            gap_quantize(&conv, &backings, &device, policy);
        }
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            policy_opt,
            WarmLedger::new().join(),
        );
        persist.shutdown();
        let view = conv.read();
        view.all_streams()
            .flat_map(|(_, s)| s.chunks.values())
            .map(|loc| loc.record_size)
            .sum::<u64>()
    };

    let f16_bytes = run_cycle(None);
    let quant_bytes = run_cycle(Some(policy));
    // Both cycles reached the log: a pass that wrote nothing would make any
    // ratio below look like compression.
    assert!(f16_bytes > 0, "the F16 cycle wrote no chunk records");
    assert!(
        quant_bytes > 0,
        "the quantized cycle wrote no chunk records"
    );
    assert!(
        quant_bytes < f16_bytes,
        "quantize-on-evict must produce strictly fewer chunk-record \
         bytes than the format-preserving path: quantized={quant_bytes}, \
         f16={f16_bytes}"
    );
    // At C5 we expect substantial compression — at least 30% smaller.
    // This is a soft floor; if the selection regresses to F16
    // fallback for every block the ratio collapses to ~1.0 and the
    // test loudly fails.
    assert!(
        (quant_bytes as f64) < 0.7 * (f16_bytes as f64),
        "quantize-on-evict compression ratio is suspiciously low: \
         quantized={quant_bytes}, f16={f16_bytes} ({:.2}× of F16)",
        quant_bytes as f64 / f16_bytes as f64,
    );
}

/// Full restart round-trip with quantize-on-evict. Seeds F16,
/// persists with a policy, drops everything, reopens substrate,
/// reloads from the redo log, and elevates the cold-marker turn
/// back to hot. The chunks must come back hot (cold-load
/// succeeded) — and crucially, the redo log file must be the same
/// size pre- and post-reload (no records appended during the
/// reload itself).
#[test]
fn quantize_on_evict_cold_reload_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let layer_id = LayerId::from_raw(72).unwrap();
    let group_id = GroupId::from_raw(72).unwrap();
    let timeline = TimelineAllocator::new().next();
    let policy = CompressionPolicy::new(5);
    let log_path = dir
        .join(candle_conversation::persistence::SUBSTRATE_DIR)
        .join("seg-0000000001.log");

    // ── Phase 1: seed + persist (quantize on evict) ─────────────────
    {
        let conv = open_conversation(&dir);
        let backings = make_backings_adaptive(&device, QUANT_HEAD_DIM, &policy);
        conv.register_timeline(timeline, layer_id, group_id);
        let _ = seed_turn_with_format(
            &conv,
            &backings,
            &device,
            timeline,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            700_007,
            None,
        );
        gap_quantize(&conv, &backings, &device, &policy);
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            Some(policy),
            WarmLedger::new().join(),
        );
        persist.shutdown();
    }

    let log_len_before = std::fs::metadata(&log_path).unwrap().len();

    // ── Phase 2: drop everything, reopen, reload, then elevate ──────
    let conv = open_conversation(&dir);
    let backings = make_backings_adaptive(&device, QUANT_HEAD_DIM, &policy);
    conv.register_timeline(timeline, layer_id, group_id);
    conv.reconstruct_from_log(N_LAYERS, None).unwrap();

    // Pre-elevate: cold-marker only.
    let key = TurnKey::new(timeline, TurnIndex(0));
    let pre_elevate = turn_state(&conv, key);
    assert_eq!(
        pre_elevate,
        TierState {
            hot: false,
            warm: false,
            cold: true,
        },
        "reloaded turn must be cold-marker before elevation"
    );

    // Reopen must not have appended any records (recovery is a pure
    // read — no torn-tail truncation, no writes of any kind).
    let log_len_after_reload = std::fs::metadata(&log_path).unwrap().len();
    assert_eq!(
        log_len_after_reload, log_len_before,
        "reload must not modify the redo log on disk"
    );

    // Cold-load + elevate.
    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[],
        &[key],
    )
    .unwrap();
    assert_eq!(report.cold_to_hot, 1, "single cold→hot promotion");
    assert_eq!(report.failed, 0);

    // Post-elevate: hot + cold. A cold-backed turn takes no warm copy from
    // hot; it is warmed from the log on request.
    let post_st = turn_state(&conv, key);
    assert!(
        post_st.hot && post_st.cold,
        "post-elevate {key:?} should be hot+cold at minimum, got {post_st:?}"
    );

    // The cold→hot promotion must have landed every chunk in a
    // *quantized* arena (the cold log records the per-(h, p)
    // selection from phase 1, and the elevation places each GID
    // into a GPU arena of the recorded format). If the cold-load
    // path silently fell back to float arenas the quantization
    // metadata on disk would be lost.
    let sealed = conv
        .read()
        .turn_sealed_of(timeline, key.index)
        .expect("post-elevate turn must be hot");
    for (_backing, seq) in backings.iter().zip(sealed.iter()) {
        for chunk in &seq.chunks {
            // The chunk's own tags are what the cold-load path persisted and
            // restored; the arenas its gids point into are untyped byte slots
            // and cannot report a format.
            for (gid, tag) in chunk.bands() {
                assert!(
                    tag.is_quantized(),
                    "post-cold-load gid {} must be recorded as quantized \
                     (elevation must preserve the persisted format), got {tag:?}",
                    gid.raw(),
                );
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Per-(h, p) metadata preservation
// ════════════════════════════════════════════════════════════════════════════
//
// The byte-only round-trip tests above only assert `payload.kv_bytes`
// equality. That misses entire classes of corruption: a swap or
// reordering bug in `k_formats` / `v_formats`, a stale palette map, a
// scale that gets re-derived from arena state instead of preserved, or
// a fallback to a uniform format on cold reload would all leave the
// kv_bytes byte-identical but break the per-(h, p) decode at attention
// time.
//
// These tests close that gap by capturing the *whole* `ChunkImage`
// (k_formats, v_formats, k_pal, v_pal, k_scale, v_scale, offset,
// kv_bytes) at every tier transition and asserting field-by-field
// equality. They also seed a head-and-palette-varying K/V pattern so
// the policy is forced to pick different formats across sub-bands —
// otherwise a reordering bug on a uniform-format chunk would round-trip
// cleanly.

use candle_conversation::persistence::resume::ChunkImage;

/// Layer count for the field-level metadata round-trip tests. Larger
/// than the module-level `N_LAYERS` constant so the per-(h, p)
/// preservation contract is exercised across a realistic stack depth.
/// 32 layers matches the Qwen3-8B / Llama-3.2-3B-class architectures.
const N_LAYERS_METADATA: usize = 32;

/// Layer count for the fast per-cycle `*_mini` guards. Small enough to run in
/// ~1s (the full `N_LAYERS_METADATA` variant is `#[ignore]`d), but ≥2 so the
/// cross-layer ordering of the per-(h, p) metadata carriers is still exercised
/// alongside the wide `N_KV_HEAD_METADATA × N_PALETTE` sub-band index space —
/// the same bug classes the full-depth version catches, at a fraction of the
/// GPU+disk cost.
const N_LAYERS_METADATA_MINI: usize = 2;

/// KV head count for the metadata round-trip tests. Larger than the
/// module-level `N_KV_HEAD = 2` so the (h * N_PALETTE + p) index space
/// is wider — surfaces head-index reorder bugs that would alias on the
/// 2-head config.
const N_KV_HEAD_METADATA: usize = 4;

/// 32-layer × 4-kv-head adaptive backings for the metadata
/// round-trip tests. Uses `head_dim = QUANT_HEAD_DIM` (= 128) so the
/// palette-4 selection kernel's `head_dim = 128` shape constraint is
/// satisfied.
///
/// **Only the first layer warms its arenas.** The policy argument of
/// `new_with_format_adaptive` does nothing but warm one arena per adaptive
/// candidate class, which a model does once — its other layers share that
/// storage through `new_layer`. These backings are independent, so warming
/// every one claims ~10 regions a layer: 32 layers is past the 185 regions a
/// governor-less test process reserves, and the full-depth test failed
/// building its backings before it reached a single assertion. Quantisation
/// itself is driven by the policy the persistence thread is given.
fn make_backings_metadata(
    device: &Device,
    policy: &CompressionPolicy,
    n_layers: usize,
) -> Vec<ChunkedKvBacking> {
    (0..n_layers)
        .map(|layer| {
            ChunkedKvBacking::new_with_format_adaptive(
                4,
                N_KV_HEAD_METADATA,
                QUANT_HEAD_DIM,
                KvFormat::Float(DType::F16),
                KvFormat::Float(DType::F16),
                device,
                ARENA_CAPACITY,
                (layer == 0).then_some(*policy),
            )
            .unwrap()
        })
        .collect()
}

/// Same as `make_backings_metadata` but for the BF16-default
/// no-policy round-trip — exercises the format-preserving migration.
fn make_backings_metadata_no_policy(device: &Device, n_layers: usize) -> Vec<ChunkedKvBacking> {
    (0..n_layers)
        .map(|_| {
            ChunkedKvBacking::new(
                4,
                N_KV_HEAD_METADATA,
                QUANT_HEAD_DIM,
                DType::F16,
                device,
                ARENA_CAPACITY,
            )
            .unwrap()
        })
        .collect()
}

/// Snapshot the full per-layer `ChunkImage` set (not just `kv_bytes`).
/// The returned `Vec<Vec<ChunkImage>>` is `[layer][chunk]`.
fn snapshot_turn_images(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    idx: TurnIndex,
) -> Vec<Vec<ChunkImage>> {
    let sealed = conv
        .read()
        .turn_sealed_of(timeline, idx)
        .expect("turn must be hot");
    let mut out = Vec::with_capacity(sealed.len());
    for (backing, seq) in backings.iter().zip(sealed.iter()) {
        out.push(seal_to_chunk_images(backing, device, seq).unwrap());
    }
    out
}

/// How a reloaded turn is lifted back to hot.
#[derive(Clone, Copy)]
enum Leg {
    /// Straight from the log.
    ColdToHot,
    /// From a warm copy rebuilt from the log first.
    WarmToHot,
}

/// Open the substrate at `dir` afresh, as a restart does, reload the log and
/// lift `key` to hot by `leg`; answers the turn's chunk images as it lands.
fn reload_leg(
    dir: &Path,
    device: &Device,
    backings: Vec<ChunkedKvBacking>,
    (layer_id, group_id): (LayerId, GroupId),
    key: TurnKey,
    leg: Leg,
) -> Vec<Vec<ChunkImage>> {
    let conv = open_conversation(dir);
    conv.register_timeline(key.timeline, layer_id, group_id);
    conv.reconstruct_from_log(backings.len(), None).unwrap();
    if let Leg::WarmToHot = leg {
        warm_from_cold(&conv, &backings, key);
    }
    let mut stager = ColdLoadStager::new();
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        device,
        &mut ring,
        &mut stager,
        &[],
        &[key],
    )
    .unwrap();
    let (warm, cold) = match leg {
        Leg::ColdToHot => (0, 1),
        Leg::WarmToHot => (1, 0),
    };
    assert_eq!(
        (report.warm_to_hot, report.cold_to_hot),
        (warm, cold),
        "the lift took the leg it was asked for"
    );
    snapshot_turn_images(&conv, &backings, device, key.timeline, key.index)
}

/// Field-by-field equality on the metadata that the persist path
/// records and the cold-load path must rebuild faithfully. Emits a
/// pinpoint message naming the exact field that drifted so the
/// failure mode is unambiguous.
fn assert_chunk_images_eq(left: &[Vec<ChunkImage>], right: &[Vec<ChunkImage>], where_: &str) {
    assert_eq!(
        left.len(),
        right.len(),
        "{where_}: layer count drift ({} vs {})",
        left.len(),
        right.len(),
    );
    for (l_idx, (l_layer, r_layer)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(
            l_layer.len(),
            r_layer.len(),
            "{where_}: layer {l_idx} chunk count drift ({} vs {})",
            l_layer.len(),
            r_layer.len(),
        );
        for (c_idx, (l, r)) in l_layer.iter().zip(r_layer.iter()).enumerate() {
            assert_eq!(
                l.token_count, r.token_count,
                "{where_}: layer {l_idx} chunk {c_idx} token_count drift"
            );
            assert_eq!(
                l.payload.offset, r.payload.offset,
                "{where_}: layer {l_idx} chunk {c_idx} offset drift"
            );
            assert_eq!(
                l.payload.k_formats, r.payload.k_formats,
                "{where_}: layer {l_idx} chunk {c_idx} k_formats drift — per-(h, p) K \
                 format tag map did not survive the tier transition"
            );
            assert_eq!(
                l.payload.v_formats, r.payload.v_formats,
                "{where_}: layer {l_idx} chunk {c_idx} v_formats drift — per-(h, p) V \
                 format tag map did not survive the tier transition"
            );
            assert_eq!(
                l.payload.k_pal, r.payload.k_pal,
                "{where_}: layer {l_idx} chunk {c_idx} k_pal drift"
            );
            assert_eq!(
                l.payload.v_pal, r.payload.v_pal,
                "{where_}: layer {l_idx} chunk {c_idx} v_pal drift"
            );
            assert_eq!(
                l.payload.k_scale, r.payload.k_scale,
                "{where_}: layer {l_idx} chunk {c_idx} k_scale drift"
            );
            assert_eq!(
                l.payload.v_scale, r.payload.v_scale,
                "{where_}: layer {l_idx} chunk {c_idx} v_scale drift"
            );
            assert_eq!(
                l.payload.kv_bytes, r.payload.kv_bytes,
                "{where_}: layer {l_idx} chunk {c_idx} kv_bytes drift"
            );
        }
    }
}

/// Assert the post-quantize image set has sufficient structure to make
/// the round-trip non-vacuous. Specifically: `k_formats` ≠ `v_formats`
/// for at least one chunk, so a K↔V slice swap would surface in
/// [`assert_chunk_images_eq`].
///
/// **Within-K and within-V** per-(h, p) reorder bugs are covered by
/// `kv_bytes` byte-identity rather than by format/pal/scale variation:
/// each sub-band's quantized block bytes live at a distinct offset in
/// `kv_bytes`, so any swap of (h, p) positions during persist or
/// reload changes the byte layout. (At compression levels where the
/// chosen format is non-palette — Q3_0, Q4_0, Q8_0 — the `k_pal` /
/// `v_pal` / `k_scale` / `v_scale` slices are identity placeholders
/// and don't carry per-(h, p) variance regardless of input.)
///
/// This function had drifted into asserting the *within*-side variation the
/// paragraph above explicitly disclaims — `k_tags.len() >= 2`, plus the same
/// for `v_tags`, both scale sets and both pal sets. That made a precondition
/// on the round-trip into an assertion about the compression policy, and it
/// broke when the policy was retuned: `Q1_S` joined the head of C6's V
/// candidate list, and with C6's V low threshold at 0.171 the cheapest
/// candidate clears the gate for every sub-band, so V comes back uniform
/// (`v = [27; 16]`) while K splits `Q0_V`/`Q1_S`. No compression level
/// satisfies the old assertions on both sides at once: C3–C5 collapse K,
/// C6 collapses V, and C2 has no palette formats so `k_scale` is uniformly
/// 1.0. Whether the selector *should* bottom out at one bit for dense
/// zero-mean input is a live question about the (provisional) `PRODUCTION_*`
/// thresholds, and not something this test can settle.
fn assert_varied_formats(images: &[Vec<ChunkImage>], where_: &str) {
    let mut chunks = 0usize;
    // One counter per carrier. A K↔V swap can be confined to any single one of
    // them, so each needs at least one chunk where the two sides actually
    // differ — checking only `formats` would let a swap of the scale or palette
    // slices alone round-trip undetected.
    let (mut fmt_ne, mut scale_ne, mut pal_ne) = (0usize, 0usize, 0usize);
    let mut all_k: std::collections::BTreeSet<u8> = std::collections::BTreeSet::new();
    let mut all_v: std::collections::BTreeSet<u8> = std::collections::BTreeSet::new();
    for layer in images {
        for img in layer {
            chunks += 1;
            let p = &img.payload;
            if p.k_formats != p.v_formats {
                fmt_ne += 1;
            }
            let k_bits: Vec<u32> = p.k_scale.iter().map(|f| f.to_bits()).collect();
            let v_bits: Vec<u32> = p.v_scale.iter().map(|f| f.to_bits()).collect();
            if k_bits != v_bits {
                scale_ne += 1;
            }
            if p.k_pal != p.v_pal {
                pal_ne += 1;
            }
            all_k.extend(p.k_formats.iter().copied());
            all_v.extend(p.v_formats.iter().copied());
        }
    }
    assert!(chunks > 0, "{where_}: no chunk images to check");
    for (carrier, differing) in [("formats", fmt_ne), ("scale", scale_ne), ("pal", pal_ne)] {
        assert!(
            differing > 0,
            "{where_}: every chunk has k_{carrier} == v_{carrier}, so a K↔V swap \
             confined to that carrier would round-trip cleanly and \
             `assert_chunk_images_eq` would not see it. \
             K tags = {all_k:?}, V tags = {all_v:?}"
        );
    }
}

/// Seed a turn with a K/V pattern explicitly designed to drive varied
/// per-(h, p) format selection: each `(head, palette sub-band)` gets a
/// distinct waveform with a different cosine-distance footprint, so
/// the policy lands on different formats across sub-bands.
///
/// Parameterised on `n_kv_head` so the test can exercise multi-head
/// configurations larger than the module-level `N_KV_HEAD` default.
/// The (h, p) waveform table cycles every 8 sub-band classes; with
/// `n_kv_head = 4` and `N_PALETTE = 4` we get 16 sub-bands per chunk
/// covering all 8 waveform classes twice with different offsets, so
/// each head's profile is unique.
///
/// Returns the `TurnIndex` of the seeded turn.
fn seed_turn_varied_per_sub_band(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    n_kv_head: usize,
    head_dim: usize,
    n_tokens: usize,
    pattern_base: u32,
) -> TurnIndex {
    use half::f16;

    let sub_head_dim = head_dim / 4; // N_PALETTE = 4 sub-bands
    let mut sealed_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
    for (layer_idx, backing) in backings.iter().enumerate() {
        let slot = backing.alloc_sequence().unwrap();
        backing.ensure_for_offset(slot, 0, n_tokens).unwrap();
        let total = n_kv_head * n_tokens * head_dim;
        let mut data = Vec::with_capacity(total);
        // Layout: (n_kv_head, n_tokens, head_dim). Per (head, sub-band)
        // we pick a waveform whose cosine-distance footprint differs
        // enough that the policy lands on different formats.
        for h in 0..n_kv_head {
            for t in 0..n_tokens {
                for d in 0..head_dim {
                    let p = d / sub_head_dim;
                    // 8 waveform classes cycled by (h * N_PALETTE + p) % 8 with
                    // an additional per-head amplitude shift so heads with the
                    // same (h*4+p)%8 still get distinct cosine-distance
                    // footprints.
                    let class = (h * 4 + p) % 8;
                    let head_offset = (h as f32) * 0.17;
                    let key = (class as u8, head_offset);
                    let base = (pattern_base as f32) * 0.0001
                        + (layer_idx as f32) * 0.013
                        + (h as f32) * 0.05;
                    // Mixture of low- and high-variance waveforms per (h, p).
                    // Quasi-noise sub-bands push the per-block scale up enough
                    // that low-bit formats lose too much fidelity and the
                    // policy promotes them to higher-precision candidates.
                    // Smooth sub-bands stay on the cheapest format.
                    //
                    // The exact format assignment is policy- and threshold-
                    // dependent; the test does not assert specific formats,
                    // only that ≥ 2 distinct format tags appear across the
                    // chunk. Diversity within K or within V on a single
                    // chunk would catch a reorder bug; diversity across
                    // K vs V alone (guaranteed by the C2 candidate sets)
                    // catches an inter-side swap.
                    let pseudo = ((t.wrapping_mul(2654435761) ^ d.wrapping_mul(40503)) & 0xFFFF)
                        as f32
                        / 65535.0
                        - 0.5;
                    let (class, head_offset) = key;
                    let value = match class {
                        // Smooth linear ramp — well-approximated by cheap formats.
                        0 => base + (d as f32) * 0.001,
                        // High-amplitude pseudo-random — broad spectrum, stresses
                        // low-bit quantizers.
                        1 => pseudo * 4.0 + head_offset,
                        // Sparse spikes — heavy tail blows out the per-block scale.
                        2 => {
                            if (t + d) % 5 == 0 {
                                7.0 + head_offset
                            } else {
                                0.001
                            }
                        }
                        // High-frequency sinusoid — needs more bits to stay
                        // within the cosine-distance threshold.
                        3 => ((t * 13 + d * 11) as f32 * 0.83).sin() * 2.0 + head_offset,
                        // Quadratic — moderate variance, cheap format usually fine.
                        4 => ((d as f32) * 0.02).powi(2) - 0.5 + head_offset,
                        // Pseudo-random with bias.
                        5 => pseudo * 2.5 + base + head_offset,
                        // Step with high-frequency jitter — discontinuity.
                        6 => {
                            let step = if d >= sub_head_dim / 2 { 3.0 } else { -3.0 };
                            step + ((d as f32) * 0.71).cos() * 1.5 + head_offset
                        }
                        // Bimodal: alternating extreme values across tokens.
                        _ => {
                            if t % 2 == 0 {
                                5.0 + head_offset
                            } else {
                                -5.0 + head_offset
                            }
                        }
                    };
                    data.push(f16::from_f32(value));
                }
            }
        }
        let k = Tensor::from_vec(data, (1, n_kv_head, n_tokens, head_dim), &Device::Cpu)
            .unwrap()
            .to_device(device)
            .unwrap();
        // Build a V pattern with an *independent* per-(h, p) profile —
        // not just `-K`, since negation has the same magnitude profile
        // and would force V to inherit K's per-(h, p) choices. Here V
        // sub-bands get a different mapping than K so the cosine-
        // distance footprint differs and within-V variation can land
        // on different formats than within-K.
        let mut v_data = Vec::with_capacity(n_kv_head * n_tokens * head_dim);
        for h in 0..n_kv_head {
            for t in 0..n_tokens {
                for d in 0..head_dim {
                    let p = d / sub_head_dim;
                    let pseudo = ((t.wrapping_mul(2246822519) ^ d.wrapping_mul(3266489917))
                        & 0xFFFF) as f32
                        / 65535.0
                        - 0.5;
                    // V uses a different (h, p) → waveform mapping than K so
                    // the policy makes independent per-(h, p) decisions
                    // for V vs K.
                    let class = ((h * 4 + p) + 3) % 8; // shifted vs K's classes
                    let head_offset = (h as f32) * 0.23;
                    let value = match class {
                        0 => pseudo * 6.0 + head_offset,
                        1 => {
                            if (t + d) % 4 == 0 {
                                -6.0 + head_offset
                            } else {
                                0.01
                            }
                        }
                        2 => ((d as f32) * 0.04).powi(3) - 0.5 + head_offset,
                        3 => ((t * 11 + d * 5) as f32 * 1.13).cos() * 0.3 + head_offset,
                        4 => {
                            if t % 3 == 0 {
                                4.5 + head_offset
                            } else {
                                -4.5 + head_offset
                            }
                        }
                        5 => (d as f32) * 0.002 + (layer_idx as f32) * 0.01 + head_offset,
                        6 => pseudo * 0.8 + head_offset,
                        _ => ((t as f32) * 0.31).sin() * 2.5 + head_offset,
                    };
                    v_data.push(f16::from_f32(value));
                }
            }
        }
        let v = Tensor::from_vec(v_data, (1, n_kv_head, n_tokens, head_dim), &Device::Cpu)
            .unwrap()
            .to_device(device)
            .unwrap();
        backing.write_contiguous(slot, 0, &k, &v).unwrap();
        backing.set_len(slot, n_tokens);
        sealed_per_layer.push(backing.record_turn(slot).unwrap());
    }
    let block_end = (n_tokens / CHUNK_SIZE) as u64;
    let idx = conv
        .record_turn(
            timeline,
            Role::User,
            candle_conversation::substrate::TurnPartWrite {
                token_count: n_tokens,
                block_end,
                sealed_gpu: Some(Arc::new(sealed_per_layer)),
                ..Default::default()
            },
            |seqs| Ok(seqs.to_vec()),
        )
        .unwrap();
    // Tokens record — production seals always persist it; the startup
    // integrity check treats a token-less turn as damage to repair.
    let ids: Vec<u32> = (0..n_tokens as u32).collect();
    conv.persist_tokens_only(turn_stream_id(timeline.raw(), idx.0), &ids)
        .unwrap();
    idx
}

/// Full hot → warm → hot → cold → warm → hot round-trip with
/// **field-level metadata preservation** at every transition.
///
/// Seeds a varied K/V pattern (so per-(h, p) format selection is
/// non-uniform), runs the policy-driven persist, captures a reference
/// snapshot from warm→hot elevation, then asserts the same byte-for-
/// byte image set survives:
///
/// 1. A second warm→hot round trip (in-process, no restart)
/// 2. A full restart + cold→hot reload from disk
///
/// Catches: per-(h, p) format reordering, palette-map drift, scale
/// re-derivation from a stale arena state, kv_bytes/format misalignment,
/// any silent fallback to a uniform format on the cold-load path.
///
/// Heavy (~20s): a full 32-layer tri-tier round-trip over real GPU
/// quantization + on-disk persistence. Kept out of the default `cargo test`
/// cycle via `#[ignore]` — run it (and its no-policy sibling) explicitly, e.g.
/// `cargo test -p candle-conversation --test cold_warm_hot_path -- --ignored`,
/// before landing changes to the tier/quantize/persistence metadata paths.
#[test]
#[ignore = "heavy 32-layer GPU+disk tier round-trip (~20s); run with --ignored"]
fn quantize_on_evict_metadata_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    run_quantize_on_evict_metadata_round_trip(&device, N_LAYERS_METADATA, false);
}

/// Fast per-cycle guard: the same policy-driven metadata round-trip at the small
/// `N_LAYERS_METADATA_MINI` depth. Runs by default so the tier/quantize/persist
/// metadata contract stays covered every cycle; the full-depth sibling above is
/// `#[ignore]`d.
#[test]
fn quantize_on_evict_metadata_round_trip_mini() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    run_quantize_on_evict_metadata_round_trip(&device, N_LAYERS_METADATA_MINI, true);
}

fn run_quantize_on_evict_metadata_round_trip(device: &Device, n_layers: usize, mini: bool) {
    let device = device.clone();
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(80).unwrap();
    let group_id = GroupId::from_raw(80).unwrap();
    let timeline = TimelineAllocator::new().next();
    // C6 chosen deliberately: its candidate list spans palette
    // formats (Q2_A, Q2_S) and per-block formats (Q3/Q4/Q8). Palette
    // formats use a non-1.0 outer scale and a non-identity palette
    // map, so this is the compression level that drives variation in
    // **all** per-(h, p) carriers — `k_formats`, `v_formats`, `k_pal`,
    // `v_pal`, `k_scale`, `v_scale`. Combined with the varied per-
    // (h, p) seed pattern below and independent K/V waveforms, the
    // selection lands on different formats for different sub-bands,
    // making every reorder bug class detectable in the round-trip.
    let policy = CompressionPolicy::new(6);
    let log_path = dir
        .join(candle_conversation::persistence::SUBSTRATE_DIR)
        .join("seg-0000000001.log");

    // ── Phase 1: seed F16 with varied pattern, run policy-driven persist ──
    let (key, sealed) = {
        let conv = open_conversation(&dir);
        let backings = make_backings_metadata(&device, &policy, n_layers);
        conv.register_timeline(timeline, layer_id, group_id);

        let idx = seed_turn_varied_per_sub_band(
            &conv,
            &backings,
            &device,
            timeline,
            N_KV_HEAD_METADATA,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            900_001,
        );
        let key = TurnKey::new(timeline, idx);

        // The gap quantizes per-(h, p); the pass copies that form warm and cold.
        gap_quantize(&conv, &backings, &device, &policy);
        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            Some(policy),
            WarmLedger::new().join(),
        );
        persist.shutdown();

        let st = turn_state(&conv, key);
        assert!(
            st.hot && st.warm && st.cold,
            "post-persist {key:?} should be hot+warm+cold (install_warm_and_hot), got {st:?}"
        );

        // The pass's own warm copy, migrated from hot, lifts back to the same
        // images, field for field.
        let sealed = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        assert_varied_formats(&sealed, "sealed");
        let purged = evict_from_hot(&conv, &[], &[]);
        assert_eq!(purged.count, 1, "hot evictable onto its warm copy");
        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        let report = elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &[key],
        )
        .unwrap();
        assert_eq!(report.warm_to_hot, 1, "lifted from the migrated warm copy");
        let lifted = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        assert_chunk_images_eq(&sealed, &lifted, "warm→hot from the pass's warm copy");
        (key, sealed)
    };
    let log_len_sealed = std::fs::metadata(&log_path).unwrap().len();

    // ── Mini path: one reopen per reload leg ───────────────────────────
    //
    // The `#[ignore]`d full version below also re-reads the log a second time
    // for cold→hot determinism. The per-cycle guard keeps the two legs that
    // matter: cold→hot (reference + varied-format sanity), then warm→hot from a
    // copy warmed from the log, asserting the two produce byte-identical
    // metadata. A cold-backed turn is warmed only while it holds the cold copy
    // alone, so each leg opens the substrate afresh. Same per-(h, p)
    // reorder/drift/fallback coverage, at the small depth.
    if mini {
        let ids = (layer_id, group_id);
        let backings = || make_backings_metadata(&device, &policy, n_layers);
        let reference = reload_leg(&dir, &device, backings(), ids, key, Leg::ColdToHot);
        assert_chunk_images_eq(&sealed, &reference, "mini cold→hot");
        let snap = reload_leg(&dir, &device, backings(), ids, key, Leg::WarmToHot);
        assert_chunk_images_eq(&reference, &snap, "mini warm→hot");
        assert_eq!(
            std::fs::metadata(&log_path).unwrap().len(),
            log_len_sealed,
            "the reloads appended nothing to the redo log"
        );
        return;
    }

    // ── Phase 2: open a fresh process state, elevate cold→hot, ─────────
    //            capture full ChunkImage reference                       ─
    //
    // Re-opening the substrate from disk (rather than reusing the
    // Conversation from Phase 1) is what the production restart path
    // does: the turn is recalled from cold on reopen, landing hot. So Phase
    // 2's "reference" snapshot, the sealed images as the log gives them back,
    // is *the* image set every subsequent transition must preserve.
    let reference = {
        let conv = open_conversation(&dir);
        let backings = make_backings_metadata(&device, &policy, n_layers);
        conv.register_timeline(timeline, layer_id, group_id);
        conv.reconstruct_from_log(n_layers, None).unwrap();

        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        let report = elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &[key],
        )
        .unwrap();
        assert_eq!(report.cold_to_hot, 1, "Phase 2 cold→hot elevate");

        let snap = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        // Sanity-check the seed pattern actually drove varied selection
        // — otherwise a reorder bug on uniform formats would round-trip
        // trivially and this entire test would be vacuous.
        assert_varied_formats(&snap, "Phase 2 reference");
        assert_chunk_images_eq(&sealed, &snap, "Phase 2 cold→hot against the sealed form");
        snap
    };

    // ── Phase 3: same on-disk state, second cold→hot elevation, ────────
    //            assert byte-identical to the reference                   ─
    //
    // This catches non-determinism in the cold-load path itself: if a
    // second reload from the same redo log produced even one different
    // byte / scale / format tag we'd see drift here.
    {
        let conv = open_conversation(&dir);
        let backings = make_backings_metadata(&device, &policy, n_layers);
        conv.register_timeline(timeline, layer_id, group_id);
        conv.reconstruct_from_log(n_layers, None).unwrap();

        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &[key],
        )
        .unwrap();

        let snap = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        assert_chunk_images_eq(&reference, &snap, "second cold→hot reload");
    }

    // ── Phase 4: same on-disk state, but exercise the warm→hot leg ─────
    //            from a copy warmed from the log — the path a running    ─
    //            daemon lifts a cold-backed turn by once it is warm.     ─
    {
        let backings = make_backings_metadata(&device, &policy, n_layers);
        let snap = reload_leg(
            &dir,
            &device,
            backings,
            (layer_id, group_id),
            key,
            Leg::WarmToHot,
        );
        assert_chunk_images_eq(&reference, &snap, "warm→hot from the log's warm copy");
    }

    // ── Phase 5: redo log must not have grown across all reloads ───────
    //
    // Any tier transition that silently appended a record during reload
    // would be a write-amplification bug; the cold tier is meant to be
    // append-only at seal time, not at recover time.
    assert!(log_len_sealed > 0, "redo log should be non-empty");
    assert_eq!(
        std::fs::metadata(&log_path).unwrap().len(),
        log_len_sealed,
        "the reloads appended nothing to the redo log"
    );
}

/// Field-level cold-reload round-trip for the **non-policy** path
/// (formats stay in their seed format — BF16 in our case). Mirrors
/// [`quantize_on_evict_metadata_round_trip`] but for the format-
/// preserving migration. Catches any drift in the trivial-format
/// branches of `k_formats` / `v_formats` / `k_pal` / `v_pal` /
/// `k_scale` / `v_scale` populating.
///
/// Heavy (~10s): 32-layer GPU+disk round-trip. Ignored by default like its
/// policy-driven sibling — run with `--ignored` when touching the tier paths.
#[test]
#[ignore = "heavy 32-layer GPU+disk tier round-trip (~10s); run with --ignored"]
fn no_policy_metadata_round_trip() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    run_no_policy_metadata_round_trip(&device, N_LAYERS_METADATA, false);
}

/// Fast per-cycle guard: the same format-preserving metadata round-trip at the
/// small `N_LAYERS_METADATA_MINI` depth. Runs by default; the full-depth sibling
/// above is `#[ignore]`d.
#[test]
fn no_policy_metadata_round_trip_mini() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    run_no_policy_metadata_round_trip(&device, N_LAYERS_METADATA_MINI, true);
}

fn run_no_policy_metadata_round_trip(device: &Device, n_layers: usize, mini: bool) {
    let device = device.clone();
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();

    let layer_id = LayerId::from_raw(81).unwrap();
    let group_id = GroupId::from_raw(81).unwrap();
    let timeline = TimelineAllocator::new().next();

    let (key, sealed) = {
        let conv = open_conversation(&dir);
        let backings = make_backings_metadata_no_policy(&device, n_layers);
        conv.register_timeline(timeline, layer_id, group_id);
        let idx = seed_turn_varied_per_sub_band(
            &conv,
            &backings,
            &device,
            timeline,
            N_KV_HEAD_METADATA,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            950_003,
        );
        let key = TurnKey::new(timeline, idx);

        let persist = PersistenceThread::spawn(
            conv.clone(),
            Arc::new(backings.clone()),
            device.clone(),
            None,
            WarmLedger::new().join(),
        );
        persist.shutdown();

        // The pass's own warm copy, migrated from hot, lifts back to the same
        // images, field for field.
        let sealed = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        let purged = evict_from_hot(&conv, &[], &[]);
        assert_eq!(purged.count, 1, "hot evictable onto its warm copy");
        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        let report = elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &[key],
        )
        .unwrap();
        assert_eq!(report.warm_to_hot, 1, "lifted from the migrated warm copy");
        let lifted = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        assert_chunk_images_eq(
            &sealed,
            &lifted,
            "no-policy warm→hot from the pass's warm copy",
        );
        (key, sealed)
    };

    // Mini path: one reopen per reload leg (see the policy-driven sibling for
    // the rationale). No `assert_varied_formats` here — the no-policy path
    // deliberately preserves the uniform seed format.
    if mini {
        let ids = (layer_id, group_id);
        let backings = || make_backings_metadata_no_policy(&device, n_layers);
        let reference = reload_leg(&dir, &device, backings(), ids, key, Leg::ColdToHot);
        assert_chunk_images_eq(&sealed, &reference, "no-policy mini cold→hot");
        let snap = reload_leg(&dir, &device, backings(), ids, key, Leg::WarmToHot);
        assert_chunk_images_eq(&reference, &snap, "no-policy mini warm→hot");
        return;
    }

    // Reference: post-restart, post cold→hot elevation — the sealed images as
    // the log gives them back.
    let reference = {
        let backings = make_backings_metadata_no_policy(&device, n_layers);
        reload_leg(
            &dir,
            &device,
            backings,
            (layer_id, group_id),
            key,
            Leg::ColdToHot,
        )
    };
    assert_chunk_images_eq(
        &sealed,
        &reference,
        "no-policy cold→hot against the sealed form",
    );

    // Warm→hot leg, from a copy warmed from the log.
    {
        let backings = make_backings_metadata_no_policy(&device, n_layers);
        let snap = reload_leg(
            &dir,
            &device,
            backings,
            (layer_id, group_id),
            key,
            Leg::WarmToHot,
        );
        assert_chunk_images_eq(&reference, &snap, "no-policy warm→hot");
    }

    // Second cold→hot reload from the same log.
    {
        let conv = open_conversation(&dir);
        let backings = make_backings_metadata_no_policy(&device, n_layers);
        conv.register_timeline(timeline, layer_id, group_id);
        conv.reconstruct_from_log(n_layers, None).unwrap();

        let mut stager = ColdLoadStager::new();
        let mut ring = WarmLiftRing::new().unwrap();
        elevate_to_hot(
            &conv,
            &backings,
            &device,
            &mut ring,
            &mut stager,
            &[],
            &[key],
        )
        .unwrap();
        let snap = snapshot_turn_images(&conv, &backings, &device, key.timeline, key.index);
        assert_chunk_images_eq(&reference, &snap, "no-policy second cold→hot");
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section persist / cold-load round-trip
// ════════════════════════════════════════════════════════════════════════════
//
// Drives the same byte-level integrity check the turn tests run, but
// through the section-specific pipeline: `set_section_full` →
// (optional `quantize_sealed_in_place` + `replace_section_hot`) →
// `build_grid` → `persist_turn_chunks_capture` → `install_cold` →
// `cold_load_section_into_hot` → re-gather → assert bytes match what
// went in.
//
// Two flavours:
//   1. `section_no_compress_round_trip` — F16 native, no quantization.
//      Isolates the raw persist + cold-load plumbing for sections.
//   2. `section_c0_q8ks_round_trip` — the **exact** chain the disabled
//      Phase 2.5 ran in production: F16 → C0+Q8_KS quantize → replace
//      section hot with the quantized form → persist → cold-load.
//      Asserts that the cold-loaded bytes are byte-identical to the
//      post-quantize bytes (the lossy quantize ran *before* persist).
//
// If both pass, the persist/cold-load round-trip itself is correct
// and any garbled-decode regression must be elsewhere (e.g. how the
// scheduler installs the loaded bytes onto a live slot).  If either
// fails, the failure message names the layer, the chunk index, and
// the first diverging byte — exactly the diagnostic the prior
// guess-and-check sessions never produced.

use candle_conversation::persistence::content_hash::section_stream_id;
use candle_conversation::persistence::resume::TurnChunkGrid;
use candle_conversation::persistence::streams::ContentAddress;

/// Seed a section in `backings` at `head_dim` width and `n_tokens`
/// length, optionally compressed into `target_format`.  Mirrors
/// [`seed_turn_with_format`] but writes through
/// [`set_section_full`] instead of `record_turn`.  Returns the
/// [`ResidenceIndex`] of the newly-installed section so the test can
/// later swap hot bytes (`replace_section_hot`) and install cold refs
/// (`install_cold`) against the same slot.
#[allow(clippy::too_many_arguments)]
fn seed_section_with_format(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    section: SectionId,
    stream_id: StreamId,
    head_dim: usize,
    n_tokens: usize,
    pattern_base: u32,
    target_format: Option<KvFormat>,
) -> candle_conversation::substrate::ResidenceIndex {
    use half::f16;

    let mut sealed_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
    for backing in backings {
        let slot = backing.alloc_sequence().unwrap();
        backing.ensure_for_offset(slot, 0, n_tokens).unwrap();
        let total = N_KV_HEAD * n_tokens * head_dim;
        // F16 (not BF16) so F16→R16 / F16→Q* migrations match source dtype.
        let data: Vec<f16> = (0..total)
            .map(|i| f16::from_f32(((pattern_base as usize + i) as f32) * 0.0001))
            .collect();
        let k = Tensor::from_vec(data, (1, N_KV_HEAD, n_tokens, head_dim), &Device::Cpu)
            .unwrap()
            .to_device(device)
            .unwrap();
        let v = k.clone();
        backing.write_contiguous(slot, 0, &k, &v).unwrap();
        backing.set_len(slot, n_tokens);
        let mut sealed = backing.record_turn(slot).unwrap();
        if let Some(target) = target_format {
            sealed = compress_sealed_to(backing, sealed, target, device);
        }
        sealed_per_layer.push(sealed);
    }
    let tokens = Arc::new(vec![0u32; n_tokens]);
    conv.update(|s| {
        s.set_section_full(
            section,
            stream_id,
            n_tokens,
            sealed_per_layer.clone(),
            Arc::clone(&tokens),
        )
    })
}

/// Re-gather a section's hot bytes per layer via `seal_to_chunk_images`
/// — the same path `persist_turn_chunks_capture` uses internally.  The
/// returned `Vec<Vec<u8>>` is one entry per layer, each entry being
/// the concatenated per-chunk `kv_bytes`.  Byte-equal across
/// transitions ↔ the section's K/V survived intact.
fn snapshot_section_bytes_at(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    section: SectionId,
) -> Vec<Vec<u8>> {
    let sealed = conv
        .read()
        .section_sealed_of(section)
        .expect("section must be hot");
    gather_sealed_bytes(&sealed, backings, device)
}

/// Same as `snapshot_section_bytes_at` but for an arbitrary
/// `SealedSequence` per layer (e.g. the `Vec<SealedSequence>` returned
/// by `cold_load_section_into_hot` before it gets installed).
fn gather_sealed_bytes(
    sealed: &[SealedSequence],
    backings: &[ChunkedKvBacking],
    device: &Device,
) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(sealed.len());
    for (backing, seq) in backings.iter().zip(sealed.iter()) {
        let images = seal_to_chunk_images(backing, device, seq).unwrap();
        let mut bytes = Vec::new();
        for img in &images {
            bytes.extend_from_slice(&img.payload.kv_bytes);
        }
        out.push(bytes);
    }
    out
}

/// Diff helper — prints layer/byte index of the first divergence when
/// two snapshots disagree.  Without this, `assert_eq!` on
/// `Vec<Vec<u8>>` just dumps both blobs; the diagnostic value of the
/// round-trip test is in knowing *where* the bytes drifted.
fn assert_section_bytes_eq(expected: &[Vec<u8>], actual: &[Vec<u8>], context: &str) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "{context}: layer count mismatch (expected {}, got {})",
        expected.len(),
        actual.len(),
    );
    for (layer, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e == a {
            continue;
        }
        let len = e.len().min(a.len());
        let first_diff = (0..len).find(|&i| e[i] != a[i]);
        match first_diff {
            Some(i) => {
                let lo = i.saturating_sub(8);
                let hi = (i + 8).min(len);
                panic!(
                    "{context}: layer {layer} bytes diverge.\n  \
                     expected len={}, actual len={}, first diff at byte {i}\n  \
                     expected[{lo}..{hi}] = {:02x?}\n  \
                       actual[{lo}..{hi}] = {:02x?}",
                    e.len(),
                    a.len(),
                    &e[lo..hi],
                    &a[lo..hi],
                );
            }
            None => panic!(
                "{context}: layer {layer} lengths differ (expected {} bytes, got {})",
                e.len(),
                a.len(),
            ),
        }
    }
}

/// Drive a section through the full persist + cold-load round-trip
/// against the same backings, asserting that the post-cold-load bytes
/// are byte-identical to whatever was in the section's hot tier at
/// the moment of `build_grid`.  The `apply_quantize` callback runs
/// after seed but before snapshot — pass `None` for the no-quantize
/// flavour, or `Some(...)` to exercise the C0+Q8_KS path.
fn drive_section_round_trip<F>(
    label: &str,
    head_dim: usize,
    n_tokens: usize,
    seed_format: Option<KvFormat>,
    apply_quantize: Option<F>,
) where
    F: FnOnce(
        &Conversation,
        &[ChunkedKvBacking],
        &Device,
        &Arc<CudaStream>,
        SectionId,
    ) -> Vec<SealedSequence>,
{
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let conv = open_conversation(&dir);
    let backings = make_backings_f16(&device, head_dim);
    let section = SectionId::new(7_777);

    // Synthetic content address — for the test, all we need is a
    // stable `(prefix_hash, section_hash)` distinct from the
    // default-zero sentinel.  The hash values themselves don't have
    // to mean anything semantically; `section_stream_id` derives a
    // deterministic StreamId from them.
    use candle_conversation::persistence::content_hash::ContentHash;
    let address = ContentAddress {
        prefix_hash: ContentHash {
            lo: 0xabcd_1234,
            hi: 0x5678_dead,
        },
        section_hash: ContentHash {
            lo: 0xfeed_face,
            hi: 0xcafe_babe,
        },
    };
    let stream_id = conv
        .declare_section_stream(address, "test-section")
        .unwrap();
    assert_eq!(
        stream_id,
        section_stream_id(address),
        "declared stream id must match content-address derivation",
    );

    // Seed: section hot in `seed_format`, residence index captured.
    let residence = seed_section_with_format(
        &conv,
        &backings,
        &device,
        section,
        stream_id,
        head_dim,
        n_tokens,
        424_242,
        seed_format,
    );

    // Optionally quantize + replace hot.  After this point the
    // section's hot tier holds the bytes that will go to disk.
    let main_stream = cuda_stream(&device);
    if let Some(quantize_fn) = apply_quantize {
        let native = conv
            .read()
            .residence(residence)
            .hot()
            .expect("the section is hot before its quantize");
        let new_hot = quantize_fn(&conv, &backings, &device, &main_stream, section);
        assert!(conv.read().replace_section_hot(residence, &native, new_hot));
    }

    // Capture the canonical reference: what's in hot right now is
    // what the cold round-trip must reproduce.
    let reference = snapshot_section_bytes_at(&conv, &backings, &device, section);
    assert!(
        reference.iter().all(|l| !l.is_empty()),
        "{label}: reference snapshot has empty layers",
    );
    let chunks_per_layer = conv
        .read()
        .section_sealed_of(section)
        .unwrap()
        .first()
        .map(|s| s.chunks.len())
        .unwrap_or(0);
    assert!(
        chunks_per_layer > 0,
        "{label}: section must have at least one chunk",
    );

    // Persist: gather + write chunks to redo log + commit + install_cold.
    let mut layers = Vec::with_capacity(backings.len());
    let sealed = conv
        .read()
        .section_sealed_of(section)
        .expect("hot must be present at persist time");
    for (backing, seq) in backings.iter().zip(sealed.iter()) {
        layers.push(seal_to_chunk_images(backing, &device, seq).unwrap());
    }
    let grid = TurnChunkGrid::new(layers);
    let stored = conv.persist_turn_chunks_capture(stream_id, &grid).unwrap();
    assert!(!stored.is_empty(), "{label}: persist produced no chunks");
    let total_chunks: usize = stored.iter().map(|s| s.chunks.len()).sum();
    let through = (total_chunks.max(1) - 1) as u64;
    conv.commit_stream_through(stream_id, through).unwrap();
    conv.read().install_cold(residence, stored);
    conv.commit_persistence().unwrap();

    // Verify the section is now hot+cold (warm is N/A for sections).
    let tier = conv
        .read()
        .section_tier_state(section)
        .expect("section tracked");
    assert!(
        tier.hot && tier.cold,
        "{label}: post-persist state should be hot+cold, got {tier:?}",
    );

    // Cold-load: drop hot, re-load from disk, gather bytes from the
    // freshly-loaded sealed sequence.  Allocating into the same
    // backings is safe — fresh ChunkGids are minted, the old hot
    // GIDs stay live until we explicitly drop them.
    let mut stager = ColdLoadStager::new();
    let restored = conv
        .cold_load_sections_into_hot(
            &[(stream_id, chunks_per_layer)],
            &backings,
            &device,
            &mut stager,
        )
        .remove(0)
        .unwrap();
    assert_eq!(
        restored.len(),
        backings.len(),
        "{label}: cold-load returned wrong layer count",
    );
    let restored_bytes = gather_sealed_bytes(&restored, &backings, &device);

    // The assertion — drift here is the bug we've been hunting.
    assert_section_bytes_eq(
        &reference,
        &restored_bytes,
        &format!("{label}: cold-load round-trip"),
    );

    // Warmed from the log off the device, then lifted: the way a knowledge-base
    // section resident on a slot enters its range.
    assert_eq!(
        conv.read().demote_idle_hot(0),
        1,
        "{label}: the idle section's hot copy goes",
    );
    let tier = conv.read().section_tier_state(section).unwrap();
    assert!(
        tier.cold && !tier.hot && !tier.warm,
        "{label}: cold-only once evicted, got {tier:?}",
    );
    let elsewhere = conv.warm_from_cold(
        &backings,
        &[WarmUnit::Section(section, StreamId::default())],
        u64::MAX,
    );
    assert_eq!(
        (elsewhere.units, elsewhere.skipped),
        (0, 1),
        "{label}: another stream's section by this id is skipped",
    );
    let warmed = conv.warm_from_cold(
        &backings,
        &[WarmUnit::Section(section, stream_id)],
        u64::MAX,
    );
    assert_eq!(
        (warmed.units, warmed.failed, warmed.dropped, warmed.skipped),
        (1, 0, 0, 0),
        "{label}: the section warmed from the log",
    );
    let tier = conv.read().section_tier_state(section).unwrap();
    assert!(
        tier.cold && tier.warm && !tier.hot,
        "{label}: warm and cold, not hot, got {tier:?}",
    );
    let mut ring = WarmLiftRing::new().unwrap();
    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut ring,
        &mut stager,
        &[section],
        &[],
    )
    .unwrap();
    assert_eq!(
        (report.warm_to_hot, report.cold_to_hot),
        (1, 0),
        "{label}: the lift read RAM, not the log",
    );
    assert_section_bytes_eq(
        &reference,
        &snapshot_section_bytes_at(&conv, &backings, &device, section),
        &format!("{label}: cold → warm → hot"),
    );
}

/// **A section whose chunks the store no longer holds stays cold.** Its cold
/// copy names a chunk a layer and its stream has none: the load comes back
/// empty, and installed it would place no K/V where its index page claims the
/// whole section.
#[test]
fn a_section_the_store_lost_the_chunks_of_is_not_loaded_empty() {
    use candle_conversation::persistence::content_hash::ContentHash;

    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let conv = open_conversation(tmpdir.path());
    let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
    let declare = |lo: u64, name: &str| {
        let hash = |lo| ContentHash { lo, hi: 7 };
        conv.declare_section_stream(
            ContentAddress {
                prefix_hash: hash(lo),
                section_hash: hash(lo + 1),
            },
            name,
        )
        .unwrap()
    };
    let (held, lost) = (SectionId::new(7_801), SectionId::new(7_802));
    let (held_stream, lost_stream) = (declare(10, "held"), declare(20, "lost"));
    let seed = |section, stream| {
        seed_section_with_format(
            &conv,
            &backings,
            &device,
            section,
            stream,
            QUANT_HEAD_DIM,
            N_TOKENS_PER_TURN,
            99_000,
            None,
        )
    };
    let (held_at, lost_at) = (seed(held, held_stream), seed(lost, lost_stream));
    // Only `held`'s chunks are written; both residences name them as their
    // cold copy.
    let sealed = conv.read().section_sealed_of(held).unwrap();
    let layers = backings
        .iter()
        .zip(sealed.iter())
        .map(|(b, s)| seal_to_chunk_images(b, &device, s).unwrap())
        .collect();
    let stored = conv
        .persist_turn_chunks_capture(held_stream, &TurnChunkGrid::new(layers))
        .unwrap();
    let chunks: usize = stored.iter().map(|s| s.chunks.len()).sum();
    conv.commit_stream_through(held_stream, chunks as u64 - 1)
        .unwrap();
    conv.read().install_cold(held_at, stored.clone());
    conv.read().install_cold(lost_at, stored);
    conv.commit_persistence().unwrap();
    drop(sealed);
    assert_eq!(conv.read().demote_idle_hot(0), 2);

    let report = elevate_to_hot(
        &conv,
        &backings,
        &device,
        &mut WarmLiftRing::new().unwrap(),
        &mut ColdLoadStager::new(),
        &[held, lost],
        &[],
    )
    .unwrap();
    assert_eq!((report.cold_to_hot, report.failed), (1, 1), "{report:?}");
    let tier = |s| conv.read().section_tier_state(s).unwrap();
    assert!(tier(held).hot);
    assert!(tier(lost).cold && !tier(lost).hot, "left cold");
}

/// A section in the log: its stream, its chunks a layer, and its bytes a layer.
struct InLog {
    stream: StreamId,
    chunks: usize,
    bytes: Vec<Vec<u8>>,
}

/// Seal section `n` of `tokens` tokens, unlike any other `n`'s, and write it to the log.
fn section_in_log(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    n: u32,
    tokens: usize,
) -> InLog {
    use candle_conversation::persistence::content_hash::ContentHash;

    let hash = |hi| ContentHash { lo: n as u64, hi };
    let address = ContentAddress {
        prefix_hash: hash(1),
        section_hash: hash(2),
    };
    let stream = conv.declare_section_stream(address, "together").unwrap();
    let section = SectionId::new(9_000 + n);
    seed_section_with_format(
        conv,
        backings,
        device,
        section,
        stream,
        QUANT_HEAD_DIM,
        tokens,
        1 + n * 7_919,
        None,
    );
    let sealed = conv.read().section_sealed_of(section).unwrap();
    let layers = backings
        .iter()
        .zip(sealed.iter())
        .map(|(b, s)| seal_to_chunk_images(b, device, s).unwrap())
        .collect();
    let stored = conv
        .persist_turn_chunks_capture(stream, &TurnChunkGrid::new(layers))
        .unwrap();
    let written: usize = stored.iter().map(|s| s.chunks.len()).sum();
    conv.commit_stream_through(stream, written as u64 - 1)
        .unwrap();
    InLog {
        stream,
        chunks: sealed[0].chunks.len(),
        bytes: gather_sealed_bytes(&sealed, backings, device),
    }
}

/// **Sections loaded together are each what was stored.** Five of 1 to 40 chunks a
/// layer, a stream the log holds nothing of among them, through a buffer that takes
/// neither all of them in a run nor the longest whole: every one comes back in its
/// place with its own bytes on both layers, and the one that is not there comes back
/// with no chunk written.
#[test]
fn sections_loaded_together_are_each_what_was_stored() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let conv = open_conversation(tmpdir.path());
    let backings = make_backings_f16(&device, QUANT_HEAD_DIM);
    let stored: Vec<InLog> = [32usize, 1_280, 96, 640, 64]
        .iter()
        .enumerate()
        .map(|(n, &tokens)| section_in_log(&conv, &backings, &device, n as u32, tokens))
        .collect();
    conv.commit_persistence().unwrap();

    let mut wanted: Vec<(StreamId, usize)> = stored.iter().map(|s| (s.stream, s.chunks)).collect();
    wanted.insert(2, (StreamId::default(), 3));
    let mut loaded = conv.cold_load_sections_into_hot(
        &wanted,
        &backings,
        &device,
        &mut ColdLoadStager::with_preallocation(1 << 20),
    );
    assert_eq!(loaded.len(), 6);
    let absent = loaded.remove(2).expect("an empty stream is no failure");
    assert!(absent.iter().all(|s| s.chunks.is_empty()));
    for (n, (sealed, stored)) in loaded.into_iter().zip(&stored).enumerate() {
        let sealed = sealed.unwrap();
        assert_eq!(sealed[0].chunks.len(), stored.chunks);
        assert_section_bytes_eq(
            &stored.bytes,
            &gather_sealed_bytes(&sealed, &backings, &device),
            &format!("section {n} of a load of many"),
        );
    }
}

/// What a conversation's opening loads, one section at a time and all together: 24
/// sections of 88 chunks on each of 11 layers. Prints the milliseconds of each.
#[test]
#[ignore = "a measurement: needs the card alone"]
fn bench_sections_loaded_together() {
    const SECTIONS: u32 = 24;
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let tmpdir = tempfile::tempdir().unwrap();
    let conv = open_conversation(tmpdir.path());
    let f16 = KvFormat::Float(DType::F16);
    let backings: Vec<ChunkedKvBacking> = (0..11)
        .map(|_| {
            ChunkedKvBacking::new_with_format(
                64,
                N_KV_HEAD,
                QUANT_HEAD_DIM,
                f16,
                f16,
                &device,
                ARENA_CAPACITY,
            )
            .unwrap()
        })
        .collect();
    let stored: Vec<InLog> = (0..SECTIONS)
        .map(|n| section_in_log(&conv, &backings, &device, n, 88 * CHUNK_SIZE))
        .collect();
    conv.commit_persistence().unwrap();
    let wanted: Vec<(StreamId, usize)> = stored.iter().map(|s| (s.stream, s.chunks)).collect();
    let mib: usize = stored
        .iter()
        .flat_map(|s| &s.bytes)
        .map(Vec::len)
        .sum::<usize>()
        >> 20;
    let mut stager = ColdLoadStager::with_preallocation(64 << 20);
    for round in 0..4 {
        let t = std::time::Instant::now();
        for one in &wanted {
            conv.cold_load_sections_into_hot(
                std::slice::from_ref(one),
                &backings,
                &device,
                &mut stager,
            )
            .remove(0)
            .unwrap();
        }
        let alone = t.elapsed();
        pipeline_snapshot_and_reset();
        let t = std::time::Instant::now();
        let loaded = conv.cold_load_sections_into_hot(&wanted, &backings, &device, &mut stager);
        let together = t.elapsed();
        assert!(loaded.iter().all(Result::is_ok));
        // Where the load of them all went, in a `profile` build.
        for (name, ms, count) in pipeline_snapshot_and_reset().entries {
            println!("    {ms:8.1} ms  {count:5} x  {name}");
        }
        println!(
            "round {round}: {SECTIONS} sections, {mib} MiB: one at a time {:.1} ms, together {:.1} ms",
            alone.as_secs_f64() * 1e3,
            together.as_secs_f64() * 1e3,
        );
    }
}

#[test]
fn section_no_compress_round_trip() {
    drive_section_round_trip::<
        fn(
            &Conversation,
            &[ChunkedKvBacking],
            &Device,
            &Arc<CudaStream>,
            SectionId,
        ) -> Vec<SealedSequence>,
    >(
        "F16 no-compress",
        QUANT_HEAD_DIM,
        N_TOKENS_PER_TURN,
        None,
        None,
    );
}

/// The exact policy the disabled Phase 2.5 used: level 0 (C0), K
/// override to Q8_KS, V left to selection (which at C0 picks the
/// near-lossless candidate).  This is the only quantization path
/// sections ever take on the persist side under the production
/// configuration we'd want to re-enable.
#[test]
fn section_c0_q8ks_round_trip() {
    let quantize_fn = |conv: &Conversation,
                       backings: &[ChunkedKvBacking],
                       device: &Device,
                       copy_stream: &Arc<CudaStream>,
                       section: SectionId|
     -> Vec<SealedSequence> {
        let policy = CompressionPolicy::default().with_override_k_quant(Some(QuantFormat::Q8_KS));
        let policy = CompressionPolicy {
            compression_level: 0,
            ..policy
        };
        let hot = conv
            .read()
            .section_sealed_of(section)
            .expect("section seeded hot");
        let mut quantized_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
        let mut pinned: Option<PinnedBuf> = None;
        for (backing, seq) in backings.iter().zip(hot.iter()) {
            let mut out = quantize_sealed_in_place(
                backing,
                &[seq],
                &policy,
                device,
                copy_stream,
                &mut pinned,
            )
            .unwrap();
            assert_eq!(
                out.len(),
                1,
                "quantize_sealed_in_place: one input → one output sequence",
            );
            quantized_per_layer.push(out.remove(0));
        }
        if let Device::Cuda(d) = device {
            d.cuda_stream().synchronize().unwrap();
        }
        quantized_per_layer
    };
    drive_section_round_trip(
        "C0 + Q8_KS K override",
        QUANT_HEAD_DIM,
        N_TOKENS_PER_TURN,
        None,
        Some(quantize_fn),
    );
}

// ─────────────────────────────────────────────────────────────────────────
// Does demotion give the VRAM back?
// ─────────────────────────────────────────────────────────────────────────
//
// Every test above this line asks whether the *bytes* survive a tier
// transition. None asks whether the transition returned the memory, and the
// two are independent claims. `evict_hot_except` drops the substrate's `hot`
// handle; an arena returns to the pool only when it is **wholly** empty, and
// a chunk's GIDs are refcounted. One surviving holder pins sixteen megabytes
// while every byte assertion still passes, so a demotion that frees nothing
// is indistinguishable from one that frees everything by the measures this
// file had.
//
// That is not hypothetical. The batched gate measured `live` regions going
// 21 → 84 → 404 → 405 across configs and never falling: the weight zone was
// squeezed for the rest of the run, and both causes were holders nothing
// looked at, because nothing counted them.
//
// `arena_release_tests.rs` in candle-nn proves the *backing's* drop path on
// CPU arenas and states plainly what it cannot reach — the substrate, and a
// device pool. These two close that half: real GPU arenas, real
// `evict_from_hot`.

/// Heads and head-dim for the demotion fixture, deliberately unlike the rest
/// of the file's.
///
/// **A fixture that fits in one arena cannot observe whole-arena reclaim.**
/// The shared geometry here (2 heads × 16) makes a 4 KiB turn, so all of
/// `full_cold_warm_hot_round_trip`'s turns together sit in a single 16 MiB
/// arena that is pinned from the first write to the last drop — an arena
/// count taken across its phases never moves, and an assertion on it would
/// hold no matter what the eviction did. At 16 × 128 a chunk is 256 KiB, so
/// [`DEMOTE_TOKENS`] is an arena's worth per turn per layer and the count
/// tracks the turns.
const DEMOTE_KV_HEAD: usize = 16;
const DEMOTE_HEAD_DIM: usize = 128;
/// 64 chunks of 32 tokens — one 16 MiB arena per turn, per layer.
const DEMOTE_TOKENS: usize = 2048;
const DEMOTE_TURNS: usize = 4;

fn make_backings_demote(device: &Device) -> Vec<ChunkedKvBacking> {
    (0..N_LAYERS)
        .map(|_| {
            ChunkedKvBacking::new(
                4,
                DEMOTE_KV_HEAD,
                DEMOTE_HEAD_DIM,
                DType::BF16,
                device,
                DEMOTE_TOKENS,
            )
            .unwrap()
        })
        .collect()
}

/// Seed one turn and **end its sequence**, so the substrate's hot handle is
/// the only thing holding the chunks.
///
/// The file's other seeders leave the slot allocated. That is harmless when
/// the question is whether bytes round-trip, and fatal when the question is
/// whether memory comes back: `record_turn` *shares* the chunk GIDs rather
/// than moving them, so a live slot and the sealed snapshot are two holders
/// of one arena and no eviction could ever free it. Production ends the
/// sequence when the turn ends; so does this.
fn seed_turn_demote(
    conv: &Conversation,
    backings: &[ChunkedKvBacking],
    device: &Device,
    timeline: TimelineId,
    pattern_base: u32,
) -> TurnIndex {
    let mut sealed_per_layer: Vec<SealedSequence> = Vec::with_capacity(backings.len());
    for backing in backings {
        let slot = backing.alloc_sequence().unwrap();
        backing.ensure_for_offset(slot, 0, DEMOTE_TOKENS).unwrap();
        let total = DEMOTE_KV_HEAD * DEMOTE_TOKENS * DEMOTE_HEAD_DIM;
        let data: Vec<bf16> = (0..total)
            .map(|i| bf16::from_f32(((pattern_base as usize + i) as f32) * 0.001))
            .collect();
        let k = Tensor::from_vec(
            data,
            (1, DEMOTE_KV_HEAD, DEMOTE_TOKENS, DEMOTE_HEAD_DIM),
            &Device::Cpu,
        )
        .unwrap()
        .to_device(device)
        .unwrap();
        let v = k.clone();
        backing.write_contiguous(slot, 0, &k, &v).unwrap();
        backing.set_len(slot, DEMOTE_TOKENS);
        sealed_per_layer.push(backing.record_turn(slot).unwrap());
        backing.free_sequence(slot).unwrap();
    }
    let block_end = (DEMOTE_TOKENS / CHUNK_SIZE) as u64;
    let idx = conv
        .record_turn(
            timeline,
            Role::User,
            candle_conversation::substrate::TurnPartWrite {
                token_count: DEMOTE_TOKENS,
                block_end,
                sealed_gpu: Some(Arc::new(sealed_per_layer)),
                ..Default::default()
            },
            |seqs| Ok(seqs.to_vec()),
        )
        .unwrap();
    let ids: Vec<u32> = (0..DEMOTE_TOKENS as u32).collect();
    conv.persist_tokens_only(turn_stream_id(timeline.raw(), idx.0), &ids)
        .unwrap();
    idx
}

/// **GPU** arenas held across every layer.
///
/// `arena_count()` is the obvious counter and the wrong one: it counts every
/// arena in the backing's storage, GPU and CPU alike, and a warm CPU arena is
/// precisely what a successful demotion *creates*. Measured against it, a
/// working hot→warm transition reports a leak of the memory it just moved.
/// `gpu_arena_class_stats` filters on `ArenaLocation::Gpu`, which is the side
/// the question is about.
///
/// `ChunkedKvBacking::new` gives each backing its own `ChunkGidPool`, so this
/// reads exactly this test's arenas — no other test in the binary can move
/// it, and the reading is safe to assert on while they run alongside.
fn gpu_arenas(backings: &[ChunkedKvBacking]) -> usize {
    backings
        .iter()
        .map(|b| b.gpu_arena_class_stats().total_arenas())
        .sum()
}

/// Bytes in **occupied** GPU slots — the direct reading of "is anything still
/// holding this". Falls the moment the last holder of a chunk goes away,
/// whether or not the arena around it has been handed back yet, which is what
/// separates "the tier let go" from "the pool released the allocation".
fn gpu_live_bytes(backings: &[ChunkedKvBacking]) -> usize {
    backings
        .iter()
        .map(|b| b.gpu_arena_class_stats().total_live_bytes())
        .sum()
}

/// The cheap half of compaction — return arenas that are wholly empty. This
/// is what the scheduler's pressure path runs, so it is what the test runs.
fn release_empty(backings: &[ChunkedKvBacking]) {
    for b in backings {
        b.release_empty_arenas().unwrap();
    }
}

struct DemoteFixture {
    /// Held for the test's lifetime: the redo log lives under it.
    _tmpdir: tempfile::TempDir,
    conv: Conversation,
    backings: Vec<ChunkedKvBacking>,
    timeline: TimelineId,
    turn_keys: Vec<TurnKey>,
    /// GPU arenas held before anything was seeded.
    base: usize,
    /// GPU bytes occupied before anything was seeded.
    base_live: usize,
    /// GPU arenas held with every turn hot+warm — what demotion must give back.
    resident: usize,
    /// GPU bytes occupied with every turn hot+warm.
    resident_live: usize,
}

/// [`DEMOTE_TURNS`] turns, seeded and driven through one full persistence
/// pass so every one is hot+warm+cold.
///
/// The warm copy is not incidental: `evict_hot_except` only evicts a
/// residence that has one, so a fixture that skipped the persistence pass
/// would evict nothing and both tests below would be measuring an eviction
/// that never happened.
///
/// The test's thread stands where the scheduler's does: it owns the device's
/// frees ([`own_device_frees`]), so a hot copy dropped here is freed here, and
/// one the persistence thread lets go waits in the reclaim queue until the
/// test drains it ([`drain_reclaimed`]), as a wave boundary does.
fn demote_fixture(device: &Device) -> DemoteFixture {
    own_device_frees();
    let tmpdir = tempfile::tempdir().unwrap();
    let dir = tmpdir.path().to_path_buf();
    let conv = open_conversation(&dir);
    let backings = make_backings_demote(device);

    let layer_id = LayerId::from_raw(1).unwrap();
    let group_id = GroupId::from_raw(1).unwrap();
    let timeline = TimelineAllocator::new().next();
    conv.register_timeline(timeline, layer_id, group_id);

    let base = gpu_arenas(&backings);
    let base_live = gpu_live_bytes(&backings);

    let turn_keys: Vec<TurnKey> = (0..DEMOTE_TURNS)
        .map(|i| {
            let idx = seed_turn_demote(
                &conv,
                &backings,
                device,
                timeline,
                1000 + (i as u32) * 1_000_000,
            );
            TurnKey::new(timeline, idx)
        })
        .collect();

    // Spawn → shutdown drains exactly one pass, as in the round-trip test.
    let persist = PersistenceThread::spawn(
        conv.clone(),
        Arc::new(backings.clone()),
        device.clone(),
        None,
        WarmLedger::new().join(),
    );
    persist.shutdown();
    for &key in &turn_keys {
        let st = turn_state(&conv, key);
        assert!(
            st.hot && st.warm,
            "a turn must be hot+warm before evict_hot_except will consider it, \
             got {st:?} — the fixture would be measuring a no-op eviction"
        );
    }

    // Measured after the persistence pass, because that is the state demotion
    // acts on, and the guard has to describe the arenas actually at risk.
    let resident = gpu_arenas(&backings);
    let resident_live = gpu_live_bytes(&backings);
    assert!(
        resident - base >= 3,
        "the fixture holds {} GPU arena(s) over its {base} baseline — too few \
         for whole-arena reclaim to be under test at all",
        resident - base
    );

    DemoteFixture {
        _tmpdir: tmpdir,
        conv,
        backings,
        timeline,
        turn_keys,
        base,
        base_live,
        resident,
        resident_live,
    }
}

/// **The claim the whole tier system rests on: a turn that leaves the hot
/// tier gives its VRAM back.**
///
/// Every turn is demoted, so nothing is hot, so every arena is wholly empty
/// and must be reclaimable. A failure here means the hot tier let go of the
/// substrate handle but not of the memory — which is invisible to every
/// other test in this file, and is what squeezes the weight zone shut over a
/// long run.
#[test]
fn demoting_every_turn_returns_its_vram() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let f = demote_fixture(&device);

    let purged = evict_from_hot(&f.conv, &[], &[]);
    assert_eq!(
        purged.count, DEMOTE_TURNS,
        "an empty keep-set should demote every turn"
    );
    drain_reclaimed();
    for &key in &f.turn_keys {
        let st = turn_state(&f.conv, key);
        assert!(!st.hot && st.warm, "post-demotion {key:?} is {st:?}");
    }

    // Nothing holds a GPU chunk any more. This is the claim about the *tier*,
    // and it holds whether or not the pool has handed the arenas back yet.
    let live_after = gpu_live_bytes(&f.backings);
    assert_eq!(
        live_after, f.base_live,
        "every turn was demoted and {live_after} byte(s) of GPU slots are \
         still occupied (baseline {}) — the hot tier released the substrate \
         handle but something else is still holding the chunks",
        f.base_live
    );

    // A separate claim: the emptied arenas are given back, not merely left on
    // a free list. Whole-arena reclaim is what returns a region to the weight
    // zone, so an implementation that emptied every slot and released no arena
    // would satisfy the assertion above and still squeeze the partition shut.
    //
    // At most the baseline, not exactly it: the baseline's own arenas are
    // empty too (nothing occupied them, `base_live` is their occupancy), and
    // the sweep may give those back as well. What may not happen is an arena
    // the turns held standing past the sweep.
    release_empty(&f.backings);
    let after = gpu_arenas(&f.backings);
    assert!(
        after <= f.base,
        "every GPU slot is free, yet {} of the {} arena(s) the turns held were \
         not released ({after} standing, {} at baseline)",
        after.saturating_sub(f.base),
        f.resident - f.base,
        f.base
    );
}

/// **A kept turn keeps its memory** — so the test above is measuring the
/// eviction and not merely the passage of time.
///
/// Without this pair, `demoting_every_turn_returns_its_vram` would pass just
/// as happily against an implementation that dropped every arena on any
/// `evict_from_hot` call with the keep-set ignored. Here one turn is named:
/// its arenas must survive, the other three must not, and its bytes must
/// still read back exactly — a reclaim that freed the wrong arena would
/// otherwise show up only as corruption much later.
#[test]
fn a_kept_turn_keeps_its_vram_while_the_rest_comes_back() {
    let _persist = persistence_serial();
    let Some(device) = cuda_device_or_skip() else {
        return;
    };
    let f = demote_fixture(&device);

    let keep = f.turn_keys[0];
    let kept_bytes = snapshot_turn_bytes(&f.conv, &f.backings, &device, f.timeline, keep.index);

    let purged = evict_from_hot(&f.conv, &[], &[keep]);
    assert_eq!(
        purged.count,
        DEMOTE_TURNS - 1,
        "every turn but the kept one should have been demoted"
    );
    drain_reclaimed();

    release_empty(&f.backings);

    let live_after = gpu_live_bytes(&f.backings);
    assert!(
        live_after > f.base_live,
        "the kept turn is still hot, so its chunks must still occupy GPU \
         slots — but occupancy fell all the way back to its {} byte baseline, \
         so the keep-set is not being honoured",
        f.base_live
    );
    assert!(
        live_after < f.resident_live,
        "{live_after} of {} occupied byte(s) survived a demotion of every turn \
         but one — the demoted turns did not give their memory back",
        f.resident_live
    );
    // Stated as occupancy and not as an arena count on purpose: whether the
    // survivor's chunks need an arena beyond the protected baseline is a
    // question about how the pool packed them, not about whether the keep-set
    // was honoured, and asserting the count would make this test fail on a
    // pool that packed *better*.

    assert!(
        turn_state(&f.conv, keep).hot,
        "the kept turn stays hot through the demotion"
    );
    assert_eq!(
        snapshot_turn_bytes(&f.conv, &f.backings, &device, f.timeline, keep.index),
        kept_bytes,
        "the kept turn's bytes changed while its neighbours were reclaimed — \
         the release freed an arena the survivor was still using"
    );
}
