//! A write outside the decode kernel leaves the cached decode slot buffer
//! current.
//!
//! The decode kernel keeps its slot buffer's writer length right on the device,
//! one commit per token, and the next decode reuses the buffer as it stands. A
//! prefill or a speculative verify block writes through the prefill kernel and
//! commits on the host only. Before `KvCache::commit_written_tokens` those
//! commits left the buffer's lengths short, the next decode wrote its token at
//! the stale slot, and the slot the host counted was never written — the NaN in
//! the MTP draft head's KV layer.
//!
//! Each case reads the lengths back from the device, because the host state was
//! always right: the whole defect was the device disagreeing with it.
#![cfg(feature = "cuda")]

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use candle::cuda_backend::cudarc::driver::result::{memcpy_dtod_async, memcpy_htod_async};
use candle::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
use candle::{DType, Device, Tensor};

use super::stream_gate::StreamGate;
use crate::kv_cache::arena_table::N_PALETTE;
use crate::kv_cache::chunked::gid_pool::ChunkGid;
use crate::kv_cache::chunked::gpu_test_lock::gpu_serial;
use crate::kv_cache::chunked::meta_pool::MetaGid;
use crate::kv_cache::chunked::SealedSequence;
use crate::kv_cache::{ChunkedKvBacking, DecodeGpuChunkSyncStats, DecodeTable, KvCache, KvFormat};

const N_KV_HEAD: usize = 2;
const HEAD_DIM: usize = 32;
const SLICE_BYTES: usize = 16;

/// A CUDA backing with one sequence and a `KvCache` over it.
fn setup(dev: &Device) -> (ChunkedKvBacking, KvCache, usize) {
    let backing = ChunkedKvBacking::new(1, N_KV_HEAD, HEAD_DIM, DType::F16, dev, 256).unwrap();
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 256);
    cache.set_chunked_backing(&backing, seq, None).unwrap();
    (backing, cache, seq)
}

/// Write `n` tokens at `offset` the way a prefill does — outside the decode
/// kernel — and commit them.
fn write_outside_decode(cache: &mut KvCache, dev: &Device, offset: usize, n: usize) {
    KvCache::ensure_chunked_capacity_batch(&mut [&mut *cache], &[offset], n).unwrap();
    let kv = Tensor::ones((1, N_KV_HEAD, n, HEAD_DIM), DType::F16, dev).unwrap();
    cache.chunked_write_kv(offset, &kv, &kv).unwrap();
    cache.commit_written_tokens(offset, n).unwrap();
}

/// Write `n` tokens of KV at `offset` without committing them. The tensor is
/// returned so it outlives the caller's next steps: freeing it inside a region
/// the caller times could synchronise the device, and that wait would be read as
/// the code under test's.
fn write_kv_ahead(cache: &mut KvCache, dev: &Device, offset: usize, n: usize) -> Tensor {
    KvCache::ensure_chunked_capacity_batch(&mut [&mut *cache], &[offset], n).unwrap();
    let kv = Tensor::ones((1, N_KV_HEAD, n, HEAD_DIM), DType::F16, dev).unwrap();
    cache.chunked_write_kv(offset, &kv, &kv).unwrap();
    kv
}

/// What a decode step at `offset` would read: sync the slot buffer the way the
/// decode metadata build does (ensure the write chunk, then reuse or rebuild),
/// and return every slice's `len` as the device holds it.
fn device_lens(dev: &Device, backing: &ChunkedKvBacking, seq: usize, offset: usize) -> Vec<u16> {
    let (ptr, n_slices) = live_slot(backing, seq, offset);
    read_lens(dev, ptr, n_slices)
}

/// The live slot buffer a decode step at `offset` would read — its device
/// pointer and slice count — synced the way the decode metadata build does.
fn live_slot(backing: &ChunkedKvBacking, seq: usize, offset: usize) -> (u64, usize) {
    backing.ensure_for_offset(seq, offset, 1).unwrap();
    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, _, _) = backing
        .sync_decode_gpu_chunks(&[(seq, offset)], &info, &generation)
        .unwrap();
    let (ptr, n_slices, _) = ptrs[0];
    (ptr, n_slices as usize)
}

/// Every slice's `len` as the device holds it at `ptr`.
fn read_lens(dev: &Device, ptr: u64, n_slices: usize) -> Vec<u16> {
    let Device::Cuda(cuda) = dev else {
        unreachable!("a CUDA test");
    };
    let len = n_slices * SLICE_BYTES;
    let stream = cuda.cuda_stream();
    // SAFETY: `ptr` is a live slot buffer holding `n_slices` 16-byte slice
    // headers.
    let view: CudaSlice<u8> = unsafe { stream.upgrade_device_ptr::<u8>(ptr, len) };
    let host = cuda.memcpy_dtov(&view).unwrap();
    // A borrow of the buffer, not an owner: dropping it would free the slot.
    std::mem::forget(view);
    slice_lens(&host)
}

/// The `len` field (bytes 2..4) of each 16-byte slice header in `bytes`.
fn slice_lens(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(SLICE_BYTES)
        .map(|s| u16::from_le_bytes([s[2], s[3]]))
        .collect()
}

/// A block that fits the writer chunk: the reused buffer's writer length must
/// count it. Before the fix the device still said 8.
#[test]
fn a_write_that_fits_the_writer_chunk_is_counted_on_the_device() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    // A decode step builds the live buffer from the host state.
    assert_eq!(device_lens(&dev, &backing, seq, 8)[0], 8);

    // A verify block: 4 tokens through the prefill kernel, committed on the host.
    write_outside_decode(&mut cache, &dev, 8, 4);
    assert_eq!(
        device_lens(&dev, &backing, seq, 12)[0],
        12,
        "the next decode reuses the buffer, so its writer length must already count \
         the 4 tokens committed outside the decode kernel"
    );
}

/// A block that spills into the next chunk, over a buffer re-validated at the
/// old lengths after that chunk was pushed. Both the filled predecessor and the
/// new writer must read their true lengths; before the fix they read
/// `[30, 0]`.
#[test]
fn a_write_that_spills_into_the_next_chunk_is_counted_in_both() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 30);
    assert_eq!(device_lens(&dev, &backing, seq, 30)[0], 30);

    // Room for the spill is claimed, and a metadata build re-validates the
    // buffer at the pre-commit lengths before the block is written.
    KvCache::ensure_chunked_capacity_batch(&mut [&mut cache], &[30], 4).unwrap();
    assert_eq!(device_lens(&dev, &backing, seq, 30), vec![30, 0]);

    let kv = Tensor::ones((1, N_KV_HEAD, 4, HEAD_DIM), DType::F16, &dev).unwrap();
    cache.chunked_write_kv(30, &kv, &kv).unwrap();
    cache.commit_written_tokens(30, 4).unwrap();
    assert_eq!(
        device_lens(&dev, &backing, seq, 34),
        vec![32, 2],
        "a spill changes the full predecessor's length too, which a writer-slice \
         patch alone would leave stale"
    );
}

/// The latent wave commits at the backing rather than through a `KvCache`:
/// `set_len`, then `mark_decode_writer_stale`, with no block length in hand.
/// The sync after that mark must therefore cover a spill on its own —
/// re-serialising the whole writer region, the filled predecessor as well as
/// the new writer — and not patch the new writer while the full predecessor
/// still reads 30.
#[test]
fn a_backing_mark_after_a_spill_counts_both_chunks() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 30);
    backing.ensure_for_offset(seq, 30, 4).unwrap();
    assert_eq!(device_lens(&dev, &backing, seq, 30), vec![30, 0]);

    let kv = Tensor::ones((1, N_KV_HEAD, 4, HEAD_DIM), DType::F16, &dev).unwrap();
    cache.chunked_write_kv(30, &kv, &kv).unwrap();
    backing.set_len(seq, 34);
    backing.mark_decode_writer_stale(&[(seq, 0)]).unwrap();
    assert_eq!(
        device_lens(&dev, &backing, seq, 34),
        vec![32, 2],
        "the writer moved to the next chunk, so the buffer's other slices are stale too"
    );
}

/// A commit touches no device bytes. The cached buffer keeps its pre-commit
/// lengths until the next sync, which re-serialises the writer region before
/// handing the buffer — the same buffer, at the same pointer — to its reader.
/// So a prefill layer's commit costs the stream nothing, and whatever was
/// queued against the buffer before it reads what it was queued against.
#[test]
fn a_commit_leaves_the_buffer_to_the_next_sync() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    let (ptr, n_slices) = live_slot(&backing, seq, 8);
    let kv = write_kv_ahead(&mut cache, &dev, 8, 4);
    cache.commit_written_tokens(8, 4).unwrap();
    dev.synchronize().unwrap();
    assert_eq!(
        read_lens(&dev, ptr, n_slices),
        vec![8],
        "the commit wrote the device buffer; only the next sync may"
    );
    assert_eq!(live_slot(&backing, seq, 12), (ptr, n_slices));
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![12]);
    drop(kv);
}

/// Set slice `slice`'s `len` in the live slot buffer at `ptr` on the device —
/// what the decode kernel's own write-length commit does for its token.
fn commit_on_device(dev: &Device, ptr: u64, slice: usize, len: u16) {
    let Device::Cuda(cuda) = dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    let at = ptr + (slice * SLICE_BYTES + 2) as u64;
    // SAFETY: `at` is the two-byte `len` field of a live slot buffer's slice
    // header, and the host bytes outlive the copy (synchronised below).
    unsafe {
        memcpy_htod_async(at, &len.to_le_bytes(), stream.cu_stream()).unwrap();
    }
    dev.synchronize().unwrap();
}

/// **A rolled-back decode leaves the device's writer length where the host
/// stands.** The decode kernel commits its token's length on the device, and
/// the host counts the token only once the step has run. A forward that failed
/// after its decode attention ran — a cold expert given up later in the sweep —
/// has the device one token ahead of a host that never moved, so the rollback's
/// cut to the host's own length found nothing to trim and marked nothing. The
/// retry reused the buffer, attended the failed attempt's token past the host's
/// length, and on WhiteWorld that token was NaN at every layer after the
/// given-up expert (2026-11-22, layers 19 and 7).
#[test]
fn a_rolled_back_decode_brings_the_device_length_back_to_the_host() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    let (ptr, n_slices) = live_slot(&backing, seq, 8);
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![8]);

    // The failed forward's decode kernel committed its token on the device.
    commit_on_device(&dev, ptr, 0, 9);
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![9]);

    cache.rollback_to_offset(8).unwrap();
    assert_eq!(
        device_lens(&dev, &backing, seq, 8),
        vec![8],
        "the retry must read the host's length, not the failed attempt's"
    );
}

/// A slot-state buffer whose last upload went through pinned staging fences that
/// upload before the slot changes hands — and when that happens inside a
/// recording wave, the fence must pause the recording first. Querying the
/// upload's event on the capturing thread invalidates the whole capture, which
/// surfaced on Flash-Next's four-sequence gate as
/// `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` at the end of a draft walk: the
/// prompt's rebuilds had overflowed the wave's ring into staging, and a mutation
/// inside the walk cleared the buffer.
#[test]
fn a_fence_inside_a_recording_wave_leaves_the_capture_intact() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let Device::Cuda(cuda) = &dev else {
        unreachable!("a CUDA test");
    };
    let (backing, mut cache, seq) = setup(&dev);

    // Outside any wave, a block re-gid — the cold-load and quantize-swap
    // refresh, which uploads on its own rather than through a sync's batch — so
    // its upload is staged and leaves an event.
    write_outside_decode(&mut cache, &dev, 0, 8);
    live_slot(&backing, seq, 8);
    let fmts = vec![KvFormat::Float(DType::F16); N_KV_HEAD * N_PALETTE];
    backing
        .alloc_sealed_block(
            seq,
            0,
            &fmts,
            &fmts,
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        )
        .unwrap();

    let capture = cuda.begin_wave_capture().unwrap();
    cuda.record_launches().unwrap();
    // Across the 32-token boundary — an extend, recorded into the wave — and
    // then a structural mutation, so the buffer clears and fences the staged
    // upload while the wave records.
    let kv = write_kv_ahead(&mut cache, &dev, 8, 30);
    cache.commit_written_tokens(8, 30).unwrap();
    backing.invalidate_decode_slot(seq);
    let (ptr, n_slices) = live_slot(&backing, seq, 38);
    capture.finish().unwrap();

    dev.synchronize().unwrap();
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![32, 6]);
    drop(kv);
}

/// The harness first: work enqueued behind a closed [`StreamGate`] does not
/// complete until the gate opens. Every test below that reads "the host did not
/// wait" off an event behind the gate depends on it.
#[test]
fn a_closed_gate_holds_the_work_behind_it() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let Device::Cuda(cuda) = &dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    dev.synchronize().unwrap();

    let gate = StreamGate::close_on(&stream);
    let behind = stream.context().new_event(None).unwrap();
    behind.record(&stream).unwrap();
    thread::sleep(Duration::from_millis(20));
    let held = !behind.is_complete();
    gate.open();
    dev.synchronize().unwrap();
    assert!(
        held,
        "work enqueued behind a closed gate completed before it opened"
    );
    assert!(behind.is_complete());
}

/// **A queued upload keeps its bytes, and the next commit and sync do not
/// wait for it.**
///
/// A prefill commits each layer's tokens while that layer's slot-state upload
/// is still queued behind the attention kernel — and that kernel must read the
/// pre-commit lengths. So neither a commit nor the sync that uploads its
/// lengths may rewrite the bytes a queued upload will carry, nor hold the host
/// until it has run: the first hands the kernel lengths from its future, the
/// second stops the host running ahead of the GPU at every layer of every
/// prefill.
///
/// A gate is closed across the stream; a first commit's sync queues its upload
/// behind it; a device copy of the slot queues behind the upload — the reader
/// that must see the first commit's lengths — and a second commit and sync
/// follow at once.
#[test]
fn a_queued_upload_keeps_its_bytes_and_the_next_sync_does_not_wait() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let Device::Cuda(cuda) = &dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    let (ptr, n_slices) = live_slot(&backing, seq, 8);
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![8]);
    let bytes = n_slices * SLICE_BYTES;
    // SAFETY: fully overwritten by the copy below before anything reads it.
    let probe: CudaSlice<u8> = unsafe { stream.alloc::<u8>(bytes) }.unwrap();
    // The KV both commits cover is written first: only the commits run behind
    // the gate, so an allocation or a free the write makes cannot stand in for
    // the commit under test.
    let kv = write_kv_ahead(&mut cache, &dev, 8, 8);
    dev.synchronize().unwrap();

    let gate = StreamGate::close_on(&stream);
    // The first commit; its sync queues the upload behind the gate.
    let t0 = Instant::now();
    cache.commit_written_tokens(8, 4).unwrap();
    assert_eq!(live_slot(&backing, seq, 12), (ptr, n_slices));
    let first_commit = t0.elapsed();
    {
        let (probe_ptr, _record) = probe.device_ptr(&stream);
        // SAFETY: both ranges are live device allocations of `bytes` bytes,
        // and the copy is ordered on the stream every slot-state upload uses.
        unsafe { memcpy_dtod_async(probe_ptr, ptr, bytes, stream.cu_stream()) }.unwrap();
    }
    // The second commit and sync, at once.
    let t0 = Instant::now();
    cache.commit_written_tokens(12, 4).unwrap();
    assert_eq!(live_slot(&backing, seq, 16), (ptr, n_slices));
    let second_commit = t0.elapsed();

    gate.open();
    dev.synchronize().unwrap();
    drop(kv);
    assert_eq!(
        slice_lens(&cuda.memcpy_dtov(&probe).unwrap()),
        vec![12],
        "the upload queued by the first commit carried the second commit's bytes"
    );
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![16]);
    // Work behind the closed gate cannot run until the gate opens or times
    // out, so a commit that waits for it takes the gate's whole timeout; one
    // that does not returns in microseconds.
    assert!(
        first_commit < StreamGate::TIMEOUT / 4 && second_commit < StreamGate::TIMEOUT / 4,
        "a commit and its sync held the host (first {first_commit:?}, second \
         {second_commit:?}) — they waited for work the closed gate holds for up to {:?}",
        StreamGate::TIMEOUT
    );
}

/// Three syncs' uploads queued behind unfinished work, a reader behind each of
/// the first two: every batched upload carries the bytes its sync packed into
/// the staging generation, so every reader sees exactly the lengths its sync
/// issued, and the last sync lands its own.
#[test]
fn every_queued_upload_keeps_its_bytes_when_both_staging_buffers_are_in_flight() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let Device::Cuda(cuda) = &dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    let (ptr, n_slices) = live_slot(&backing, seq, 8);
    let bytes = n_slices * SLICE_BYTES;
    // SAFETY: each is fully overwritten by its copy below before anything reads
    // it.
    let probes: Vec<CudaSlice<u8>> = (0..2)
        .map(|_| unsafe { stream.alloc::<u8>(bytes) }.unwrap())
        .collect();
    // Only the commits run behind the gate (see the test above).
    let kv = write_kv_ahead(&mut cache, &dev, 8, 12);
    dev.synchronize().unwrap();

    let gate = StreamGate::close_on(&stream);
    for (probe, offset) in probes.iter().zip([8, 12]) {
        cache.commit_written_tokens(offset, 4).unwrap();
        assert_eq!(live_slot(&backing, seq, offset + 4), (ptr, n_slices));
        let (probe_ptr, _record) = probe.device_ptr(&stream);
        // SAFETY: both ranges are live device allocations of `bytes` bytes,
        // and the copy is ordered on the stream every slot-state upload uses.
        unsafe { memcpy_dtod_async(probe_ptr, ptr, bytes, stream.cu_stream()) }.unwrap();
    }
    // The gate opens from another thread while the third sync queues its own
    // upload behind the first two.
    let opener = gate.open_after(Duration::from_millis(200));
    cache.commit_written_tokens(16, 4).unwrap();
    assert_eq!(live_slot(&backing, seq, 20), (ptr, n_slices));
    opener.join().unwrap();

    dev.synchronize().unwrap();
    drop(kv);
    let seen: Vec<Vec<u16>> = probes
        .iter()
        .map(|p| slice_lens(&cuda.memcpy_dtov(p).unwrap()))
        .collect();
    assert_eq!(seen, vec![vec![12], vec![16]]);
    assert_eq!(read_lens(&dev, ptr, n_slices), vec![20]);
}

/// The batched prefill commits a layer's whole batch at once. Every sequence in
/// it must come out counted on the device, exactly as a commit per sequence
/// would leave it.
#[test]
fn a_batch_commit_counts_every_sequence_on_the_device() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let backing = ChunkedKvBacking::new(2, N_KV_HEAD, HEAD_DIM, DType::F16, &dev, 256).unwrap();
    let seqs = [
        backing.alloc_sequence().unwrap(),
        backing.alloc_sequence().unwrap(),
    ];
    let mut caches = seqs.map(|seq| {
        let mut cache = KvCache::new(2, 256);
        cache.set_chunked_backing(&backing, seq, None).unwrap();
        cache
    });
    for (cache, &seq) in caches.iter_mut().zip(seqs.iter()) {
        write_outside_decode(cache, &dev, 0, 8);
        assert_eq!(device_lens(&dev, &backing, seq, 8)[0], 8);
    }

    // A verify block on both sequences, committed together.
    let [c0, c1] = &mut caches;
    let mut batch = [c0, c1];
    KvCache::ensure_chunked_capacity_batch(&mut batch, &[8, 8], 4).unwrap();
    let kv = Tensor::ones((1, N_KV_HEAD, 4, HEAD_DIM), DType::F16, &dev).unwrap();
    for cache in batch.iter_mut() {
        cache.chunked_write_kv(8, &kv, &kv).unwrap();
    }
    KvCache::commit_written_tokens_batch(&mut batch, &[8, 8], &[4, 4]).unwrap();

    for &seq in &seqs {
        assert_eq!(
            device_lens(&dev, &backing, seq, 12)[0],
            12,
            "sequence {seq}: the reused buffer must count the batch-committed block"
        );
    }
}

/// One batch commit names sequences by batch index in ONE backing's table, so
/// a cache on another backing is refused rather than looked up in the wrong
/// table and left stale.
#[test]
fn a_batch_commit_across_backings_is_refused() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (_b0, mut c0, _) = setup(&dev);
    let (_b1, mut c1, _) = setup(&dev);
    let err = KvCache::commit_written_tokens_batch(&mut [&mut c0, &mut c1], &[0, 0], &[0, 0])
        .expect_err("caches on two backings must not commit as one batch");
    assert!(
        err.to_string().contains("different chunked backing"),
        "{err}"
    );
}

/// A writer boundary that moves between a commit and the sync — a
/// `seal_writer_boundary`, a truncate's clamp — must not shrink
/// the region the sync re-serialises: the commit filled chunks from the
/// boundary as it stood then. Here a spill fills chunk 0 and starts chunk 1,
/// and the boundary is then sealed past both. The moved boundary marks the
/// buffer itself, so the sync extends — from the first chunk the commit
/// filled, which it folds in.
#[test]
fn a_boundary_moved_after_a_commit_does_not_shrink_the_resync() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 30);
    KvCache::ensure_chunked_capacity_batch(&mut [&mut cache], &[30], 4).unwrap();
    assert_eq!(device_lens(&dev, &backing, seq, 30), vec![30, 0]);
    let kv = write_kv_ahead(&mut cache, &dev, 30, 4);
    cache.commit_written_tokens(30, 4).unwrap();
    backing.seal_writer_boundary(seq).unwrap();

    // Synced directly: an ensure would push a fresh writer past the sealed
    // boundary and rebuild the buffer, hiding the region under test.
    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, _, stats) = backing
        .sync_decode_gpu_chunks(&[(seq, 34)], &info, &generation)
        .unwrap();
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 2),
        "the sync rebuilt the buffer, or extended from past the commit's first chunk"
    );
    assert_eq!(
        read_lens(&dev, ptrs[0].0, ptrs[0].1 as usize),
        vec![32, 2],
        "the sync re-serialised from the moved boundary and left the chunk the \
         commit filled at its pre-commit length"
    );
    drop(kv);
}

/// The wave metadata build reads through `sync_decode_gpu_chunks_snapshot`: a
/// snapshot row gets an immutable copy of the slot state, and that copy must be
/// taken after the marked writer region is re-serialised. The snapshot sets the
/// write chunk's length from the offset itself, so it is the filled
/// predecessor of a spill that tells the two apart.
#[test]
fn a_snapshot_after_a_commit_carries_the_committed_lengths() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 30);
    KvCache::ensure_chunked_capacity_batch(&mut [&mut cache], &[30], 4).unwrap();
    assert_eq!(device_lens(&dev, &backing, seq, 30), vec![30, 0]);
    let kv = write_kv_ahead(&mut cache, &dev, 30, 4);
    cache.commit_written_tokens(30, 4).unwrap();

    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, _) = backing
        .sync_decode_gpu_chunks_snapshot(&[(seq, 34)], &info, &generation, &[true])
        .unwrap();
    // The generation's copies reach the device on a submit; read behind one
    // and a device sync, as a launch against them would.
    let flush = generation.alloc(8).unwrap();
    generation.submit_resident(flush).unwrap();
    dev.synchronize().unwrap();
    assert_eq!(
        read_lens(&dev, ptrs[0].0, ptrs[0].1 as usize),
        vec![32, 2],
        "the snapshot was copied before the marked writer region was re-serialised"
    );
    drop(generation);
    drop(kv);
}

/// One slice header as the device holds it, `(offset, len, rope, kvheads_ptr)`,
/// and the record its pointer names.
#[derive(Debug, PartialEq)]
struct Entry {
    offset: u16,
    len: u16,
    rope: u32,
    record: Vec<u8>,
}

/// Every entry of the slot at `ptr` as the device holds it, each record read
/// through its own header's pointer, so two buffers in different slots compare
/// equal exactly when they describe the same KV.
fn slot_image(dev: &Device, ptr: u64, n_slices: usize, rec_bytes: usize) -> Vec<Entry> {
    let Device::Cuda(cuda) = dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    let read = |at: u64, len: usize| -> Vec<u8> {
        // SAFETY: `at` lies in a live slot buffer and `len` bytes from it are
        // inside the entry or record being read.
        let view: CudaSlice<u8> = unsafe { stream.upgrade_device_ptr::<u8>(at, len) };
        let host = cuda.memcpy_dtov(&view).unwrap();
        // A borrow of the buffer, not an owner: dropping it would free the slot.
        std::mem::forget(view);
        host
    };
    read(ptr, n_slices * SLICE_BYTES)
        .chunks_exact(SLICE_BYTES)
        .map(|h| {
            let kvheads = u64::from_le_bytes(h[8..16].try_into().unwrap());
            Entry {
                offset: u16::from_le_bytes([h[0], h[1]]),
                len: u16::from_le_bytes([h[2], h[3]]),
                rope: u32::from_le_bytes(h[4..8].try_into().unwrap()),
                record: read(kvheads, rec_bytes),
            }
        })
        .collect()
}

/// The bytes of one inline record: the distance between two consecutive
/// entries' records, which a float backing serialises side by side.
fn inline_record_bytes(dev: &Device, ptr: u64) -> usize {
    let Device::Cuda(cuda) = dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    // SAFETY: the slot holds at least two 16-byte headers.
    let view: CudaSlice<u8> = unsafe { stream.upgrade_device_ptr::<u8>(ptr, 2 * SLICE_BYTES) };
    let h = cuda.memcpy_dtov(&view).unwrap();
    std::mem::forget(view);
    let p0 = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let p1 = u64::from_le_bytes(h[24..32].try_into().unwrap());
    assert!(p1 > p0, "two inline records, in entry order");
    (p1 - p0) as usize
}

/// Sync the slot a decode step at `offset` reads, the way the decode metadata
/// build does — ensure the write chunk, which pushes a fresh writer at a
/// boundary, then sync — returning its pointer, count and how it was brought up
/// to date.
fn sync_at(
    backing: &ChunkedKvBacking,
    seq: usize,
    offset: usize,
) -> (u64, usize, DecodeGpuChunkSyncStats) {
    backing.ensure_for_offset(seq, offset, 1).unwrap();
    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, _, stats) = backing
        .sync_decode_gpu_chunks(&[(seq, offset)], &info, &generation)
        .unwrap();
    (ptrs[0].0, ptrs[0].1 as usize, stats)
}

/// **A 32-token boundary extends the buffer in place, to the bytes a rebuild
/// writes.** A sequence decoded across seven boundaries, synced after every
/// block of eight tokens, rebuilds once — its first sync — and extends at each
/// boundary into the same slot; then the buffer, entry for entry and record for
/// record, is what a rebuild from the host state writes.
#[test]
fn a_chunk_boundary_extends_the_buffer_to_a_rebuilds_bytes() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    let (ptr, n, stats) = sync_at(&backing, seq, 8);
    assert_eq!((n, stats.rebuilds, stats.extends), (1, 1, 0));

    let (mut rebuilds, mut extends, mut entries) = (0, 0, 0);
    for offset in (8..240).step_by(8) {
        write_outside_decode(&mut cache, &dev, offset, 8);
        let (p, _, stats) = sync_at(&backing, seq, offset + 8);
        assert_eq!(p, ptr, "offset {offset}: the buffer left its slot");
        rebuilds += stats.rebuilds;
        extends += stats.extends;
        entries += stats.extend_entries;
    }
    assert_eq!(
        (rebuilds, extends, entries),
        (0, 7, 14),
        "every boundary from 32 to 224 extends — the filled writer and the \
         fresh one, two entries each; none rebuilds"
    );

    let (ptr, n, _) = sync_at(&backing, seq, 240);
    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    let expected: Vec<(u16, u16, u32)> = (0..8)
        .map(|i| (0, if i < 7 { 32 } else { 16 }, 32 * i))
        .collect();
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        expected
    );

    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_at(&backing, seq, 240);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// [`sync_at`] through the decode metadata build's own sync, the live-pointer
/// rows of `sync_decode_gpu_chunks_snapshot`.
fn sync_metadata_at(
    backing: &ChunkedKvBacking,
    seq: usize,
    offset: usize,
) -> (u64, usize, DecodeGpuChunkSyncStats) {
    backing.ensure_for_offset(seq, offset, 1).unwrap();
    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, stats) = backing
        .sync_decode_gpu_chunks_snapshot(&[(seq, offset)], &info, &generation, &[false])
        .unwrap();
    (ptrs[0].0, ptrs[0].1 as usize, stats)
}

/// **The metadata build's batched upload lands a rebuild's bytes.** The boundary
/// walk of [`a_chunk_boundary_extends_the_buffer_to_a_rebuilds_bytes`], synced
/// the way the decode metadata build syncs: every extend's ranges are deferred
/// into the batch and copied by one scatter at its flush. The slot then holds,
/// entry for entry and record for record, what a rebuild from the host state
/// writes.
#[test]
fn a_metadata_sync_extend_lands_a_rebuilds_bytes() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = setup(&dev);

    write_outside_decode(&mut cache, &dev, 0, 8);
    let (ptr, n, stats) = sync_metadata_at(&backing, seq, 8);
    assert_eq!((n, stats.rebuilds, stats.extends), (1, 1, 0));

    let mut extends = 0;
    for offset in (8..240).step_by(8) {
        write_outside_decode(&mut cache, &dev, offset, 8);
        let (p, _, stats) = sync_metadata_at(&backing, seq, offset + 8);
        assert_eq!(p, ptr, "offset {offset}: the buffer left its slot");
        extends += stats.extends;
    }
    assert_eq!(extends, 7, "every boundary from 32 to 224 extends");

    let (ptr, n, _) = sync_metadata_at(&backing, seq, 240);
    dev.synchronize().unwrap();
    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    let expected: Vec<(u16, u16, u32)> = (0..8)
        .map(|i| (0, if i < 7 { 32 } else { 16 }, 32 * i))
        .collect();
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        expected
    );

    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_at(&backing, seq, 240);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A commit at depth re-serialises the chunks it filled, not the sequence.**
/// Eight full chunks are serialised; a 96-token block then fills the writer
/// and two chunks pushed for it, and the decode step after it pushes a fresh
/// writer. The extend starts at the chunk the commit filled first — the four
/// entries 8..12 — where starting at the writer boundary (chunk 0, for a
/// sequence written from its first token) would have re-serialised all
/// twelve. The buffer is still byte-for-byte a rebuild's.
#[test]
fn a_commit_at_depth_extends_from_the_chunk_it_filled_first() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let backing = ChunkedKvBacking::new(1, N_KV_HEAD, HEAD_DIM, DType::F16, &dev, 1024).unwrap();
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 1024);
    cache.set_chunked_backing(&backing, seq, None).unwrap();

    for offset in (0..256).step_by(32) {
        write_outside_decode(&mut cache, &dev, offset, 32);
        sync_at(&backing, seq, offset + 32);
    }
    let (_, n, _) = sync_at(&backing, seq, 256);
    assert_eq!(n, 9, "eight full chunks and the writer pushed at 256");

    write_outside_decode(&mut cache, &dev, 256, 96);
    let (ptr, n, stats) = sync_at(&backing, seq, 352);
    assert_eq!(n, 12);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 4),
        "the extend re-serialised from chunk 8, the first the commit filled"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    backing.invalidate_decode_slot(seq);
    let (ptr, n, _) = sync_at(&backing, seq, 352);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A partial accept's rollback re-serialises the chunk it trimmed, not the
/// sequence.** Eight full chunks are serialised, a four-token verify block is
/// committed into the writer at 256, and two of its tokens are rejected. The
/// trim stays inside the writer, so the sync after it re-serialises that one
/// entry — where falling back to the writer boundary (chunk 0, for a sequence
/// written from its first token) re-serialised all nine, on every layer of
/// every partial-accept step. The buffer is still byte-for-byte a rebuild's.
#[test]
fn a_partial_accept_rollback_resyncs_only_the_landing_chunk() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let backing = ChunkedKvBacking::new(1, N_KV_HEAD, HEAD_DIM, DType::F16, &dev, 1024).unwrap();
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 1024);
    cache.set_chunked_backing(&backing, seq, None).unwrap();

    for offset in (0..256).step_by(32) {
        write_outside_decode(&mut cache, &dev, offset, 32);
        sync_at(&backing, seq, offset + 32);
    }
    let (_, n, _) = sync_at(&backing, seq, 256);
    assert_eq!(n, 9, "eight full chunks and the writer pushed at 256");

    write_outside_decode(&mut cache, &dev, 256, 4);
    backing.truncate_sequence_to_tokens(seq, 258).unwrap();
    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, _, stats) = backing
        .sync_decode_gpu_chunks(&[(seq, 258)], &info, &generation)
        .unwrap();
    assert_eq!(
        (
            stats.rebuilds,
            stats.extends,
            stats.resyncs,
            stats.resync_entries
        ),
        (0, 0, 1, 1),
        "the rollback's resync re-serialised more than the writer it trimmed"
    );

    let (ptr, n) = (ptrs[0].0, ptrs[0].1 as usize);
    let rec = inline_record_bytes(&dev, ptr);
    let resynced = slot_image(&dev, ptr, n, rec);
    assert_eq!(
        resynced
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        (0..9)
            .map(|i| (0, if i < 8 { 32 } else { 2 }, 32 * i))
            .collect::<Vec<_>>()
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, _) = sync_at(&backing, seq, 258);
    assert_eq!(resynced, slot_image(&dev, ptr, n, rec));
}

/// `tokens` tokens sealed off a sequence of their own in `backing`: the sealed
/// chunks a projection places, in the same backing's arenas.
fn sealed_of(backing: &ChunkedKvBacking, dev: &Device, tokens: usize) -> SealedSequence {
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 1024);
    cache.set_chunked_backing(backing, seq, None).unwrap();
    write_outside_decode(&mut cache, dev, 0, tokens);
    backing.record_turn(seq).unwrap()
}

/// A slot laid out the way a projection lays one out: eight full sealed
/// chunks injected — sealed history, below the writer boundary — and the
/// writer the sync pushes at 256, serialised. The depth the relayout tests
/// below edit.
fn eight_placed_chunks(dev: &Device) -> (ChunkedKvBacking, KvCache, usize) {
    let backing = ChunkedKvBacking::new(4, N_KV_HEAD, HEAD_DIM, DType::F16, dev, 1024).unwrap();
    let placed = sealed_of(&backing, dev, 256);
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 1024);
    cache.set_chunked_backing(&backing, seq, None).unwrap();
    assert_eq!(backing.inject_sealed_at_tail(seq, &placed).unwrap(), (0, 8));
    backing.set_len(seq, 256);
    let (_, n, _) = sync_at(&backing, seq, 256);
    assert_eq!(n, 9, "eight sealed chunks and the writer pushed at 256");
    (backing, cache, seq)
}

/// Sync `seq` at `offset` with no ensure — the edit under test is the only
/// change to the table — returning the slot and how it was brought up to date.
fn sync_only(
    backing: &ChunkedKvBacking,
    seq: usize,
    offset: usize,
) -> (u64, usize, DecodeGpuChunkSyncStats) {
    let info = backing.resolve_arena_info().unwrap();
    let generation = backing.begin_stager_generation_required();
    let (ptrs, _, stats) = backing
        .sync_decode_gpu_chunks(&[(seq, offset)], &info, &generation)
        .unwrap();
    (ptrs[0].0, ptrs[0].1 as usize, stats)
}

/// **A truncate keeps the entries before its cut.** Eight serialised chunks are
/// cut back to four and written on to 192: the sync re-serialises from chunk 4
/// — the two chunks written and the writer pushed after them — in the same
/// slot, where the truncate used to clear the buffer and rebuild all seven. The
/// buffer is byte-for-byte a rebuild's.
#[test]
fn a_truncate_reserialises_from_its_cut() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, mut cache, seq) = eight_placed_chunks(&dev);
    let (ptr, _, _) = sync_at(&backing, seq, 256);

    assert_eq!(backing.truncate_sequence_to_blocks(seq, 4).unwrap(), 128);
    backing.set_len(seq, 128);
    write_outside_decode(&mut cache, &dev, 128, 64);
    let (p, n, stats) = sync_at(&backing, seq, 192);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 7);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 3),
        "the sync re-serialised from chunk 4, the truncate's cut"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        (0..7)
            .map(|i| (0, if i < 6 { 32 } else { 0 }, 32 * i))
            .collect::<Vec<_>>()
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 192);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A splice keeps the entries before its start, and moves every one after
/// it.** Chunks 2..4 (64 tokens) of eight serialised ones are replaced by a
/// sealed piece of 48 — a full chunk and a 16-token one — so every chunk after
/// the splice sits 16 positions earlier. The sync re-serialises from chunk 2,
/// RoPE bases included, where the splice used to clear the buffer and rebuild
/// all nine; the buffer is byte-for-byte a rebuild's.
#[test]
fn a_splice_reserialises_from_its_start() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, seq) = eight_placed_chunks(&dev);
    let piece = sealed_of(&backing, &dev, 48);
    let (ptr, _, _) = sync_only(&backing, seq, 256);

    assert_eq!(
        backing.splice_sequence_blocks(seq, 2, 4, &piece).unwrap(),
        4
    );
    backing.set_len(seq, 240);
    let (p, n, stats) = sync_only(&backing, seq, 240);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 7),
        "the sync re-serialised from chunk 2, the splice's start"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    let lens = [32u16, 32, 32, 16, 32, 32, 32, 32, 0];
    let ropes = [0u32, 32, 64, 96, 112, 144, 176, 208, 240];
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        lens.iter()
            .zip(ropes)
            .map(|(&len, rope)| (0, len, rope))
            .collect::<Vec<_>>()
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 240);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A reprojection's cut and re-inject keeps the entries before the cut.**
/// The steady-state relayout: the slot is cut back to six chunks and a sealed
/// piece of as many tokens as it took is injected at the tail — the same count,
/// different chunks — and the writer pushed after it. The sync re-serialises
/// from chunk 6, so no entry keeps naming the chunks the cut dropped, where the
/// inject used to clear the buffer and rebuild every entry; the buffer is
/// byte-for-byte a rebuild's.
#[test]
fn a_cut_and_reinject_reserialises_from_the_cut() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, seq) = eight_placed_chunks(&dev);
    let piece = sealed_of(&backing, &dev, 64);
    let (ptr, _, _) = sync_only(&backing, seq, 256);

    assert_eq!(backing.truncate_sequence_to_blocks(seq, 6).unwrap(), 192);
    assert_eq!(backing.inject_sealed_at_tail(seq, &piece).unwrap(), (6, 8));
    backing.set_len(seq, 256);
    let (p, n, stats) = sync_at(&backing, seq, 256);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 3),
        "the sync re-serialised from chunk 6, the cut — the two injected chunks \
         and the writer pushed after them"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 256);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **The writer a relayout pushes after a placed piece keeps the entries before
/// the cut.** The projection's own sequence: cut back to six chunks, a sealed
/// piece injected at the tail, and the empty writer pushed after it the way the
/// next prefill's `push_empty_writer_chunk` pushes one — with no ensure. The
/// sync re-serialises from chunk 6, where the push used to clear the buffer
/// and rebuild all nine; the buffer is byte-for-byte a rebuild's.
#[test]
fn a_pushed_writer_after_a_reinject_reserialises_from_the_cut() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, seq) = eight_placed_chunks(&dev);
    let piece = sealed_of(&backing, &dev, 64);
    let (ptr, _, _) = sync_only(&backing, seq, 256);

    assert_eq!(backing.truncate_sequence_to_blocks(seq, 6).unwrap(), 192);
    assert_eq!(backing.inject_sealed_at_tail(seq, &piece).unwrap(), (6, 8));
    backing.push_empty_writer_chunk(seq).unwrap();
    backing.set_len(seq, 256);
    let (p, n, stats) = sync_only(&backing, seq, 256);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 3),
        "the sync re-serialised from chunk 6, the cut — the two injected chunks \
         and the writer pushed after them"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        (0..9)
            .map(|i| (0, if i < 8 { 32 } else { 0 }, 32 * i))
            .collect::<Vec<_>>()
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 256);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A glue gap keeps the entries before it.** A relayout that leaves a hole
/// reserves it as a full-by-construction gap chunk and an empty writer after
/// it: cut back to seven chunks, a five-token gap reserved. The sync
/// re-serialises from chunk 7 — the gap, at its tail window, and the writer —
/// where the reservation used to clear the buffer and rebuild all nine; the
/// buffer is byte-for-byte a rebuild's.
#[test]
fn a_glue_gap_reserialises_from_where_it_lands() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, seq) = eight_placed_chunks(&dev);
    let (ptr, _, _) = sync_only(&backing, seq, 256);

    assert_eq!(backing.truncate_sequence_to_blocks(seq, 7).unwrap(), 224);
    assert_eq!(backing.reserve_glue_gap_chunk(seq, 5).unwrap(), (7, 27));
    backing.set_len(seq, 229);
    let (p, n, stats) = sync_only(&backing, seq, 229);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 2),
        "the sync re-serialised from chunk 7, the gap"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    let mut want: Vec<(u16, u16, u32)> = (0..7).map(|i| (0, 32, 32 * i)).collect();
    want.extend([(27, 5, 224), (0, 0, 229)]);
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        want
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 229);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A rollback that frees a chunk re-serialises from the chunk it lands in.**
/// Eight full chunks are serialised and a 34-token verify block spills from the
/// writer at 256 into a ninth; all but two of its tokens are rejected, so the
/// chunk it spilled into is freed and the writer trimmed. The sync
/// re-serialises the writer alone, where freeing the chunk used to clear the
/// buffer and rebuild all nine; the buffer is byte-for-byte a rebuild's.
#[test]
fn a_rollback_that_frees_a_chunk_reserialises_from_its_landing() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let backing = ChunkedKvBacking::new(1, N_KV_HEAD, HEAD_DIM, DType::F16, &dev, 1024).unwrap();
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 1024);
    cache.set_chunked_backing(&backing, seq, None).unwrap();

    for offset in (0..256).step_by(32) {
        write_outside_decode(&mut cache, &dev, offset, 32);
        sync_at(&backing, seq, offset + 32);
    }
    let (ptr, n, _) = sync_at(&backing, seq, 256);
    assert_eq!(n, 9, "eight full chunks and the writer pushed at 256");

    write_outside_decode(&mut cache, &dev, 256, 34);
    backing.truncate_sequence_to_tokens(seq, 258).unwrap();
    let (p, n, stats) = sync_only(&backing, seq, 258);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 1),
        "the sync re-serialised more than the writer the rollback landed in"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        (0..9)
            .map(|i| (0, if i < 8 { 32 } else { 2 }, 32 * i))
            .collect::<Vec<_>>()
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 258);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A chunk changed in place re-serialises its own entry, not the ones after
/// it.** Chunk 3 of eight serialised ones takes new palette maps and scales —
/// its span unchanged, so no other entry's position moves. The sync writes
/// that entry and the writer, two of nine, where a mark from chunk 3 would
/// have written six; the buffer is byte-for-byte a rebuild's.
#[test]
fn a_chunk_changed_in_place_reserialises_its_entry_alone() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, seq) = eight_placed_chunks(&dev);
    let (ptr, _, _) = sync_only(&backing, seq, 256);

    let pal = vec![0b1110_0100u8; N_KV_HEAD * HEAD_DIM / 4];
    let scale = vec![0.5f32; N_KV_HEAD * N_PALETTE];
    backing
        .test_set_block_palette(seq, 3, pal.clone(), pal, scale.clone(), scale)
        .unwrap();
    let (p, n, stats) = sync_only(&backing, seq, 256);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 2),
        "the sync re-serialised more than chunk 3 and the writer"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 256);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A chunk whose span changes moves every entry after it.** Chunk 3 of
/// eight serialised ones is re-cut to its last 16 tokens, so every chunk after
/// it sits 16 positions earlier: the sync re-serialises from chunk 3, RoPE
/// bases included — six of nine — and the buffer is byte-for-byte a rebuild's.
#[test]
fn a_chunk_whose_span_changes_reserialises_from_it() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, seq) = eight_placed_chunks(&dev);
    let (ptr, _, _) = sync_only(&backing, seq, 256);

    backing.set_block_window(seq, 3, 16, 16).unwrap();
    backing.set_len(seq, 240);
    let (p, n, stats) = sync_only(&backing, seq, 240);
    assert_eq!(p, ptr, "the buffer left its slot");
    assert_eq!(n, 9);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 6),
        "the sync re-serialised from chunk 3, the one whose span changed"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    let mut want: Vec<(u16, u16, u32)> = (0..3).map(|i| (0, 32, 32 * i)).collect();
    want.push((16, 16, 96));
    want.extend((4..8).map(|i| (0, 32, 32 * i - 16)));
    want.push((0, 0, 240));
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        want
    );
    backing.invalidate_decode_slot(seq);
    let (ptr, n, stats) = sync_only(&backing, seq, 240);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// An append past the layout's capacity rebuilds — the records cannot move
/// under the entries already serialised — and the sync after it extends again
/// in the wider slot. The capacity is the smallest slot class in entries of
/// this backing's size.
#[test]
fn an_append_past_the_layout_rebuilds_into_a_wider_slot() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let backing = ChunkedKvBacking::new(1, N_KV_HEAD, HEAD_DIM, DType::F16, &dev, 4096).unwrap();
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 4096);
    cache.set_chunked_backing(&backing, seq, None).unwrap();

    write_outside_decode(&mut cache, &dev, 0, 64);
    let (ptr, _, _) = sync_at(&backing, seq, 64);
    let entry_bytes = SLICE_BYTES + inline_record_bytes(&dev, ptr);
    let capacity = 4096 / entry_bytes;

    let mut offset = 64;
    let mut seen = Vec::new();
    while offset < 32 * (capacity + 2) {
        write_outside_decode(&mut cache, &dev, offset, 32);
        offset += 32;
        let (_, n, stats) = sync_at(&backing, seq, offset);
        seen.push((n, stats.rebuilds, stats.extends));
    }
    // Chunk `capacity + 1` is the first the 4 KiB class cannot hold.
    for &(n, rebuilds, extends) in &seen {
        let want = if n == capacity + 1 { (1, 0) } else { (0, 1) };
        assert_eq!(
            (rebuilds, extends),
            want,
            "at {n} chunks (capacity {capacity})"
        );
    }

    let (ptr, n, _) = sync_at(&backing, seq, offset);
    let rec = entry_bytes - SLICE_BYTES;
    let extended = slot_image(&dev, ptr, n, rec);
    backing.invalidate_decode_slot(seq);
    let (ptr, n, _) = sync_at(&backing, seq, offset);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// A view over `parent`'s first eight chunks with its writer opened — a turn
/// about to decode over a projection — and a `KvCache` over it; with `table`,
/// the freed view's it replaces, taken up as it borrows.
fn view_with_tail(
    backing: &ChunkedKvBacking,
    parent: usize,
    table: Option<DecodeTable>,
) -> (KvCache, usize) {
    let view = backing.alloc_sequence().unwrap();
    assert_eq!(
        backing
            .borrow_into_view(view, parent, &[(0, 8)], table)
            .unwrap(),
        (8, 256)
    );
    backing.open_view_writer(view).unwrap();
    let mut cache = KvCache::new(2, 1024);
    cache.set_chunked_backing(backing, view, None).unwrap();
    (cache, view)
}

/// A reprojection's view swap, with the freed view's decode table taken up by
/// the new one: a view decoding over eight placed chunks is synced, freed
/// keeping its table, its parent cut back to `cut` chunks and a sealed piece
/// of the tokens it took injected at the tail, and a new view carved over the
/// parent, given the table and written to the same depth. Returns the old
/// view's slot, and the new view's slot, count and sync.
fn swap_views_at(
    cut: usize,
) -> (
    Device,
    ChunkedKvBacking,
    usize,
    u64,
    (u64, usize, DecodeGpuChunkSyncStats),
) {
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, parent) = eight_placed_chunks(&dev);
    let piece = sealed_of(&backing, &dev, 32 * (8 - cut));
    let (mut cache, view) = view_with_tail(&backing, parent, None);
    write_outside_decode(&mut cache, &dev, 256, 40);
    let (old_ptr, n, _) = sync_at(&backing, view, 296);
    assert_eq!(n, 10, "eight borrowed chunks, one full and the writer");
    drop(cache);

    let (table, _) = backing.free_sequence_keeping_table(view).unwrap();
    let table = table.expect("the view had a decode table");
    assert_eq!(
        backing.truncate_sequence_to_blocks(parent, cut).unwrap(),
        32 * cut
    );
    assert_eq!(
        backing.inject_sealed_at_tail(parent, &piece).unwrap(),
        (cut, 8)
    );
    let (mut cache, view) = view_with_tail(&backing, parent, Some(table));
    write_outside_decode(&mut cache, &dev, 256, 40);
    let synced = sync_at(&backing, view, 296);
    (dev, backing, view, old_ptr, synced)
}

/// **A view carved by a reprojection takes up the freed view's table and
/// keeps every entry before the first chunk the rebuild changed.** The
/// parent keeps six of its eight placed chunks and takes two new ones; the
/// new view's first sync extends from chunk 6 — the two injected chunks, the
/// full tail chunk and the writer — in the freed view's slot, where a fresh
/// view used to serialise all ten. The buffer is byte-for-byte a rebuild's.
#[test]
fn a_reprojected_view_extends_the_freed_views_table_from_the_first_change() {
    let _gpu = gpu_serial();
    let (dev, backing, view, old_ptr, (ptr, n, stats)) = swap_views_at(6);
    assert_eq!(ptr, old_ptr, "the table left the freed view's slot");
    assert_eq!(n, 10);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 4),
        "the sync re-serialised from chunk 6, the first the rebuild changed"
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    assert_eq!(
        extended
            .iter()
            .map(|e| (e.offset, e.len, e.rope))
            .collect::<Vec<_>>(),
        (0..10)
            .map(|i| (0, if i < 9 { 32 } else { 8 }, 32 * i))
            .collect::<Vec<_>>()
    );
    backing.invalidate_decode_slot(view);
    let (ptr, n, stats) = sync_only(&backing, view, 296);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// **A parked table lets go of what only it holds, and is taken up as
/// before.** The swap of
/// [`a_reprojected_view_extends_the_freed_views_table_from_the_first_change`],
/// with the table released between the rebuild and the carve: of its ten
/// entries the parent holds the first six and the sequence they were sealed
/// from the parent's old chunks 6 and 7, so the view's own full chunk and
/// writer are the two let go, and their ground goes as they drop. A second
/// release finds nothing. The new view's sync still extends from chunk 6,
/// four entries, in the freed view's slot, and the buffer is a rebuild's.
#[test]
fn a_parked_table_lets_go_of_what_the_rebuild_dropped() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let (backing, _cache, parent) = eight_placed_chunks(&dev);
    let piece = sealed_of(&backing, &dev, 64);
    let (mut cache, view) = view_with_tail(&backing, parent, None);
    write_outside_decode(&mut cache, &dev, 256, 40);
    let (old_ptr, n, _) = sync_at(&backing, view, 296);
    assert_eq!(n, 10);
    drop(cache);

    let (table, _) = backing.free_sequence_keeping_table(view).unwrap();
    let mut table = table.expect("the view had a decode table");
    assert_eq!(backing.truncate_sequence_to_blocks(parent, 6).unwrap(), 192);
    assert_eq!(
        backing.inject_sealed_at_tail(parent, &piece).unwrap(),
        (6, 8)
    );
    let released = table.release_unheld();
    assert_eq!(released.len(), 2);
    let watched: Vec<_> = released
        .chunks
        .iter()
        .map(|c| Arc::downgrade(&c.gids.0))
        .collect();
    drop(released);
    assert!(
        watched.iter().all(|w| w.upgrade().is_none()),
        "the view's own two are gone with the release"
    );
    assert!(table.release_unheld().is_empty());

    let (mut cache, view) = view_with_tail(&backing, parent, Some(table));
    write_outside_decode(&mut cache, &dev, 256, 40);
    let (ptr, n, stats) = sync_at(&backing, view, 296);
    assert_eq!(ptr, old_ptr, "the table left the freed view's slot");
    assert_eq!(n, 10);
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 4),
        "the sync re-serialised from chunk 6, the first the rebuild changed"
    );
    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    backing.invalidate_decode_slot(view);
    let (ptr, n, stats) = sync_only(&backing, view, 296);
    assert_eq!(stats.rebuilds, 1);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}

/// `sealed` with every chunk naming a resident record, as a placed piece in
/// production does — at a made-up device address, `tag` apart per piece, so
/// only the headers of a slot holding it may be read.
fn resident(mut sealed: SealedSequence, tag: u64) -> SealedSequence {
    for (k, c) in sealed.chunks.iter_mut().enumerate() {
        let id = (tag * 1_000 + k as u64) as i64;
        let addr = 0x10_0000 * tag + 0x100 * k as u64;
        c.meta = Some(MetaGid::from_slot(
            ChunkGid::detached(id),
            c.gids.clone(),
            addr,
        ));
    }
    sealed
}

/// Every slice header of the slot at `ptr` as the device holds it,
/// `(offset, len, rope, kvheads_ptr)`, the pointer not followed.
fn header_image(dev: &Device, ptr: u64, n_slices: usize) -> Vec<(u16, u16, u32, u64)> {
    let Device::Cuda(cuda) = dev else {
        unreachable!("a CUDA test");
    };
    let stream = cuda.cuda_stream();
    // SAFETY: the slot holds `n_slices` live 16-byte headers from `ptr`.
    let view: CudaSlice<u8> =
        unsafe { stream.upgrade_device_ptr::<u8>(ptr, n_slices * SLICE_BYTES) };
    let host = cuda.memcpy_dtov(&view).unwrap();
    // A borrow of the buffer, not an owner: dropping it would free the slot.
    std::mem::forget(view);
    host.chunks_exact(SLICE_BYTES)
        .map(|h| {
            (
                u16::from_le_bytes([h[0], h[1]]),
                u16::from_le_bytes([h[2], h[3]]),
                u32::from_le_bytes(h[4..8].try_into().unwrap()),
                u64::from_le_bytes(h[8..16].try_into().unwrap()),
            )
        })
        .collect()
}

/// **A relayout's later pieces keep their entries when a range before them
/// changes its chunk count.** Three resident pieces — 64, 96 and 96 tokens,
/// chunks 0..2, 2..5 and 5..8 — under a view decoding 40 tokens; the
/// reprojection replaces the middle piece with one of 64 tokens and a hole
/// of 32 before the last, which keeps it at its positions one index down. The
/// new view's sync re-serialises the replaced piece, the hole's first chunk
/// and the writer — four entries — and moves the last piece's other two
/// chunks' headers from where they stood: the buffer is a rebuild's, header
/// for header.
#[test]
fn a_reprojected_views_later_pieces_keep_their_entries_one_index_down() {
    let _gpu = gpu_serial();
    let dev = Device::new_cuda(0).unwrap();
    let backing = ChunkedKvBacking::new(4, N_KV_HEAD, HEAD_DIM, DType::F16, &dev, 1024).unwrap();
    let a = resident(sealed_of(&backing, &dev, 64), 1);
    let b = resident(sealed_of(&backing, &dev, 96), 2);
    let narrower = resident(sealed_of(&backing, &dev, 64), 3);
    let c = resident(sealed_of(&backing, &dev, 96), 4);
    let parent = backing.alloc_sequence().unwrap();
    assert_eq!(backing.inject_sealed_at_tail(parent, &a).unwrap(), (0, 2));
    assert_eq!(backing.inject_sealed_at_tail(parent, &b).unwrap(), (2, 5));
    assert_eq!(backing.inject_sealed_at_tail(parent, &c).unwrap(), (5, 8));
    backing.set_len(parent, 256);

    let (mut cache, view) = view_with_tail(&backing, parent, None);
    write_outside_decode(&mut cache, &dev, 256, 40);
    let (old_ptr, n, _) = sync_at(&backing, view, 296);
    assert_eq!(n, 10);
    drop(cache);
    let (table, _) = backing.free_sequence_keeping_table(view).unwrap();
    let table = table.expect("the view had a decode table");

    assert_eq!(
        backing
            .splice_sequence_blocks(parent, 2, 5, &narrower)
            .unwrap(),
        4
    );
    backing
        .set_position_leads(parent, 7, &[(4, 32)], 0)
        .unwrap();
    // Released as a reprojection releases it once its rebuild stands: the
    // view's own two go; the replaced piece, which the sequence it was sealed
    // from holds, and the last piece, which the parent holds, stay — the last
    // to be moved.
    let mut table = table;
    assert_eq!(table.release_unheld().len(), 2);
    let view = backing.alloc_sequence().unwrap();
    assert_eq!(
        backing
            .borrow_into_view(view, parent, &[(0, 7)], Some(table))
            .unwrap(),
        (7, 224)
    );
    backing.open_view_writer(view).unwrap();
    let (ptr, n, stats) = sync_only(&backing, view, 224);
    assert_eq!(ptr, old_ptr, "the table left the freed view's slot");
    assert_eq!(n, 8, "seven borrowed chunks and the writer");
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 4),
        "the replaced piece, the chunk the hole leads and the writer serialised; \
         the last piece's two other chunks moved"
    );

    let moved = header_image(&dev, ptr, n);
    assert_eq!(
        moved
            .iter()
            .map(|&(offset, len, rope, _)| (offset, len, rope))
            .collect::<Vec<_>>(),
        vec![
            (0, 32, 0),
            (0, 32, 32),
            (0, 32, 64),
            (0, 32, 96),
            (0, 32, 160),
            (0, 32, 192),
            (0, 32, 224),
            (0, 0, 256),
        ]
    );
    assert_eq!(
        moved[5].3,
        0x10_0000 * 4 + 0x100,
        "the last piece's second record"
    );
    backing.invalidate_decode_slot(view);
    let (ptr, n, stats) = sync_only(&backing, view, 224);
    assert_eq!(stats.rebuilds, 1);
    // The writer's inline record sits in whichever slot the rebuild claimed,
    // so its pointer is the one field a rebuild may write differently.
    let rebuilt = header_image(&dev, ptr, n);
    assert_eq!(moved[..7], rebuilt[..7]);
    assert_eq!(
        (moved[7].0, moved[7].1, moved[7].2),
        (rebuilt[7].0, rebuilt[7].1, rebuilt[7].2)
    );
}

/// **A table whose every chunk the rebuild changed is re-serialised whole,
/// in the slot it already holds.** The parent is cut to nothing and all
/// eight placed chunks replaced: the new view's sync extends from entry 0,
/// all ten entries, and the buffer is a rebuild's.
#[test]
fn a_reprojected_view_with_nothing_kept_reserialises_every_entry() {
    let _gpu = gpu_serial();
    let (dev, backing, view, old_ptr, (ptr, n, stats)) = swap_views_at(0);
    assert_eq!(ptr, old_ptr, "the table left the freed view's slot");
    assert_eq!(
        (stats.rebuilds, stats.extends, stats.extend_entries),
        (0, 1, 10)
    );

    let rec = inline_record_bytes(&dev, ptr);
    let extended = slot_image(&dev, ptr, n, rec);
    backing.invalidate_decode_slot(view);
    let (ptr, n, _) = sync_only(&backing, view, 296);
    assert_eq!(extended, slot_image(&dev, ptr, n, rec));
}
