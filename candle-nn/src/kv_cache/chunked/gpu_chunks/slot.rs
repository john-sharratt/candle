//! The per-sequence slot-state cache: a host copy and a device slot holding one
//! sequence's serialised chunks.
//!
//! The device slot comes from a class family, and it is retired before it
//! changes hands, because a copy still in flight toward a freed slot would land
//! in another sequence's kernel metadata. Uploads go through pinned staging
//! buffers, so the host copy can be rewritten the moment host state changes and
//! the host never waits for the GPU to reach an upload. A buffer held by a
//! recorded wave stays on the wave's stream, which is why it is tied to a device
//! and not to a stream.

use super::*;

/// Cached host + device-side serialised slot-state for one sequence.
pub(crate) struct GpuChunks {
    /// The serialised `TokenSlice` bytes — the authoritative copy every upload
    /// is taken from. Ordinary cacheable memory, because nothing reads it
    /// asynchronously: uploads go through [`Self::staging`]. Grow-only; its
    /// length is a capacity, and [`Self::n_chunks`] is the live entry count.
    pub(super) host: Vec<u8>,
    /// Device-side backing: a slot from the region tier's doubling class
    /// family (`slot_state_arena`), **not** an allocation. `None` until the
    /// first non-empty update. Its capacity is a class width, so it is
    /// generally larger than the live entries; the kernel's walk is bounded by
    /// `n_chunks`, never by the slot.
    pub(super) slot: Option<SlotStateSlot>,
    /// The device the slot lives on. `None` for CPU-backed tests even when the
    /// crate is compiled with the CUDA feature enabled.
    ///
    /// A device, not a stream, because this buffer is brought up to date from
    /// inside recorded waves (`docs/decode_graphs.md`): an upload is recorded
    /// into the wave's segment where it can be, and every other device call —
    /// a pinned-staging copy, a fence, a slab claim — runs behind the launches
    /// recorded so far, inside [`CudaDevice::pause_capture`], on the compute
    /// stream. A stream handle taken while recording would be the capture
    /// stream.
    pub(super) device: Option<CudaDevice>,
    /// Byte size of one serialised chunk entry (e.g. one `TokenSliceHost`).
    /// Zero until the first call to [`GpuChunksGuard::update`].
    pub(super) chunk_byte_size: usize,
    /// Cached copy of the records section in a stager generation. The records
    /// (per-chunk `KvHead` band pointers) are immutable once a chunk exists, so
    /// `snapshot_into_generation` copies them once per (epoch, chunk-count) and
    /// reuses the copy across the many per-token header snapshots that share the
    /// same chunks. Invalidated by epoch change (arena reset) or chunk append.
    pub(super) gen_records: Option<GenRecordsCache>,
    /// Entries currently live.
    ///
    /// Kept explicitly because both buffers are **capacities**: the host copy
    /// is grow-only and the device slot is a class width, so neither length
    /// divides down to the entry count.
    pub(super) n_chunks: usize,
    /// Entries the current layout has room for: the records section begins at
    /// `capacity × SLICE_HEADER_BYTES`. Fixed between full serialisations, so
    /// an entry appended below it is written where the layout already expects
    /// it. The slot class's width in entries, set by `resize`.
    pub(super) capacity: usize,
    /// The writer entry of the most recent serialisation — the one entry whose
    /// length is the offset-derived write length rather than its chunk's
    /// stored usage, and whose device copy the decode kernel advances in
    /// place. An extend re-serialises from here at the latest.
    pub(super) write_idx: usize,
    /// The first entry the host list may no longer agree with, after an edit
    /// that kept a prefix of it: an append, a splice of sealed chunks, a
    /// truncate. Every entry below it is still exactly what a serialisation of
    /// the host list would write — an entry's bytes depend only on its own
    /// chunk, the positions the chunks before it take, and whether it is the
    /// writer — so the next sync re-serialises from here
    /// ([`GpuChunksGuard::extend_decode`]) instead of the whole list. Lowered by
    /// [`Self::mark_stale_from`], cleared by any serialisation and by `clear`.
    pub(super) stale_from: Option<usize>,
    /// Entries below [`Self::stale_from`] whose chunk was changed in place —
    /// new gids, a record, its formats, its offset — with its span, and so
    /// every other entry's position, unchanged. The next sync re-serialises
    /// each of them alone. Added by [`Self::mark_entry_stale`], in any order
    /// and possibly twice; emptied by any serialisation and by `clear`.
    pub(super) stale_entries: Vec<usize>,
    /// Runs of entries at or past [`Self::stale_from`] that the host list holds
    /// unchanged at other indices — set when a freed sequence's buffer is taken
    /// up by the one replacing it (`types::decode_table`). The next extend
    /// moves such an entry's header from where it stands instead of
    /// serialising it again. A later edit that reaches into a run cuts it
    /// back; any serialisation and `clear` empty it.
    pub(super) kept: Vec<KeptRun>,
    /// The chunks this serialisation REFERENCES, held alive by their gids: one
    /// per entry below [`Self::stale_from`], or per live entry with no mark.
    ///
    /// A serialised slot-state is a page table: its records name arena base
    /// pointers, so the arenas behind them must outlive every launch that reads
    /// it. Nothing about the host chunk table guarantees that — the persistence
    /// thread's quantize-swap rewrites a slot's sealed chunks mid-wave, and once
    /// the last gid for a float source arena drops, the arena is released and
    /// re-tenanted under an in-flight kernel. So the serialisation carries its
    /// own pins, taken in the same pass that wrote the bytes.
    ///
    /// **The record handles are pinned for the same reason and it is not optional.**
    /// A header's `kvheads_ptr` is a *record's* address, and a record slot is an
    /// ordinary arena slot, freed with its last handle. A launch holding only the band
    /// gids would keep the bands alive while the record its headers point at was handed
    /// to another chunk.
    ///
    /// Shared, so a launch holds the set it actually read with ONE refcount
    /// bump rather than a clone per chunk: `clear` installs a fresh set and
    /// a launch still holding the old one keeps exactly the arenas its headers
    /// point at, for as long as it needs them. Segmented ([`PinSet`]), so a
    /// change while a launch holds it copies the segments it touches, not
    /// every pin.
    pub(super) pins: PinSet<ChunkPin>,
    /// The pinned buffers an upload is copied through — two, so one can carry
    /// a copy still waiting in the stream while the next upload fills the
    /// other. See [`choose_staging`] for which one an upload takes.
    pub(super) staging: [Staging; 2],
    /// The `staging` entry the most recent upload went through. Copies run in
    /// stream order, so its event retiring means every copy this object has
    /// issued has retired — the fence before the device slot changes hands.
    pub(super) last_upload: Option<usize>,
    /// The vacate epoch at which [`Self::slot`] last read "stay"
    /// ([`Self::asked_to_move`]).
    pub(super) stays_at: u64,
}

impl std::fmt::Debug for GpuChunks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuChunks")
            .field("host_capacity", &self.host.len())
            .field("chunk_byte_size", &self.chunk_byte_size)
            .field("n_chunks", &self.n_chunks)
            .finish()
    }
}

impl GpuChunks {
    pub(crate) fn new(device: Option<CudaDevice>) -> Self {
        Self {
            host: Vec::new(),
            slot: None,
            device,
            chunk_byte_size: 0,
            gen_records: None,
            n_chunks: 0,
            capacity: 0,
            write_idx: 0,
            stale_from: None,
            stale_entries: Vec::new(),
            kept: Vec::new(),
            pins: PinSet::new(),
            staging: [Staging::empty(), Staging::empty()],
            last_upload: None,
            stays_at: vacate_epoch(),
        }
    }

    /// Whether the device slot stands on held ground being vacated, so the next
    /// sync should rebuild into a slot claimed afresh — which lands elsewhere —
    /// exactly as a promotion does. One atomic load while the vacate epoch
    /// stands still; asked again on every call until the slot has moved.
    pub(crate) fn asked_to_move(&mut self) -> bool {
        let epoch = vacate_epoch();
        if epoch == self.stays_at {
            return false;
        }
        let moving = match (&self.slot, &self.device) {
            (Some(slot), Some(device)) => slot_state_arena::vacating(device, slot),
            _ => false,
        };
        if !moving {
            self.stays_at = epoch;
        }
        moving
    }

    /// Record that the host list this buffer serialises changed from chunk
    /// `idx` on, its first `idx` chunks standing as they were. The mark only
    /// moves down, so several edits before one sync leave the lowest. A buffer
    /// holding nothing has no prefix to keep — its next sync rebuilds it — so
    /// it is left as it is.
    ///
    /// **The pins past the mark go with it.** Nothing reads those entries
    /// again before the next sync writes them and takes their pins afresh, and
    /// a header an extend moves names a chunk the host list holds. A slot can
    /// stand marked for as long as another decodes in its place — a
    /// reprojection's parent does — and a chunk the edit dropped, held by a pin
    /// here alone, is ground no compaction can find a holder for: every pass
    /// copies it again and reclaims nothing. A launch still reading the
    /// previous serialisation is ahead, on its stream, of whatever next writes
    /// the ground.
    pub(crate) fn mark_stale_from(&mut self, idx: usize) {
        if self.n_chunks != 0 {
            let idx = idx.min(self.n_chunks);
            self.stale_from = Some(self.stale_from.map_or(idx, |s| s.min(idx)));
            self.pins.truncate(idx);
            self.cut_kept_from(idx);
        }
    }

    /// Hold `runs` of the list unchanged from the buffer's entries at other
    /// indices, for the next extend to move rather than serialise
    /// ([`Self::kept`]). Only entries at or past the stale mark are moved.
    pub(crate) fn keep_runs(&mut self, runs: Vec<KeptRun>) {
        self.kept = runs;
    }

    /// The entries changed in place and not yet re-serialised, ascending.
    pub(crate) fn stale_entries_sorted(&self) -> Vec<usize> {
        let mut out = self.stale_entries.clone();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Cut every kept run back to the entries of the list before `idx`: an
    /// edit from there on may have changed them.
    fn cut_kept_from(&mut self, idx: usize) {
        for run in &mut self.kept {
            if run.new + run.len > idx {
                run.len = idx.saturating_sub(run.new);
            }
        }
        self.kept.retain(|run| run.len > 0);
    }

    /// The first entry the host list may no longer agree with
    /// ([`Self::mark_stale_from`]), or `None` when the buffer holds the list
    /// as it stands.
    pub(crate) fn stale_from(&self) -> Option<usize> {
        self.stale_from
    }

    /// Record that entry `idx`'s chunk changed in place — `chunk` as it now
    /// stands — and nothing else moved: its span is what it was, so every other
    /// entry still describes its chunk at its position.
    ///
    /// The entry's pin is taken onto the chunk as it now stands, at once. The
    /// entry is re-serialised by the next sync before anything reads the
    /// buffer, so the ground it named before — native bands a quantize
    /// replaced — is held by nothing that
    /// will read it, and holding it until then would only keep it from going
    /// back (a compaction reclaims only ground nothing pins). A launch still
    /// reading the previous serialisation holds its own copy of the pins
    /// (`make_mut` copies the vector it shares), so it keeps the ground its
    /// headers name.
    ///
    /// An entry at or past the stale mark holds no pin and is re-serialised by
    /// the extend already, and a buffer holding nothing is rebuilt by its next
    /// sync, so neither is recorded.
    pub(crate) fn mark_entry_stale(&mut self, idx: usize, chunk: &ChunkWindow) {
        if idx >= self.n_chunks {
            return;
        }
        if self.pins.get(idx).is_some_and(|pin| !pin.describes(chunk)) {
            self.pins.set(idx, ChunkPin::of(chunk));
        }
        if self.stale_from.is_none_or(|s| idx < s) {
            self.stale_entries.push(idx);
        }
        // A kept run holds the entry's old bytes, which no longer describe it.
        if self
            .kept
            .iter()
            .any(|run| (run.new..run.new + run.len).contains(&idx))
        {
            self.cut_kept_from(idx);
        }
    }

    /// Whether entry `idx`'s header still names where `chunk`'s record stands. Never for
    /// a chunk with no record: its heads stand inline, and where their bands stood when
    /// they were written is not kept.
    pub(crate) fn names_ground_of(&self, idx: usize, chunk: &ChunkWindow) -> bool {
        let at = idx * SLICE_HEADER_BYTES + 8;
        let record = chunk.meta.as_ref().map_or(0, |m| m.device_addr());
        record != 0
            && self
                .host
                .get(at..at + 8)
                .is_some_and(|named| named == record.to_le_bytes())
    }

    /// Whether entry `idx`'s pin holds `gids`' allocation.
    pub(crate) fn pins_alloc(&self, idx: usize, gids: &HeadGids) -> bool {
        self.pins
            .get(idx)
            .is_some_and(|pin| pin.gids.is_same_alloc(gids))
    }

    /// Take entry `idx`'s pin onto `chunk` without marking the entry, handing
    /// back the pin it held: for a buffer no sequence reads, whose next owner
    /// re-serialises every entry whose chunk is not its own
    /// ([`DecodeTable::release_unheld`]).
    pub(crate) fn repin(&mut self, idx: usize, chunk: &ChunkWindow) -> Option<ChunkPin> {
        let old = self.pins.get(idx)?.clone();
        self.pins.set(idx, ChunkPin::of(chunk));
        Some(old)
    }

    /// Whether an edit since the last serialisation is waiting for the next
    /// sync: a stale mark or an entry changed in place.
    pub(crate) fn has_pending_edits(&self) -> bool {
        self.stale_from.is_some() || !self.stale_entries.is_empty()
    }

    /// The writer entry of the most recent serialisation.
    pub(crate) fn write_idx(&self) -> usize {
        self.write_idx
    }

    /// The chunks this serialisation references, for a consumer to hold across
    /// its launch. One refcount bump — see [`Self::pins`].
    pub(crate) fn pins(&self) -> PinSet<ChunkPin> {
        self.pins.clone()
    }

    /// Retire every copy this object has issued — call before the device slot
    /// changes hands or a staging buffer is freed.
    ///
    /// A copy still in flight toward a slot that has gone back to the
    /// `slot_state_arena` free list lands in whatever sequence claims it next:
    /// that sequence's attention kernel then dereferences the `kvheads_ptr`
    /// fields of this sequence's records — not its pointers, and not
    /// necessarily pointers at all — a device-side out-of-range access on every
    /// warp at once, poisoning the context at whatever call synchronises next.
    /// Stream ordering covers copies enqueued *before* the handover, not one
    /// already queued toward the slot; that one has to be retired.
    ///
    /// Waits on the most recent upload's event: copies run in stream order, so
    /// it retiring retires them all, and the kernels enqueued since keep
    /// running. Rewriting the host copy needs no fence at all — no copy reads
    /// it (see [`Self::staging`]).
    ///
    /// Only staged copies are tracked. A copy recorded into a wave's segment
    /// runs in issue order with everything after it on the compute stream, so
    /// the next tenant's own upload lands after it.
    pub(super) fn fence_uploads(&mut self) {
        let Some(event) = self.last_upload.and_then(|i| self.staging[i].done.as_ref()) else {
            return;
        };
        // A query or a wait on an event is host protocol, refused on a thread
        // recording a wave — the query as much as the wait: it invalidates the
        // capture. Once fenced, `last_upload` clears, so a buffer pays this
        // pause once per staged upload, and one whose uploads are all recorded
        // never.
        let _paused = match self.device.as_ref().map(CudaDevice::pause_capture) {
            Some(Ok(paused)) => paused,
            Some(Err(e)) => {
                log::error!("GpuChunks: could not pause the wave capture to fence: {e:?}");
                None
            }
            None => None,
        };
        if event.is_complete() {
            self.last_upload = None;
            return;
        }
        if let Err(e) = event.synchronize().w() {
            log::warn!("GpuChunks: fencing a pending slot-state upload failed: {e:?}");
        }
        self.last_upload = None;
    }

    pub(crate) fn as_mut(&mut self) -> GpuChunksGuard<'_> {
        GpuChunksGuard {
            inner: self,
            dirty_chunks: Vec::new(),
            dirty_records: Vec::new(),
        }
    }

    /// Returns the raw GPU device pointer for this sequence's slot-state buffer.
    /// Returns 0 if the buffer has not been allocated yet (no chunks).
    pub(crate) fn raw_device_ptr(&self) -> u64 {
        self.slot.as_ref().map_or(0, |s| s.ptr)
    }

    /// Release the device slot back to its class, if one is held.
    ///
    /// **The caller must have fenced any pending upload first**
    /// ([`Self::fence_uploads`]). Stream ordering covers the copies that
    /// were *enqueued before* this slot changes hands, but it says nothing about
    /// a copy already in flight whose DESTINATION is this slot. Handing that
    /// slot to another sequence lets the pending transfer land in a buffer it
    /// does not own.
    ///
    /// Copies into it still pending in this thread's open upload batch are
    /// dropped: they were this sequence's bytes, and the slot's next tenant
    /// writes its own.
    pub(super) fn release_slot(&mut self) {
        if let (Some(slot), Some(device)) = (self.slot.take(), self.device.as_ref()) {
            slot_upload_batch::forget(slot.ptr);
            slot_state_arena::release(device, slot);
        }
    }

    /// Number of serialised chunk entries currently in the buffer.
    pub(crate) fn n_chunks(&self) -> usize {
        self.n_chunks
    }

    /// Copy the current serialised slot-state into immutable buffers owned by
    /// the pinned-stager `generation`, returning the copy's device pointer (a
    /// contiguous `TokenSlice` header array the kernel's `get_slice` indexes).
    ///
    /// The live slot moves whenever a chunk is appended past its class
    /// (`rebuild_decode` → `resize` promotes to a wider `slot_state_arena` slot
    /// and returns the old one to its free list). A caller that captures
    /// `raw_device_ptr()` and defers its kernel launch — the wave prefill builds
    /// every per-token metadata snapshot up front, then runs the layer loop —
    /// would read a slot another sequence may since have claimed once a later
    /// snapshot crosses a chunk boundary. Copying into the generation (whose arena lives for the
    /// whole forward) makes the pointer stable and pins that token's exact slice
    /// content (per-token write-chunk length included).
    ///
    /// The two sections are handled differently to keep the cost O(prefill_len)
    /// rather than O(prefill_len²): the `KvHead` **records** are immutable once a
    /// chunk exists, so they are copied once per (epoch, chunk-count) and cached
    /// ([`GenRecordsCache`]) for reuse across the many per-token snapshots that
    /// share the same chunks; only the small 16-B **headers** — which carry the
    /// per-token write-chunk length — are copied every call. Float chunks inline
    /// their record, so each header's `kvheads_ptr` points into the source
    /// buffer and is rebased onto the cached records copy; resident (meta-pool)
    /// records point at the arena and are left untouched.
    ///
    /// `write_idx`/`write_len` override the write chunk's serialised length in
    /// the copied header. The live buffer only re-serialises the write length at
    /// a chunk boundary (the per-token advance normally rides the on-device
    /// `commit_decode_write_len_kernel`, which increments the *shared* buffer).
    /// Because each snapshot is a private copy, that on-device increment can no
    /// longer carry from one token to the next, so the caller supplies the
    /// sequence-offset-derived length for this snapshot's token directly.
    pub(crate) fn snapshot_into_generation(
        &mut self,
        generation: &candle::quantized::pinned_staging::Generation,
        write_idx: usize,
        write_len: u16,
    ) -> candle::Result<u64> {
        let n = self.n_chunks();
        if n == 0 {
            return Ok(0);
        }
        // Cacheable memory, read in place by every pass below (headers copy,
        // records copy, pointer rebase, debug checksum).
        let host: &[u8] = &self.host;
        // `write_idx` is `decode_write_chunk_idx()` (always `< host chunk count`);
        // after `sync_decode_gpu_chunks` the serialised buffer holds exactly that
        // many chunks, so `write_idx < n` is an invariant. Fail loudly rather
        // than silently skip the write-length patch (which would ship a stale
        // length and silently corrupt `q_pos`/the window walk).
        if write_idx >= n {
            candle::bail!(
                "snapshot_into_generation: write_idx {write_idx} >= n_chunks {n} (buffer/host chunk-count desync)"
            );
        }
        let headers_len = n * SLICE_HEADER_BYTES;
        // The live records: `n` of them, from where the layout places the
        // section — past room for `capacity` headers.
        let records_off = self.capacity * SLICE_HEADER_BYTES;
        let records_len = n * (self.chunk_byte_size - SLICE_HEADER_BYTES);
        let d_old = self.raw_device_ptr();
        let records_base_old = d_old + records_off as u64;
        let records_end_old = records_base_old + records_len as u64;

        // Records section: reuse the cached generation copy when it still matches
        // this generation's epoch and chunk count; otherwise copy it in. The
        // reuse is sound because a chunk's `KvHead` record (band pointers,
        // palette, outer scale) is fixed once the chunk exists and the host
        // buffer only re-serialises records at a chunk-boundary rebuild (which
        // changes `n_chunks` → cache miss). The debug checksum asserts that
        // invariant so a backing that mutates records within a chunk-count (e.g.
        // an adaptive-quant arena re-scaling the write chunk as it fills) trips
        // in tests instead of silently serving stale scales.
        let epoch = generation.epoch();
        let records_ptr = if records_len == 0 {
            0
        } else {
            let records_src = &host[records_off..records_off + records_len];
            let hit = self
                .gen_records
                .as_ref()
                .filter(|c| c.epoch == epoch && c.n_chunks == n);
            match hit {
                Some(c) => {
                    debug_assert_eq!(
                        records_checksum(records_src),
                        c.records_checksum,
                        "stale records cache reused: chunk records changed within one (epoch, n_chunks)"
                    );
                    c.dev_ptr
                }
                None => {
                    let ptr = copy_into_generation(generation, records_src)?;
                    self.gen_records = Some(GenRecordsCache {
                        epoch,
                        n_chunks: n,
                        dev_ptr: ptr,
                        // Only the debug staleness assert reads this; skip the
                        // byte-loop fingerprint in release.
                        records_checksum: if cfg!(debug_assertions) {
                            records_checksum(records_src)
                        } else {
                            0
                        },
                    });
                    ptr
                }
            }
        };

        // Header section: copied every call (carries the per-token write length),
        // with each inline `kvheads_ptr` rebased onto the cached records copy.
        let mut pinned = generation.alloc(headers_len)?;
        if !pinned.is_bump() {
            candle::bail!(
                "snapshot_into_generation: expected a bump-allocated staging buffer for {headers_len} bytes"
            );
        }
        let host_ptr = pinned.as_mut_slice().as_mut_ptr();
        pinned.as_mut_slice().copy_from_slice(&host[..headers_len]);
        let gpu = generation.submit(pinned)?;
        let headers_ptr = gpu.dev_ptr();

        // Rebase inline `kvheads_ptr` and patch the write-chunk length. The
        // original pointers are read from `host` (the source), NOT from `dst`:
        // `dst` is write-combined, and reading back bytes just stored to WC
        // memory can return stale data before the WC buffer drains.
        // SAFETY: `host_ptr` is the device-mapped bump slice we just filled; it
        // stays valid for the generation's lifetime and no kernel has read it
        // yet (build runs before the layer loop launches).
        unsafe {
            let dst = std::slice::from_raw_parts_mut(host_ptr, headers_len);
            rebase_and_patch_headers(
                dst,
                &host[..headers_len],
                n,
                records_base_old,
                records_end_old,
                records_ptr,
                write_idx,
                write_len,
            );
        }
        Ok(headers_ptr)
    }
}

impl Drop for GpuChunks {
    fn drop(&mut self) {
        // **Fence BEFORE releasing, not after.** A pending `memcpy_htod_async`
        // is still using storage that stops being ours right here: the staging
        // buffer it reads (`cuMemFreeHost` unpins its pages when the field
        // drops) and the slot it writes (it goes to a free list another sequence
        // claims from immediately). Stream ordering covers the copies enqueued
        // before the handover, not one already in flight toward the slot.
        self.fence_uploads();
        // The fence retired every copy out of these buffers, so their pages are
        // idle and the next `(layer, slot)` needing this size can have them
        // instead of paying `cuMemHostAlloc` again. Returned here and not in
        // `clear`, which keeps the buffers on purpose for the next fill.
        for s in self.staging.iter_mut() {
            give_recycled_wc(s.take_buf());
        }
        self.release_slot();
    }
}

impl Clone for GpuChunks {
    fn clone(&self) -> Self {
        // Pinned buffers and GPU allocations are not cloneable; forked
        // sequences start fresh on the same stream.
        Self {
            host: Vec::new(),
            slot: None,
            device: self.device.clone(),
            chunk_byte_size: 0,
            gen_records: None,
            n_chunks: 0,
            capacity: 0,
            write_idx: 0,
            stale_from: None,
            stale_entries: Vec::new(),
            kept: Vec::new(),
            // Nothing is serialised here yet, so nothing is referenced.
            pins: PinSet::new(),
            // Nothing was copied out of this one; it owns no slot and no copy.
            staging: [Staging::empty(), Staging::empty()],
            last_upload: None,
            stays_at: vacate_epoch(),
        }
    }
}
