//! Arena storage types and management for ChunkedKvBacking.
//!
//! This module contains:
//! - `ArenaKey` - Key identifying an arena by size class and location
//! - `StoragePolicy` - How sealed chunks should be stored
//! - `ChunkStatus` - Status of a chunk (Unallocated/Sealed/Active)
//! - `Arena` - A run of fixed-stride byte slots on one device
//! - `ArenaStorage` - Collection of arenas across classes and locations

use crate::kv_cache::arena_table::{ArenaLocation, ResolvedArenaInfo};
use crate::kv_cache::{KvFormat, QuantFormat};
use ahash::AHashMap;
// Root path, not the CUDA-gated `cuda_backend` re-export — see alloc.rs.
#[cfg(feature = "cuda")]
use candle::wave_provenance::LeaseOrigin;
use candle::LiveTensor;
use candle::{DType, Result, Storage, Tensor};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock};

#[cfg(feature = "cuda")]
use crate::kv_cache::chunked::region_pool::RegionHandle;
use crate::kv_cache::chunked::size_class::{class_for_format, SizeClass};

use super::arena_slots::ArenaSlots;

// ==================== Arena Key ====================

/// Key identifying an arena by its **size class** and location.
///
/// Not by format. An arena is a run of fixed-stride byte slots; a chunk of
/// format F occupies one slot of the smallest class that fits its bytes, and
/// the trailing pad is never read. Formats that share a class share a pool,
/// which is what makes free slots fungible across formats — the property the
/// size classes exist to obtain.
///
/// What a slot *holds* is recorded on the chunk (`SealedChunk::k_fmt`), never
/// here.
#[derive(Debug, Clone, Copy)]
pub struct ArenaKey {
    pub class: SizeClass,
    pub location: ArenaLocation,
    pub kind: ArenaKind,
}

/// What an arena's slots hold, and therefore what decides their stride.
///
/// Two kinds draw from the same region pool and sit on the same side of
/// `weight_floor` (`docs/vram_span_partition.md` §8). They are separate kinds rather
/// than separate size classes for two reasons:
///
/// - **A record's size is model geometry, not a format.** It is
///   `n_kv_head × (head_dim / 2 + 26 × n_palette)` rounded up to a [`RECORD_STRIDES`]
///   rung, which differs per checkpoint, so no fixed [`LADDER`](super::size_class::LADDER) rung can
///   express it — the ladder is a map from `KvFormat` to bytes and a record is not a
///   format.
/// - **Holders follow them through different fields.** Both are packed by the same
///   compaction walk, but a moved band is followed through a chunk's `gids` and a moved
///   record through its `meta` — see §8. Every walk that enumerates the *band* pools
///   iterates `SizeClass::all()` against a [`ArenaKind::Band`] key, so the size-class
///   statistics and the relief decisions that read them never see a record arena; the
///   compaction pass adds the record pool to its ranking explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArenaKind {
    /// K/V payload. Stride and capacity come from the size class.
    Band,
    /// `KvHead` records, which the paged kernels dereference. Carries its own
    /// stride because the size class cannot express it.
    Record {
        /// Bytes per record slot: the record size rounded up to a rung of
        /// [`RECORD_STRIDES`], which keeps the set of record pools finite and so
        /// preallocatable. Note the pad this costs — see §8; nothing currently decodes a
        /// record slot from an address, so the power-of-two shape buys less than it seems.
        stride: u32,
        /// Slots per arena, from the stride and the region size.
        chunks: u32,
    },
}

/// Every slot stride a `KvHead` record arena can have, smallest first.
///
/// **Why a fixed list, and why it is not just the powers of two.** The property the
/// allocator needs is that the set of record strides is *finite and known*, because that
/// is what lets the gid pool preallocate every record pool at construction and stay eager
/// and lock-free. Powers of two are one such set, but they are a wasteful one: a record's
/// slot is pure padding above its size, and nothing recovers it.
///
/// Rounding to powers of two put the 1,344 B GQA record in a 2,048 B slot — 34% pad, one
/// record per chunk per layer, ~144 MiB at 48 layers and 128K context, all of it inside
/// the reservation and subtracted from `weight_floor`'s arithmetic. The stated
/// justification, that a power of two makes slot decode a shift and a mask, is not cashed
/// in anywhere: nothing decodes a record slot from an address, because the kernel is
/// handed absolute destinations and `record_slot_addr` multiplies.
///
/// So the rungs interleave 1.5× steps between the powers of two, which bounds the pad at
/// a third of a slot instead of a half and puts that same GQA record in 1,536 B — 12.5%.
/// Every rung is a multiple of 8, which is what keeps each slot's base 8-aligned for the
/// `uint64_t` band-pointer stores.
///
/// **The floor is not arbitrary.** `chunks_per_region` is `TARGET_ARENA_BYTES / stride`,
/// and it must stay *below* `GID_STRIDE` or a chunk index collides with the next arena's
/// gid namespace. At 16 MiB regions and a `1 << 16` gid stride, a 256 B slot would give
/// exactly 65,536 chunks — the first value that breaks it — so the ladder starts at 512.
/// [`record_strides_fit_the_gid_namespace`](tests) holds all of this.
///
/// The ceiling covers the widest geometry in the table (64 heads × 512 head_dim × 16
/// bands is ~42 KiB) with room above it; an unlisted size is a loud failure at allocation
/// rather than a silently missing pool.
pub const RECORD_STRIDES: [usize; 20] = [
    512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12_288, 16_384, 24_576, 32_768, 49_152,
    65_536, 98_304, 131_072, 262_144, 524_288, 1_048_576,
];

impl PartialEq for ArenaKey {
    fn eq(&self, other: &Self) -> bool {
        self.class == other.class && self.location == other.location && self.kind == other.kind
    }
}

impl Eq for ArenaKey {}

impl Hash for ArenaKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.class.hash(state);
        self.location.hash(state);
        self.kind.hash(state);
    }
}

impl ArenaKey {
    pub fn new(class: SizeClass, location: ArenaLocation) -> Self {
        Self {
            class,
            location,
            kind: ArenaKind::Band,
        }
    }

    /// The key a chunk of `format` allocates from, given the chunk geometry.
    ///
    /// Errors only if the format maps to no class, which
    /// `every_kv_format_maps_to_a_class` proves cannot happen for any
    /// `KvFormat` at the production geometry — so a failure here means the
    /// ladder and the format space have drifted apart.
    pub fn for_format(
        format: KvFormat,
        elems_per_chunk: usize,
        location: ArenaLocation,
    ) -> Result<Self> {
        let class = class_for_format(format, elems_per_chunk).ok_or_else(|| {
            candle::Error::Msg(format!(
                "no size class covers {format:?} at {elems_per_chunk} elems/chunk"
            ))
        })?;
        Ok(Self {
            class,
            location,
            kind: ArenaKind::Band,
        })
    }

    /// The key the `KvHead` records of one backing allocate from.
    ///
    /// `record_bytes` is the serialized record size; the slot stride is that rounded up
    /// to a [`RECORD_STRIDES`] rung, which is the whole reason the pool table stays **eager**:
    /// the stride space is a dozen discrete rungs rather than a continuum, so every one
    /// a geometry can ask for is preallocated and no pool is ever created at runtime.
    /// See [`RECORD_STRIDES`].
    /// # Panics
    ///
    /// If no rung holds `record_bytes`. That is a geometry the pool table was not built
    /// for, so the alternative is a lookup for a pool that does not exist — and a record
    /// arena sized outside the ladder can put more slots in an arena than `GID_STRIDE`
    /// admits, which decodes gids into the *next* arena and reads the wrong addresses
    /// without faulting. Loud here, rather than wrong later.
    pub fn for_records(location: ArenaLocation, record_bytes: usize) -> Self {
        // The first rung that holds the record — NOT merely the next power of two, which
        // would both waste a third more of each slot and, below the floor, give more slots
        // per arena than the gid namespace allows: a 1 B record rounds to a 1 B stride and
        // 16,777,216 slots against a 65,536 limit.
        let stride = RECORD_STRIDES
            .iter()
            .copied()
            .find(|&s| s >= record_bytes)
            .unwrap_or_else(|| {
                panic!(
                    "a {record_bytes} B KvHead record exceeds the largest record stride \
                     ({} B). Add a rung to RECORD_STRIDES — and check it against \
                     GID_STRIDE, because the slot count per arena must stay below it.",
                    RECORD_STRIDES[RECORD_STRIDES.len() - 1],
                )
            });
        Self::for_record_stride(location, stride)
    }

    /// The record key at an exact slot stride.
    ///
    /// The one constructor both the pool table and the allocating caller go through, so
    /// a key built from a record size and a key built from a rung are the *same* key —
    /// a second derivation here is how the caller would look up a pool that was never
    /// preallocated.
    pub fn for_record_stride(location: ArenaLocation, stride: usize) -> Self {
        debug_assert!(
            stride.is_multiple_of(8),
            "a record stride must be 8-aligned so every slot base is, for the \
             uint64_t band-pointer stores"
        );
        // Capacity from the same region size the band arenas are carved to, so a
        // record arena is one region like every other and the frontier arithmetic in
        // `region_pool` needs no special case.
        let chunks = (super::types::TARGET_ARENA_BYTES / stride).max(1);
        Self {
            // Carried only so the key stays one shape; no record consults it, and the
            // band pool at this class is a different key because the kind differs.
            class: SizeClass::at(0),
            location,
            kind: ArenaKind::Record {
                stride: stride as u32,
                chunks: chunks as u32,
            },
        }
    }

    /// The same arena geometry at another tier.
    ///
    /// Carries the class **and the kind**, so a tier migration cannot silently change
    /// what an arena's slots hold. Today every caller is moving band arenas — records are
    /// GPU-only and cannot migrate, because their address is fixed for the handle's life —
    /// so this is a guard against a future caller rather than a fix for a present bug:
    /// rebuilding a record key as `ArenaKey::new(class, location)` returns a band key
    /// whose stride its slots do not have. `Arena::arena_key` had exactly that defect.
    pub fn at(&self, location: ArenaLocation) -> Self {
        Self { location, ..*self }
    }

    pub fn is_gpu(&self) -> bool {
        self.location == ArenaLocation::Gpu
    }

    /// Byte stride between consecutive chunk slots in an arena with this key.
    pub fn slot_stride(&self) -> usize {
        match self.kind {
            ArenaKind::Band => self.class.bytes(),
            ArenaKind::Record { stride, .. } => stride as usize,
        }
    }

    /// How many chunk slots an arena with this key holds.
    pub fn chunks(&self) -> usize {
        match self.kind {
            ArenaKind::Band => self.class.chunks_per_region(),
            ArenaKind::Record { chunks, .. } => chunks as usize,
        }
    }

    /// `class<bytes>` for a band key, `record<stride>` for a record key — the
    /// names the occupancy dumps use.
    pub fn label(&self) -> String {
        match self.kind {
            ArenaKind::Band => format!("class{}", self.class.bytes()),
            ArenaKind::Record { stride, .. } => format!("record{stride}"),
        }
    }
}

// ==================== Storage Policy ====================

/// How a session wants its sealed KV cache chunks stored after operations complete.
/// The active (last/partial) chunk is always GPU float for writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoragePolicy {
    /// Keep on GPU in native dtype (fastest decode, most GPU memory)
    GpuFloat(DType),
    /// Keep on GPU quantized (good decode speed, less GPU memory).
    GpuQuant(QuantFormat),
    /// Offload to CPU in dtype (saves GPU memory, requires prepare step)
    CpuFloat(DType),
    /// Offload to CPU quantized (minimum memory, requires prepare + dequant for active).
    CpuQuant(QuantFormat),
}

impl StoragePolicy {
    /// The format sealed chunks are stored in under this policy.
    pub fn target_format(&self) -> KvFormat {
        match self {
            Self::GpuFloat(dt) | Self::CpuFloat(dt) => KvFormat::Float(*dt),
            Self::GpuQuant(fmt) | Self::CpuQuant(fmt) => KvFormat::Quantized(*fmt),
        }
    }

    /// Where sealed chunks live under this policy.
    pub fn location(&self) -> ArenaLocation {
        match self {
            Self::GpuFloat(_) | Self::GpuQuant(_) => ArenaLocation::Gpu,
            Self::CpuFloat(_) | Self::CpuQuant(_) => ArenaLocation::Cpu,
        }
    }

    /// Whether sealed chunks are block-quantized under this policy.
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::GpuQuant(_) | Self::CpuQuant(_))
    }

    /// Get the dtype used for active (GPU float) chunks.
    pub fn active_dtype(&self) -> DType {
        match self {
            Self::GpuFloat(dt) | Self::CpuFloat(dt) => *dt,
            Self::GpuQuant(_) | Self::CpuQuant(_) => DType::BF16, // Default for quant policies
        }
    }

    /// Check if sealed chunks in this policy's target format can be read by the
    /// paged attention kernel without conversion.
    ///
    /// When true, we can skip prepare_for_kernel and reconcile_sealed calls
    /// because the kernel can read the target format directly. This is a
    /// significant performance optimization for kernel-supported quantized formats.
    ///
    /// Returns true for:
    /// - GpuFloat: kernel natively supports all float formats
    /// - GpuQuant: kernel supports on-the-fly dequantization (both K and V must be supported)
    ///
    /// Returns false for:
    /// - CpuFloat/CpuQuant: chunks need GPU migration before kernel access
    /// - GpuQuant with unsupported formats: would need dequantization
    pub fn is_kernel_native(&self) -> bool {
        match self {
            Self::GpuFloat(_) => true,
            Self::GpuQuant(fmt) => fmt.is_kernel_supported(),
            Self::CpuFloat(_) | Self::CpuQuant(_) => false,
        }
    }
}

impl Default for StoragePolicy {
    fn default() -> Self {
        Self::GpuFloat(DType::BF16)
    }
}

// ==================== Chunk Status ====================

/// Status of a chunk relative to the current sequence length.
#[allow(dead_code)] // Used for chunk format migration in quantization phase
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkStatus {
    /// Chunk not yet allocated or used
    Unallocated,
    /// Chunk is full (all tokens written) - can be any format
    Sealed,
    /// Chunk is partial (being written to) - MUST be GPU float
    Active,
}

impl ChunkStatus {
    /// Determine chunk status given sequence length and chunk parameters.
    #[allow(dead_code)] // Used for determining chunk format during migration
    pub fn from_seq_len(seq_len: usize, chunk_size: usize, block_idx: usize) -> Self {
        let chunk_start = block_idx * chunk_size;
        let chunk_end = chunk_start + chunk_size;

        if seq_len <= chunk_start {
            Self::Unallocated
        } else if seq_len >= chunk_end {
            Self::Sealed
        } else {
            Self::Active
        }
    }
}

// ==================== Arena ====================

/// A run of fixed-stride byte slots.
///
/// One arena is `chunks × class.bytes()` raw bytes on one device. Slot `i`
/// starts at `base + i * class.bytes()`, and what lives there is whatever the
/// owning chunk says it is — the arena does not know, and does not need to.
/// That is the point: under size classes a slot's tenant can be any format
/// whose payload fits, so free slots are fungible across formats.
///
/// The trailing pad between a chunk's payload and the slot stride is never
/// read as data: kernels derive their read extent from the *format's* block
/// size, never from the stride (audit A6).
/// The slab is **one-dimensional** — `chunks * class.bytes()` bytes, not a
/// `(chunks, stride)` matrix. A band's payload is generally shorter than the
/// slot it lives in, so every read and write is a byte *range* rather than a
/// whole row; on a 1-D slab `narrow(0, off, len)` and `slice_set(src, 0, off)`
/// express exactly that, contiguously, on either device. A 2-D slab would force
/// every partial write to either pad up to the full stride (moving pad over
/// PCIe, which invariant 8 forbids) or go through raw pointer writes.
#[derive(Debug)]
pub struct Arena {
    /// The slab: `U8`, shape `(chunks * slot_stride(),)`.
    data: Tensor,
    class: SizeClass,
    /// What the slots hold, and so what their stride is. A record arena's stride
    /// cannot be derived from `class` — see [`ArenaKind`].
    kind: ArenaKind,
    location: ArenaLocation,
    /// Index of this arena in the storage map.
    index: usize,
    /// The reservation region this arena's bytes are carved from — `None` for a
    /// CPU arena, whose slab is an ordinary host allocation.
    ///
    /// Owning the handle is what keeps the region out of the free list, so
    /// every path that drops an arena returns its region: release, truncate, or
    /// the whole backing going away. There is no "free the arena" step to
    /// forget, and nothing here calls the CUDA allocator in either direction.
    #[cfg(feature = "cuda")]
    region: Option<RegionHandle>,
}

impl Arena {
    /// Wrap a byte slab that owns its own storage — a CPU arena.
    ///
    /// A GPU arena is carved instead: [`Self::in_region`].
    /// Takes the whole key rather than its parts: the key is what decides the slot
    /// stride, and for a record arena that is carried on the kind rather than derived
    /// from the class, so splitting them here is what would let an arena and the key
    /// it was created from disagree about its own geometry.
    pub(super) fn new(data: Tensor, key: ArenaKey, index: usize) -> Self {
        debug_assert_eq!(data.dtype(), DType::U8, "an arena slab is raw bytes");
        debug_assert_eq!(data.rank(), 1, "an arena slab is flat");
        Self {
            data,
            class: key.class,
            kind: key.kind,
            location: key.location,
            index,
            #[cfg(feature = "cuda")]
            region: None,
        }
    }

    /// Attach the reservation region this arena's bytes are carved from.
    ///
    /// The slab tensor is a lease over the region, so the handle is the only
    /// thing keeping those bytes claimed — and dropping the arena is what
    /// returns them.
    #[cfg(feature = "cuda")]
    pub(super) fn in_region(mut self, region: RegionHandle) -> Self {
        self.region = Some(region);
        self
    }

    /// Stand on `region` instead, `data` its slab, and answer the region left.
    ///
    /// The slots keep their indices, so every gid that names one still does. The
    /// caller has copied the bytes and followed whatever holds a raw address.
    #[cfg(feature = "cuda")]
    fn stand_on(&mut self, region: RegionHandle, data: Tensor) -> Option<RegionHandle> {
        debug_assert_eq!(data.dims(), self.data.dims(), "the same slots, elsewhere");
        self.data = data;
        self.region.replace(region)
    }

    /// This arena's size class.
    pub fn class(&self) -> SizeClass {
        self.class
    }

    /// Byte stride between consecutive chunk slots.
    #[inline]
    pub fn slot_stride(&self) -> usize {
        match self.kind {
            ArenaKind::Band => self.class.bytes(),
            ArenaKind::Record { stride, .. } => stride as usize,
        }
    }

    /// Number of chunk slots.
    #[inline]
    pub fn chunks(&self) -> usize {
        match self.kind {
            ArenaKind::Band => self.class.chunks_per_region(),
            ArenaKind::Record { chunks, .. } => chunks as usize,
        }
    }

    /// This arena's region index — its position in **physical address order**
    /// inside the reservation, which is what a compaction packs toward.
    ///
    /// `None` for a CPU arena, whose slab is an ordinary host allocation and has
    /// no region, and on a build without CUDA.
    ///
    /// Distinct from [`Self::index`], the gid namespace index: that is whatever
    /// the pool handed out and is recycled when an arena is tombstoned, so the
    /// two orders diverge as soon as anything is released. Ordering a compaction
    /// by `index` packs into whichever end of the span the recycling happened to
    /// favour — see `compact_plan::ArenaSlots::rank`.
    #[inline]
    pub(super) fn region_rank(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        return self.region.as_ref().map(|r| r.index());
        #[cfg(not(feature = "cuda"))]
        return None;
    }

    /// The raw byte slab.
    pub(super) fn byte_data(&self) -> &Tensor {
        &self.data
    }

    /// Index of this arena in the storage map.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Where this arena's bytes live.
    pub(super) fn location(&self) -> ArenaLocation {
        self.location
    }

    /// Every arena can accept new chunks: a slot is a slot.
    ///
    /// Under the old Float/Quantized duality only float arenas were
    /// allocatable, because a quantized arena's slots were written by the
    /// convert kernel rather than claimed by the allocator. Classes remove the
    /// distinction.
    pub(super) fn is_allocatable(&self) -> bool {
        true
    }

    /// This arena's address stride and capacity for a slot table. A band's
    /// payload length is the chunk's business, not the arena's — see
    /// `ResolvedArenaInfo`'s "what is deliberately absent".
    pub(super) fn resolved_info(&self) -> ResolvedArenaInfo {
        ResolvedArenaInfo {
            base_ptr: self.base_ptr().unwrap_or(0),
            chunk_byte_stride: self.slot_stride() as i64,
            chunk_capacity: self.chunks() as u32,
        }
    }

    /// Device pointer to slot 0, or `None` for a CPU arena.
    ///
    /// The region's own base, a host field, and never the slab tensor's pointer
    /// asked of the device: that takes a lease of the device's stream, which
    /// waits while another thread's segment records. Every thread's resolved
    /// arena table is built from this under the storage's lock, so a persistence
    /// thread waiting there for a segment held the table the recording thread
    /// needed to end it, and both stood until the lease was refused.
    pub(super) fn base_ptr(&self) -> Option<u64> {
        #[cfg(feature = "cuda")]
        return self.region.as_ref().map(|r| r.base());
        #[cfg(not(feature = "cuda"))]
        return None;
    }

    /// Device pointer to slot `chunk_idx`, or `None` for a CPU arena or an
    /// index past the arena's slots.
    ///
    /// The bounds check is load-bearing: callers hand this address to raw
    /// strided-copy kernels, and an out-of-range index (a stale gid after an
    /// arena release, a corrupted block table) would otherwise become a
    /// silent write into the next arena's bytes — plausible KV, wrong
    /// attention, no error.
    pub(super) fn slot_ptr(&self, chunk_idx: usize) -> Option<u64> {
        if chunk_idx >= self.chunks() {
            return None;
        }
        let base = self.base_ptr()?;
        Some(base + (chunk_idx * self.slot_stride()) as u64)
    }

    /// A typed tensor **view** over `chunk_idx`'s slot, shaped `shape`.
    ///
    /// The view is a lease: it aliases the arena's bytes and its drop never
    /// frees them (`Backing::Lease`). This is
    /// how the contiguous read/write facade still sees a slot as a typed
    /// tensor now that the arena itself is untyped.
    ///
    /// Errors if the requested view would run past the slot stride, so a wrong
    /// shape is a named host error rather than a read into the next tenant.
    #[cfg(feature = "cuda")]
    pub(super) fn slot_view<'a, S: Into<candle::Shape>>(
        &'a self,
        chunk_idx: usize,
        dtype: DType,
        shape: S,
    ) -> Result<LiveTensor<'a>> {
        let shape = shape.into();
        let want = shape.elem_count() * dtype.size_in_bytes();
        let stride = self.slot_stride();
        if want > stride {
            candle::bail!(
                "slot_view: {:?} of {dtype:?} needs {want} B but the slot stride is {stride}",
                shape
            );
        }
        if chunk_idx >= self.chunks() {
            candle::bail!(
                "slot_view: chunk {chunk_idx} out of range (arena holds {})",
                self.chunks()
            );
        }
        let ptr = self.slot_ptr(chunk_idx).ok_or_else(|| {
            candle::Error::Msg("slot_view: arena is not GPU-resident".to_string())
        })?;
        // SAFETY: the bounds check above keeps the view inside slot
        // `chunk_idx`, and zero-on-recycle (invariant 4) means the bytes are
        // always a legal bit pattern. That the slab outlives the view is no
        // longer an obligation here: `'a` ties it to this borrow of the arena.
        unsafe {
            LiveTensor::from_leased_cuda_ptr(
                ptr,
                dtype,
                shape,
                self.data.device(),
                LeaseOrigin::Foreign,
            )
        }
    }

    /// Byte offset of slot `chunk_idx`, bounds-checked against `len`.
    ///
    /// `len` is the band's **payload**, not the stride: the pad between them is
    /// not part of the chunk and must not be copied (invariant 8). The offset,
    /// by contrast, always steps by the stride — deriving it from `len` would
    /// address slot `n` at `n * payload` and walk into a neighbour.
    fn slot_offset(&self, chunk_idx: usize, len: usize) -> Result<usize> {
        let stride = self.slot_stride();
        if len > stride {
            candle::bail!("arena slot: {len} B requested from a {stride} B slot (class {stride})");
        }
        if chunk_idx >= self.chunks() {
            candle::bail!(
                "arena slot: chunk {chunk_idx} out of range (arena holds {})",
                self.chunks()
            );
        }
        Ok(chunk_idx * stride)
    }

    /// A read-only byte view of `len` bytes at the head of slot `chunk_idx`.
    ///
    /// Works on either device — the slab is a plain `U8` tensor, so this is a
    /// contiguous `narrow` rather than a device-pointer lease.
    pub(crate) fn slot_bytes(&self, chunk_idx: usize, len: usize) -> Result<Tensor> {
        let off = self.slot_offset(chunk_idx, len)?;
        self.data.narrow(0, off, len)
    }

    /// Copy the `dst.len()` bytes at the head of slot `chunk_idx` into `dst`.
    ///
    /// A host slab is read in place: one bounds-checked slice of the slab's own
    /// storage, copied once. Through [`Self::slot_bytes`] every band cost a
    /// tensor `narrow`, a fresh `Vec` and a second copy — and lifting a
    /// dialogue's working set warm→hot reads hundreds of thousands of bands,
    /// which ran at ~0.8 GB/s (1.66 s for ~150K tokens). A device slab still
    /// reads through `slot_bytes`, which is the one device-to-host copy it needs.
    pub(crate) fn copy_slot_bytes(&self, chunk_idx: usize, dst: &mut [u8]) -> Result<()> {
        let off = self.slot_offset(chunk_idx, dst.len())?;
        {
            let (storage, layout) = self.data.storage_and_layout();
            if let Storage::Cpu(cpu) = &*storage {
                if !layout.is_contiguous() {
                    candle::bail!("arena slot: a host slab must be one contiguous byte run");
                }
                let start = layout.start_offset() + off;
                let src = cpu
                    .as_slice::<u8>()?
                    .get(start..start + dst.len())
                    .ok_or_else(|| {
                        candle::Error::Msg(format!(
                            "arena slot: bytes {start}..{} lie past the slab",
                            start + dst.len()
                        ))
                    })?;
                dst.copy_from_slice(src);
                return Ok(());
            }
        }
        dst.copy_from_slice(&self.data.narrow(0, off, dst.len())?.to_vec1::<u8>()?);
        Ok(())
    }

    /// Write `bytes` into the head of slot `chunk_idx`.
    ///
    /// The write side of [`Self::copy_slot_bytes`]: a host slab takes the bytes
    /// in place, one bounds-checked copy into its own storage. Through
    /// [`Self::write_slot_bytes`] every band first became a tensor of its own,
    /// and a hot→warm migrate scatters hundreds of thousands of them — ~1.4 µs
    /// a band, ~290 ms of every 120 MiB staging group on Qwen3-30B-A3B. A device
    /// slab still goes through `write_slot_bytes`, which is its one host-to-device
    /// copy.
    pub(crate) fn write_slot_from_bytes(&mut self, chunk_idx: usize, bytes: &[u8]) -> Result<()> {
        let off = self.slot_offset(chunk_idx, bytes.len())?;
        if self.data.device().is_cpu() {
            return self.data.write_host_bytes(off, bytes);
        }
        let src = Tensor::from_slice(bytes, bytes.len(), self.data.device())?;
        self.write_slot_bytes(chunk_idx, &src)
    }

    /// Write `src` (a 1-D `U8` tensor on this arena's device) into the head of
    /// slot `chunk_idx`.
    pub(crate) fn write_slot_bytes(&mut self, chunk_idx: usize, src: &Tensor) -> Result<()> {
        self.write_slot_bytes_at(chunk_idx, 0, src)
    }

    /// Write `src` into slot `chunk_idx` starting `byte_offset` bytes in.
    pub(super) fn write_slot_bytes_at(
        &mut self,
        chunk_idx: usize,
        byte_offset: usize,
        src: &Tensor,
    ) -> Result<()> {
        if src.dtype() != DType::U8 || src.rank() != 1 {
            candle::bail!(
                "write_slot_bytes: expected a 1-D U8 tensor, got {:?} {:?}",
                src.dtype(),
                src.shape()
            );
        }
        let off = self.slot_offset(chunk_idx, byte_offset + src.elem_count())? + byte_offset;
        self.data.slice_set(src, 0, off)
    }

    /// A typed tensor over `elems` elements at the head of slot `chunk_idx`,
    /// shaped `shape`.
    ///
    /// On a GPU arena this is a zero-copy lease over the slab's own bytes, so a
    /// write into the returned tensor lands in the arena. On a CPU arena the
    /// bytes are decoded on the host into a fresh tensor — a *copy*, so use
    /// [`Self::write_slot_typed`] rather than mutating the result.
    pub(crate) fn read_slot_typed<'a, S: Into<candle::Shape>>(
        &'a self,
        chunk_idx: usize,
        dtype: DType,
        shape: S,
    ) -> Result<LiveTensor<'a>> {
        let shape = shape.into();
        #[cfg(feature = "cuda")]
        if self.location == ArenaLocation::Gpu {
            return self.slot_view(chunk_idx, dtype, shape);
        }
        let bytes = self
            .slot_bytes(chunk_idx, shape.elem_count() * dtype.size_in_bytes())?
            .to_vec1::<u8>()?;
        decode_bytes(&bytes, dtype, shape, self.data.device())
    }

    /// Write a typed tensor into slot `chunk_idx`, `elem_offset` elements in.
    ///
    /// The GPU path writes straight into a lease over the slab; the CPU path
    /// encodes `src` to bytes on the host and splices them into the slot. Both
    /// keep the arena itself untyped — the caller's dtype comes from the band's
    /// tag, never from the arena.
    /// `src` may live on an inference wave: the write copies its bytes into the
    /// slot rather than retaining a view, so nothing in the arena outlives the
    /// generation `src` came from.
    pub(crate) fn write_slot_typed(
        &mut self,
        chunk_idx: usize,
        elem_offset: usize,
        src: &candle::LiveTensor<'_>,
    ) -> Result<()> {
        let dtype = src.dtype();
        #[cfg(feature = "cuda")]
        if self.location == ArenaLocation::Gpu {
            let slot_elems = self.slot_stride() / dtype.size_in_bytes();
            let view = self.slot_view(chunk_idx, dtype, slot_elems)?;
            return view.slice_set(&src.flatten_all()?, 0, elem_offset);
        }
        let bytes = encode_bytes(&src.flatten_all()?)?;
        let host = Tensor::from_slice(&bytes, bytes.len(), self.data.device())?;
        self.write_slot_bytes_at(chunk_idx, elem_offset * dtype.size_in_bytes(), &host)
    }

    /// Get the [`ArenaKey`] for this arena.
    ///
    /// Carries the **kind**, so the key round-trips. Rebuilding it as
    /// `ArenaKey::new(class, location)` returned a band key for a record arena — with a
    /// stride taken from `class` that its slots do not have — and since this is where
    /// every key handed to [`ArenaKey::at`] comes from, it defeated that method's whole
    /// purpose before it ran.
    pub fn arena_key(&self) -> ArenaKey {
        ArenaKey {
            class: self.class,
            location: self.location,
            kind: self.kind,
        }
    }

    /// Zero the chunk at `chunk_idx`, to the **full class stride**.
    ///
    /// The stride, not the payload: the next tenant may be any format whose
    /// bytes fit, so leaving the tail of a recycled slot dirty would let the
    /// persist quantize pass read a prior tenant's bytes past `token_count`
    /// (invariant 4).
    ///
    /// On CUDA this is a kernel launch enqueued on the slab's own stream and
    /// returns once queued; same-stream FIFO ordering then guarantees the next
    /// reader sees zeros without an explicit fence. On CPU it runs inline.
    pub(super) fn zero_chunk_at(&mut self, chunk_idx: usize) -> Result<()> {
        let stride = self.slot_stride();
        let zeros = Tensor::zeros(stride, DType::U8, self.data.device())?;
        self.write_slot_bytes(chunk_idx, &zeros)
    }

    /// GPU bytes this arena occupies. Zero for CPU arenas.
    pub fn gpu_memory_bytes(&self) -> usize {
        if self.location != ArenaLocation::Gpu {
            return 0;
        }
        self.data.elem_count()
    }

    /// Label describing this arena's size class and, on the GPU, which region
    /// of the reservation its bytes are.
    ///
    /// The region index is what ties an arena in a table dump to an address:
    /// arena indices are recycled and say nothing about position, while the
    /// region says exactly where in the span the bytes sit — which is the
    /// question when reading an occupancy dump, since the KV side packs
    /// lowest-first and the high end is what a reclaim reaches for.
    pub fn format_label(&self) -> String {
        // A record arena labels itself as one. Reporting `class0` for it made it
        // indistinguishable from the smallest band class in every occupancy and region
        // dump — in a change whose point is making the span's ground accountable.
        let what = self.arena_key().label();
        #[cfg(feature = "cuda")]
        if let Some(region) = self.region.as_ref().map(RegionHandle::index) {
            return format!("{what} r{region}");
        }
        what
    }

    /// Raw device pointer and byte stride for one slot. `None` for CPU arenas.
    #[allow(dead_code)]
    pub(super) fn chunk_copy_span(&self, chunk_idx: usize) -> Option<(u64, u32)> {
        let ptr = self.slot_ptr(chunk_idx)?;
        Some((ptr, self.slot_stride() as u32))
    }
}

/// Host-side widening of a slot's raw bytes into a typed tensor.
///
/// The CPU counterpart of the GPU lease: with the slab untyped there is no
/// way to reinterpret its storage in place on the host, so the bytes are
/// decoded explicitly. Only the four dtypes the KV cache stores are accepted —
/// anything else is a caller error, not a runtime condition.
fn decode_bytes(
    bytes: &[u8],
    dtype: DType,
    shape: candle::Shape,
    device: &candle::Device,
) -> Result<Tensor> {
    match dtype {
        DType::F16 => Tensor::from_iter(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes([c[0], c[1]])),
            device,
        )?
        .reshape(shape),
        DType::BF16 => Tensor::from_iter(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]])),
            device,
        )?
        .reshape(shape),
        DType::F32 => Tensor::from_iter(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            device,
        )?
        .reshape(shape),
        DType::F8E4M3 => {
            Tensor::from_iter(bytes.iter().map(|b| float8::F8E4M3::from_bits(*b)), device)?
                .reshape(shape)
        }
        other => candle::bail!("an arena slot cannot be viewed as {other:?}"),
    }
}

/// The inverse of [`decode_bytes`]: a typed tensor's little-endian image.
fn encode_bytes(src: &candle::LiveTensor<'_>) -> Result<Vec<u8>> {
    fn flatten<T: Copy, const N: usize>(v: Vec<T>, le: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        v.into_iter().flat_map(le).collect()
    }
    let out = match src.dtype() {
        DType::F16 => flatten(src.to_vec1::<half::f16>()?, half::f16::to_le_bytes),
        DType::BF16 => flatten(src.to_vec1::<half::bf16>()?, half::bf16::to_le_bytes),
        DType::F32 => flatten(src.to_vec1::<f32>()?, f32::to_le_bytes),
        DType::F8E4M3 => src
            .to_vec1::<float8::F8E4M3>()?
            .into_iter()
            .map(|v| v.to_bits())
            .collect(),
        other => candle::bail!("an arena slot cannot be written from {other:?}"),
    };
    Ok(out)
}

// ==================== Arena Storage State ====================

/// The mutable state of arena storage - NO LOCKS HERE.
/// All methods on this struct are lock-free and can safely call each other.
/// This is the key to preventing deadlocks: the lock is held by ArenaStorage,
/// and ArenaStorageState methods cannot acquire any locks.
///
/// Per-arena slot allocation state is NOT tracked here — the
/// [`ChunkGidPool`]'s lock-free `ArenaRefcounts` table is the
/// authoritative record of "which chunk slots are live". Storage only
/// keeps the physical arena tensors.
#[derive(Debug)]
pub(crate) struct ArenaStorageState {
    /// The arenas themselves, keyed by arena index.
    arenas: AHashMap<usize, Arena>,
    /// Every arena's resolved geometry, dense by index, as
    /// [`Self::resolved_arena_info`] built it from `arenas`. Taken by every
    /// accessor that can change the arena set, so it is never read across a
    /// change; an arena's geometry is fixed at its creation and its own `&mut`
    /// methods write slot bytes only, so slot writers ([`Self::slots_mut`])
    /// leave it standing.
    resolved: OnceLock<Arc<Vec<ResolvedArenaInfo>>>,
}

impl ArenaStorageState {
    /// Create new empty state.
    fn new() -> Self {
        // Sized to typical steady-state working set: ~30-60 live arenas across
        // all classes (production runs peak around 28). Pre-sizing avoids a
        // chain of ~6 rehash/grow cycles during warmup.
        Self {
            arenas: AHashMap::with_capacity(64),
            resolved: OnceLock::new(),
        }
    }

    /// Every arena's base pointer, slot stride and slot capacity, one entry
    /// per arena index (dense, `0..=max index`; a vacant index is zero).
    ///
    /// Built once per change of the arena set and shared after: a decode
    /// step's header build asks for it on every attention layer, and walking
    /// a deep context's arenas each time was 80 µs a layer.
    pub(super) fn resolved_arena_info(&self) -> Arc<Vec<ResolvedArenaInfo>> {
        Arc::clone(self.resolved.get_or_init(|| {
            let num_arenas = self.arenas.keys().max().map_or(0, |&m| m + 1);
            let mut info = vec![
                ResolvedArenaInfo {
                    base_ptr: 0,
                    chunk_byte_stride: 0,
                    chunk_capacity: 0,
                };
                num_arenas
            ];
            for (&arena_idx, arena) in self.arenas.iter() {
                info[arena_idx] = arena.resolved_info();
            }
            Arc::new(info)
        }))
    }

    /// Get the number of arenas.
    pub(super) fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    /// Get a reference to an arena by index.
    #[allow(dead_code)] // Used for direct arena access in heterogeneous operations
    pub(super) fn arena(&self, idx: usize) -> Option<&Arena> {
        self.arenas.get(&idx)
    }

    /// Get all arenas as a HashMap.
    pub(super) fn arenas(&self) -> &AHashMap<usize, Arena> {
        &self.arenas
    }

    /// The arena at `idx`, to write its slots; the resolved table stays
    /// standing (an arena's geometry is fixed at its creation).
    pub(super) fn arena_mut(&mut self, idx: usize) -> Option<&mut Arena> {
        self.arenas.get_mut(&idx)
    }

    /// The arenas lent for slot writes: no arena can be added or removed
    /// through them, so the resolved table stays standing.
    pub(super) fn slots_mut(&mut self) -> ArenaSlots<'_> {
        ArenaSlots::new(&mut self.arenas)
    }

    /// Check if an arena exists at the given index.
    pub(super) fn has_arena(&self, idx: usize) -> bool {
        self.arenas.contains_key(&idx)
    }

    /// Truncate arenas to the given count.
    pub(super) fn truncate(&mut self, count: usize) {
        self.resolved.take();
        self.arenas.retain(|&k, _| k < count);
    }

    /// Get the ArenaKey for a specific arena.
    pub(super) fn arena_key(&self, arena_idx: usize) -> Option<ArenaKey> {
        self.arenas.get(&arena_idx).map(|a| a.arena_key())
    }

    /// Insert a freshly created arena into storage. Slot-level allocation
    /// state lives in the [`ChunkGidPool`]; storage only owns the tensor.
    pub(super) fn push_arena(&mut self, arena: Arena, arena_idx: usize) {
        self.resolved.take();
        self.arenas.insert(arena_idx, arena);
    }

    /// Stand `arena_idx` on `region` ([`Arena::stand_on`]) and answer the region it
    /// left, `None` for an arena that is not here or stood on none.
    #[cfg(feature = "cuda")]
    pub(super) fn move_arena(
        &mut self,
        arena_idx: usize,
        region: RegionHandle,
        data: Tensor,
    ) -> Option<RegionHandle> {
        self.resolved.take();
        self.arenas.get_mut(&arena_idx)?.stand_on(region, data)
    }

    /// Release an empty arena, removing it from storage and freeing its GPU tensors.
    pub(super) fn release_arena(&mut self, arena_idx: usize) {
        self.resolved.take();
        self.arenas.remove(&arena_idx);
    }

    /// Check if an arena at the given index can have chunks allocated into it.
    pub(super) fn is_allocatable(&self, arena_idx: usize) -> bool {
        if let Some(arena) = self.arenas.get(&arena_idx) {
            arena.is_allocatable()
        } else {
            false
        }
    }
}

// ==================== Arena Diagnostic Row ====================

/// Per-arena diagnostic data for the arena table report.
#[derive(Debug, Clone)]
pub(crate) struct ArenaRow {
    /// Arena slot index in the storage vector.
    pub arena_idx: usize,
    /// Human-readable type label, e.g. "class1152 Gpu".
    pub type_label: String,
    /// True if this slot has been tombstoned (GPU tensors freed, not allocatable).
    pub is_tombstone: bool,
    /// Maximum chunks this arena can hold (0 for tombstones).
    pub capacity: usize,
    /// High-water mark: highest chunk index ever handed out from this arena.
    pub hwm: usize,
    /// Number of chunks currently in active use (patched by backing from pool).
    pub active: usize,
    /// Number of freed chunks sitting in the free list (patched by backing from pool).
    pub free_list: usize,
    /// GPU memory in bytes currently occupied by this arena (0 for tombstones/CPU).
    pub gpu_bytes: usize,
}

impl ArenaRow {
    /// Return the number of "wasted" slots = free_list + (capacity - hwm).
    #[allow(dead_code)]
    pub fn fragmented_chunks(&self) -> usize {
        self.free_list
    }

    /// Return true if every capacity slot is actively in use.
    pub fn is_full(&self) -> bool {
        !self.is_tombstone && self.capacity > 0 && self.active >= self.capacity
    }

    /// Return true if the arena has capacity but zero active chunks.
    pub fn is_empty(&self) -> bool {
        !self.is_tombstone && self.capacity > 0 && self.active == 0
    }
}

impl ArenaStorageState {
    /// Build a per-arena diagnostic row for every slot, sorted by index.
    ///
    /// `capacity` is the class's slot count. `active`, `free_list`, and `hwm`
    /// are placeholders here — `backing/arena_census.rs` patches them in from the
    /// [`ChunkGidPool`] (the authoritative per-slot owner) before exposing rows
    /// to callers.
    pub(super) fn arena_rows(&self) -> Vec<ArenaRow> {
        let mut indices: Vec<usize> = self.arenas.keys().copied().collect();
        indices.sort_unstable();
        indices
            .iter()
            .map(|&idx| {
                let arena = &self.arenas[&idx];
                ArenaRow {
                    arena_idx: idx,
                    type_label: format!("{} {:?}", arena.format_label(), arena.location()),
                    is_tombstone: false,
                    capacity: arena.chunks(),
                    hwm: 0,
                    active: 0,
                    free_list: 0,
                    gpu_bytes: arena.gpu_memory_bytes(),
                }
            })
            .collect()
    }
}

// ==================== Arena Storage ====================

/// Storage for KV arenas - supports heterogeneous classes and locations.
///
/// # Deadlock Prevention
///
/// This type uses a single RwLock over ArenaStorageState. All mutable operations
/// go through `write()` which takes a closure. This design makes deadlocks impossible:
///
/// 1. There is only ONE lock - no lock ordering issues
/// 2. ArenaStorageState has NO locks - its methods can't accidentally re-acquire
/// 3. The closure pattern prevents holding the lock while calling back into ArenaStorage
/// 4. Immutable config (format, location) is outside the lock for lock-free access
#[derive(Debug)]
pub(crate) struct ArenaStorage {
    /// All mutable state behind a single lock.
    state: RwLock<ArenaStorageState>,
    /// Default K format for new sealed chunks (immutable, lock-free access).
    default_format: KvFormat,
    /// Default V format for new sealed chunks (immutable, lock-free access).
    default_v_format: KvFormat,
    /// Default location for new arenas (immutable, lock-free access).
    default_location: ArenaLocation,
}

impl ArenaStorage {
    /// Create new arena storage with defaults.
    pub(super) fn new(k_format: KvFormat, v_format: KvFormat, location: ArenaLocation) -> Self {
        Self {
            state: RwLock::new(ArenaStorageState::new()),
            default_format: k_format,
            default_v_format: v_format,
            default_location: location,
        }
    }

    /// Check if default format is quantized (lock-free).
    pub(super) fn is_quantized(&self) -> bool {
        self.default_format.is_quantized()
    }

    /// Get the default KvFormat for new sealed chunks (lock-free).
    pub(super) fn k_format(&self) -> KvFormat {
        self.default_format
    }

    /// Get the default V KvFormat for new sealed chunks (lock-free).
    pub(super) fn v_format(&self) -> KvFormat {
        self.default_v_format
    }

    /// Get the default location for new arenas (lock-free).
    pub(super) fn default_location(&self) -> ArenaLocation {
        self.default_location
    }

    /// Get the DType for default format, or None if quantized (lock-free).
    #[allow(dead_code)]
    pub(super) fn dtype(&self) -> Option<DType> {
        self.default_format.dtype()
    }

    /// Execute a read operation on the arena state.
    /// The closure receives an immutable reference to the state.
    pub(super) fn read<R>(&self, f: impl FnOnce(&ArenaStorageState) -> R) -> Result<R> {
        let guard = self
            .state
            .read()
            .map_err(|_| candle::Error::Msg("arena storage lock poisoned".into()))?;
        Ok(f(&guard))
    }

    /// Execute a write operation on the arena state.
    /// The closure receives a mutable reference to the state.
    pub(super) fn write<R>(&self, f: impl FnOnce(&mut ArenaStorageState) -> R) -> Result<R> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| candle::Error::Msg("arena storage lock poisoned".into()))?;
        Ok(f(&mut guard))
    }

    /// Execute a fallible write operation on the arena state.
    /// The closure receives a mutable reference and can return a Result.
    pub(super) fn try_write<R>(
        &self,
        f: impl FnOnce(&mut ArenaStorageState) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| candle::Error::Msg("arena storage lock poisoned".into()))?;
        f(&mut guard)
    }

    // ==================== Convenience methods ====================
    // These acquire the lock internally for simple operations.
    // For complex operations, use read()/write() directly.

    /// Get the number of arenas currently allocated.
    pub(super) fn arena_count(&self) -> Result<usize> {
        self.read(|s| s.arena_count())
    }

    /// Truncate arenas to the given count.
    pub(super) fn truncate_arenas(&self, count: usize) -> Result<()> {
        self.write(|s| s.truncate(count))
    }

    /// Get the ArenaKey for a specific arena.
    #[allow(dead_code)] // Used for arena key lookups during heterogeneous operations
    pub(super) fn arena_key(&self, arena_idx: usize) -> Result<ArenaKey> {
        self.read(|s| {
            s.arena_key(arena_idx)
                .ok_or_else(|| candle::Error::Msg(format!("arena {} not found", arena_idx)))
        })?
    }

    /// Check if an arena at the given index can have chunks allocated into it.
    #[allow(dead_code)]
    pub(super) fn is_allocatable(&self, arena_idx: usize) -> Result<bool> {
        self.read(|s| s.is_allocatable(arena_idx))
    }

    /// Release an empty arena, freeing its GPU tensors.
    /// Called by compact_arenas after the pool has tombstoned the arena.
    pub(super) fn release_arena(&self, arena_idx: usize) -> Result<()> {
        self.write(|s| s.release_arena(arena_idx))?;
        Ok(())
    }

    /// Build per-arena diagnostic rows. The `active` and `free_list` fields
    /// are set to zero/storage-local values; backing.rs patches them from pool data.
    pub(super) fn arena_rows(&self) -> Result<Vec<ArenaRow>> {
        self.read(|s| s.arena_rows())
    }

    /// Return the raw device pointer and byte stride for a specific chunk.
    #[allow(dead_code)]
    pub(super) fn chunk_copy_span(&self, arena_idx: usize, chunk_idx: usize) -> Result<(u64, u32)> {
        self.read(|s| {
            s.arena(arena_idx)
                .and_then(|arena| arena.chunk_copy_span(chunk_idx))
                .ok_or_else(|| {
                    candle::Error::Msg(format!(
                        "arena {} chunk {} has no GPU copy span",
                        arena_idx, chunk_idx
                    ))
                })
        })?
    }
}
