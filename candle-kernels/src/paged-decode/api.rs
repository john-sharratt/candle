//! FFI bindings for paged decode attention kernels
//!
//! # The QSA selection arguments
//!
//! Every entry point ends with `sel_entries` / `sel_cnt` / `sel_stride` /
//! `sel_ratio`: the block-sparse selection Qwen3.8-Flash-Next's full-attention
//! layers read through (`candle-kernels/src/qsa_select.cuh`, defined by
//! `models::qwen4exp::qsa_select`). One row per SLOT — decode is one query per
//! slot. A null `sel_entries` is a full causal read, which is what every other
//! model passes.

//!
//! # The reading adapter's arguments
//!
//! The BF16 entry points end with `ra_slot_cls` and `ra_w`
//! (`candle-kernels/src/reading_adapter.cuh`, `docs/kv_reading_adapter.md`
//! §3.3): one device pointer per slot to that slot's class table (a byte per
//! slice, a null entry for a slot with none) and the layer's adapter weights.
//! A null `ra_slot_cls` or a null `ra_w.w_x` is no adapter: the base kernels.

use core::ffi::c_void;

use crate::rope::RopeRungsFfi;

/// One KV layer's reading-adapter weights as the kernels read them
/// (`AdapterWeights` in `reading_adapter.cuh`): BF16, per KV head back to
/// back, `w_x` `[head_dim][head_dim]`, `a` `[rank][head_dim]` and `w_core`
/// `[classes][rank][head_dim]`. A null `w_x` is no adapter. `cls_k`, the
/// class K offsets `[n_kv_head][classes][head_dim]` the decode kernel biases
/// a corrected key's score by (`docs/kv_placed_unmask_theory.md` §4); null is
/// none.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AdapterWeightsFfi {
    pub w_x: *const c_void,
    pub a: *const c_void,
    pub w_core: *const c_void,
    pub rank: i32,
    pub cls_k: *const c_void,
}

impl AdapterWeightsFfi {
    /// No adapter.
    pub const NONE: Self = Self {
        w_x: core::ptr::null(),
        a: core::ptr::null(),
        w_core: core::ptr::null(),
        rank: 0,
        cls_k: core::ptr::null(),
    };
}

/// The allocator every launcher's grow-only scratch is taken from: `bytes` of
/// device memory on device `device`, held until released, or null when none can
/// be had (`grow_scratch.cuh`).
pub type KernelScratchFn = unsafe extern "C" fn(device: i32, bytes: usize) -> *mut c_void;

/// Give back a block [`KernelScratchFn`] returned, which a launcher has just
/// replaced with a larger one. Launches queued or recorded before the call may
/// still read it.
pub type KernelScratchReleaseFn = unsafe extern "C" fn(device: i32, block: *mut c_void);

extern "C" {
    /// Install the allocator the launchers' grow-only scratch comes from, and the
    /// release a replaced block goes back through. Called once, before any launch
    /// that grows a scratch.
    pub fn candle_set_kernel_scratch(take: KernelScratchFn, release: KernelScratchReleaseFn);

    /// Set the scratch epoch. A launcher holding a block taken in another epoch
    /// gives it back and takes a fresh one at its next launch — how a block carved
    /// for one forward is never read by a launch after it.
    pub fn candle_set_kernel_scratch_epoch(epoch: u64);

    // ========================================================================
    // Per-dtype dispatchers — persistent slot buffer API
    // Takes a single `headers_ptr` pointing to SlotHeader[num_active_slots] on GPU.
    // ========================================================================

    /// Returns 0 on success; nothing was launched and the output holds no
    /// result on any other value:
    /// - 1 — the launch needed the split-KV partial pool and its allocation
    ///   failed (VRAM exhausted);
    /// - 2 — the dispatch reached a route its head geometry excludes (an
    ///   8-warp launch at head_dim 256, or the warp=head kernel at 8 warps
    ///   and head_dim >= 128), whose kernel is not compiled in: a routing
    ///   fault, never a resource condition.
    pub fn run_paged_decode_fp16(
        q_ptr: *const c_void,
        headers_ptr: *const u8,
        o_ptr: *mut c_void,
        num_active_slots: i32,
        n_q_head: i32,
        n_kv_head: i32,
        head_dim: i32,
        softmax_scale: f32,
        k_new: *const c_void,
        v_new: *const c_void,
        rungs: RopeRungsFfi,
        rope_interleaved: i32,
        stream: *mut c_void,
        sel_entries: *const u32,
        sel_cnt: *const u32,
        sel_pages: *const u32,
        sel_page_win: *const u32,
        sel_stride: i32,
        sel_ratio: i32,
        ra_slot_cls: *const u64,
        ra_w: AdapterWeightsFfi,
    ) -> i32;

    /// See [`run_paged_decode_fp16`] for the return-code contract.
    pub fn run_paged_decode_bf16(
        q_ptr: *const c_void,
        headers_ptr: *const u8,
        o_ptr: *mut c_void,
        num_active_slots: i32,
        n_q_head: i32,
        n_kv_head: i32,
        head_dim: i32,
        softmax_scale: f32,
        k_new: *const c_void,
        v_new: *const c_void,
        rungs: RopeRungsFfi,
        rope_interleaved: i32,
        stream: *mut c_void,
        sel_entries: *const u32,
        sel_cnt: *const u32,
        sel_pages: *const u32,
        sel_page_win: *const u32,
        sel_stride: i32,
        sel_ratio: i32,
        ra_slot_cls: *const u64,
        ra_w: AdapterWeightsFfi,
    ) -> i32;

    /// B2: decode with fused q8a128 context output (head_dim 128 or 256). Writes the per-head
    /// attention context directly as q8a1024 blocks into `q8_out` (no FP store + standalone
    /// quantize), feeding `o_proj` via the int8 path. `gate` (nullable, fp16) folds the output
    /// gate `sigmoid(g) ⊙ ctx` into the combine — the gated lineages' post-attention gate with
    /// no extra launches. A slot's `n_q_head × head_dim` gate values are contiguous;
    /// consecutive slots are `gate_slot_stride` elements apart, so the gate may be a strided
    /// view of the fused `[q | gate]` projection with no copy (pass 0 when fully contiguous).
    /// Returns 0 on success, nonzero when the partial pool (required by every q8 emit) could
    /// not be allocated — nothing was launched and `q8_out` holds no result.
    pub fn run_paged_decode_fp16_q8(
        q_ptr: *const c_void,
        headers_ptr: *const u8,
        q8_out: *mut c_void,
        gate: *const c_void,
        gate_slot_stride: i64,
        num_active_slots: i32,
        n_q_head: i32,
        n_kv_head: i32,
        head_dim: i32,
        softmax_scale: f32,
        k_new: *const c_void,
        v_new: *const c_void,
        rungs: RopeRungsFfi,
        rope_interleaved: i32,
        stream: *mut c_void,
        sel_entries: *const u32,
        sel_cnt: *const u32,
        sel_pages: *const u32,
        sel_page_win: *const u32,
        sel_stride: i32,
        sel_ratio: i32,
        ra_slot_cls: *const u64,
        ra_w: AdapterWeightsFfi,
    ) -> i32;

    /// B2 bf16 sibling of [`run_paged_decode_fp16_q8`] (`gate` is bf16).
    pub fn run_paged_decode_bf16_q8(
        q_ptr: *const c_void,
        headers_ptr: *const u8,
        q8_out: *mut c_void,
        gate: *const c_void,
        gate_slot_stride: i64,
        num_active_slots: i32,
        n_q_head: i32,
        n_kv_head: i32,
        head_dim: i32,
        softmax_scale: f32,
        k_new: *const c_void,
        v_new: *const c_void,
        rungs: RopeRungsFfi,
        rope_interleaved: i32,
        stream: *mut c_void,
        sel_entries: *const u32,
        sel_cnt: *const u32,
        sel_pages: *const u32,
        sel_page_win: *const u32,
        sel_stride: i32,
        sel_ratio: i32,
        ra_slot_cls: *const u64,
        ra_w: AdapterWeightsFfi,
    ) -> i32;

    /// Regression-test entry for the int8 m16n8k32 MMA fragment loaders.
    /// Computes `C[16][8] = A[16][32] · B[8][32]ᵀ` (row-major int8 `A`/`B`, int32
    /// `C`) via `load_a_frag_m16k32` / `load_b_frag_n8k32` / `mma_int8_m16n8k32`
    /// — the exact path the int8 decode QK dot uses. A fragment-layout
    /// regression makes `C` disagree with a CPU reference. Single warp; test-only.
    pub fn mma_int8_m16n8k32_test(a: *const i8, b: *const i8, c: *mut i32, stream: *mut c_void);
}
