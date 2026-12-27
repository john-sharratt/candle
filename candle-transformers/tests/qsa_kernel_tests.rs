//! QSA block-sparse selection, at the kernel boundary.
//!
//! The paged decode and prefill kernels take a per-query selection
//! (`candle-kernels/src/qsa_select.cuh`) built from the packing in
//! `models::qwen4exp::qsa_select`. Two properties pin it:
//!
//! 1. **Selecting everything is the old behaviour.** A selection whose rows
//!    are marked dense, and one that names every block explicitly (so the
//!    kernel's binary search actually runs), must both reproduce the
//!    unselected kernel's output. This catches an off-by-one in the position
//!    arithmetic, a mis-indexed row, and any perturbation of the softmax the
//!    mask was not supposed to cause. It is checked to a couple of BF16 ulps
//!    rather than bit for bit: the launcher sizes the split factor from the
//!    selection's row pitch, so a selected run walks the same tokens in a
//!    different number of splits and merges its fp32 partials in a different
//!    order. A mask bug moves the output by orders of magnitude more.
//!
//! 2. **An unselected token cannot influence the answer.** Rebuild the history
//!    with *different values* at every unselected position and the output must
//!    not move by one bit — the two runs do identical work in identical order,
//!    so this one needs no tolerance. This is the property QSA actually claims,
//!    and it is checkable without reimplementing the kernel's int8 arithmetic:
//!    nothing about the reference has to be computed, only that two runs agree.
//!    The same comparison run without the selection must DISAGREE — otherwise
//!    the test would pass on a kernel that ignores the selection entirely.
//!
//! The arenas are float BF16, which is what the engine runs (`k_format`
//! `Float(BF16)`): per-element storage, so changing an unselected token's
//! value cannot move a selected token's stored bits through a shared
//! quantization scale.
//!
//! Geometries cover all three decode routes the launcher dispatches between —
//! `heads_per_group` 12 at head_dim 256 (the warp=head kernel, which is
//! Qwen3.8-Flash-Next's own shape), 2 at 128 (batched-M MMA), and 2 at 64
//! (warp-stripe) — and the prefill kernel at 256 and 128.

#![cfg(feature = "cuda")]

use candle::quantized::cuda::shuffled_pal_map;
use candle::quantized::pinned_staging::{Generation, GpuBuf, PinnedBuf, PinnedStager};
use candle::{DType, Device, Result, Tensor};
use candle_nn::kv_cache::{
    quantize_sealed_in_place, ArenaFormatTag, ChunkedKvBacking, CompressionPolicy, HeadGids,
    KvCache, PrefillKvStageLayout, PrefillLaunchBounds, QuantFormat, SealedSequence, CHUNK_SIZE,
    N_PALETTE,
};
use candle_transformers::models::prefill_utils::{
    paged_decode_attn, paged_prefill_batched, paged_prefill_batched_bounded,
    paged_prefill_kv_stage, KvStageHost,
};
use candle_transformers::models::qsa_selection::QsaSelection;
use candle_transformers::models::qwen4exp::qsa_select::{entry_block, pack_entry, DENSE_ROW};
use candle_transformers::models::rope_schedule::{RopeRungs, RopeSchedule, Rung};
use candle_transformers::models::slot_header::{SlotHeaderHost, SLOT_HEADER_BYTES};
use candle_transformers::models::slot_state::{
    tensor_u8_device_ptr, SlotStateHost, TokenSliceHost,
};
use std::sync::{Arc, Mutex, MutexGuard};

// One GPU, one process-global quantized arena table — same serialization rule
// as the other kernel test binaries.
static GPU_SERIAL: Mutex<()> = Mutex::new(());

fn gpu_serial() -> MutexGuard<'static, ()> {
    GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const MAX_BLOCKS: usize = 64;
const RATIO: usize = 4;

#[derive(Clone, Copy)]
struct Geom {
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
}

fn pseudo(i: usize, j: usize, k: usize, seed: u64) -> f32 {
    let mut x = (i as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add((k as u64).wrapping_mul(0x1656_67B1_9E37_79F9))
        .wrapping_add(seed.wrapping_mul(0x94D0_49BB_1331_11EB));
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as i64 as f32) / (i64::MAX as f32) * 0.5
}

/// Flat `[n, n_head, hd]` Q and `[n, n_kv_head, hd]` K/V, BF16.
///
/// `alt` names the positions whose K/V are **negated** — the history a run is
/// not allowed to look at.
///
/// Negation, not a different seed, because the int8 kernels quantize some
/// operands over a span wider than one token: the prefill kernel's FP-fallback
/// V requant takes its scale as a max-abs per (dim, 32-token tile). A perturbed
/// magnitude anywhere in a tile therefore moves the *quantization* of the
/// selected tokens beside it — a numerical shift the mask cannot prevent, and
/// one the kernel already has for causally-dead columns. Flipping signs leaves
/// every magnitude, and so every scale, exactly where it was, while changing
/// the value any read of that token would return.
fn make_qkv(
    g: Geom,
    n_tokens: usize,
    seed: u64,
    alt: &[bool],
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    make_qkv_at(g, 0, n_tokens, seed, alt, device)
}

/// [`make_qkv`] for a segment starting at absolute token `base`.
///
/// The values are a function of the absolute token index, so a history built in
/// segments is bit-identical to the same history built in one call — which is
/// what lets the depth cases avoid materialising a multi-gigabyte query tensor.
fn make_qkv_at(
    g: Geom,
    base: usize,
    n_tokens: usize,
    seed: u64,
    alt: &[bool],
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut q = Vec::with_capacity(n_tokens * g.n_head * g.head_dim);
    for local in 0..n_tokens {
        for h in 0..g.n_head {
            for d in 0..g.head_dim {
                q.push(pseudo(base + local, h, d, seed ^ 0x111));
            }
        }
    }
    let (k, v) = make_kv_at(g, base, n_tokens, seed, alt, device)?;
    Ok((
        Tensor::from_vec(q, (n_tokens, g.n_head, g.head_dim), device)?.to_dtype(DType::BF16)?,
        k,
        v,
    ))
}

/// The K and V of [`make_qkv_at`], without the Q.
///
/// A history is built by prefilling it, and what a history needs from that
/// prefill is the K and V it leaves in the cache: the prefill's own output is
/// dropped. Q is `n_head` times K's width, and at a 32K-token depth on
/// 24 heads × 256 dims its hash-per-element generation is two hundred million
/// values of host work for an answer nobody reads.
fn make_kv_at(
    g: Geom,
    base: usize,
    n_tokens: usize,
    seed: u64,
    alt: &[bool],
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let mut k = Vec::with_capacity(n_tokens * g.n_kv_head * g.head_dim);
    let mut v = Vec::with_capacity(n_tokens * g.n_kv_head * g.head_dim);
    for local in 0..n_tokens {
        let t = base + local;
        let sign = if alt.get(local).copied().unwrap_or(false) {
            -1.0
        } else {
            1.0
        };
        for h in 0..g.n_kv_head {
            for d in 0..g.head_dim {
                k.push(sign * pseudo(t, h, d, seed ^ 0x222));
                v.push(sign * pseudo(t, h, d, seed ^ 0x333));
            }
        }
    }
    Ok((
        Tensor::from_vec(k, (n_tokens, g.n_kv_head, g.head_dim), device)?.to_dtype(DType::BF16)?,
        Tensor::from_vec(v, (n_tokens, g.n_kv_head, g.head_dim), device)?.to_dtype(DType::BF16)?,
    ))
}

/// Plain base-10000 RoPE over the full head as a single stated rung. The
/// factored table covers every position, so no case sizes it by depth.
fn rope_of(g: Geom, device: &Device) -> Result<RopeRungs> {
    let inv_freq: Vec<f32> = (0..g.head_dim / 2)
        .map(|i| 1f32 / 10000f32.powf(2.0 * i as f32 / g.head_dim as f32))
        .collect();
    RopeRungs::new(&RopeSchedule::stated(inv_freq, usize::MAX)?, device)
}

/// A prefilled slot of `history` tokens, with the K/V at `alt` positions drawn
/// from a different seed.
fn build_history_slot(
    g: Geom,
    history: usize,
    seed: u64,
    alt: &[bool],
    rope: &RopeRungs,
    stager: &PinnedStager,
    device: &Device,
) -> Result<(ChunkedKvBacking, KvCache)> {
    build_history_slot_after(g, history, seed, alt, rope, stager, device, 0)
}

/// [`build_history_slot`] behind a hole of `front` positions: the history is
/// read from `front` on.
#[allow(clippy::too_many_arguments)]
fn build_history_slot_after(
    g: Geom,
    history: usize,
    seed: u64,
    alt: &[bool],
    rope: &RopeRungs,
    stager: &PinnedStager,
    device: &Device,
    front: usize,
) -> Result<(ChunkedKvBacking, KvCache)> {
    // Capacity from the history, not a fixed constant: [`MAX_BLOCKS`] is sized
    // for the 100-token cases and holds 2,048 tokens, so a depth case sized by
    // it would run off the end of the backing — reading garbage at 8K and
    // faulting at 32K.
    let blocks = MAX_BLOCKS.max(history.div_ceil(CHUNK_SIZE) + 2);
    let backing = ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, device, blocks)?;
    let mut cache = KvCache::new(2, 64);
    cache.force_dtype(DType::BF16);
    cache.set_chunked_backing(&backing, 0, None)?;
    // Pending on the bound slot before it holds a chunk, so the history's first
    // chunk takes it as its lead.
    backing.push_position_gap(0, front)?;

    backing.ensure_for_batch_entries(&[(0, 0)], history)?;

    // One call, which caps the reachable depth: the query side of a prefill is
    // `history × n_head × head_dim`, so at 256K and this geometry it is a 2 GiB
    // tensor — past what 32-bit element offsets address, and the fault it
    // produces (`CUDA_ERROR_ILLEGAL_ADDRESS`) reads exactly like a kernel bug.
    // 128K fits; 256K needs this filled a segment at a time, and a first attempt
    // at that changed the history the depth case builds (the write position and
    // rope base both come off the cache's own length, and getting that wrong is
    // silent), so it is left as the harness's known ceiling rather than a
    // half-verified builder.
    // The prefill's output is dropped below, so its Q is zeros: only the K and V
    // it writes into the cache are the history (see [`make_kv_at`]).
    let (k, v) = make_kv_at(g, 0, history, seed, alt, device)?;
    let q = Tensor::zeros((history, g.n_head, g.head_dim), DType::BF16, device)?;
    // **Each row attends its own tail block and nothing else.** The output is
    // dropped and the K and V the launch writes do not depend on what its rows
    // read, so a full causal walk here was `history²` of attention for nothing:
    // at 128K it was 45 s of a 45 s test. Read through one block per row, the
    // build is linear in depth and leaves the same cache, bit for bit — every
    // card-independent golden in this file reads a history built this way.
    let tail_only: Vec<Vec<u32>> = (0..history)
        .map(|t| budget_row(t + 1, RATIO, 0).0)
        .collect();
    let tail_only = selection(&tail_only, device)?;
    backing.ensure_for_batch_entries(&[(0, 0)], history)?;
    let generation = stager.begin_generation();
    {
        let mut caches_arr: [&mut KvCache; 1] = [&mut cache];
        let _ = paged_prefill_batched(
            None,
            &mut caches_arr[..],
            &[0],
            &q,
            &k,
            &v,
            1,
            &[history],
            g.n_head,
            g.n_kv_head,
            g.head_dim,
            None,
            rope,
            false,
            &generation,
            &std::cell::RefCell::new(None),
            Some(&tail_only),
        )?;
    }
    cache.set_current_seq_len(history)?;
    Ok((backing, cache))
}

/// Slot 0's history re-sealed through the compression policy at `level`, on
/// `slot` of the same backing: the committed chunks recorded as a turn,
/// quantized in place (the policy picks each `(head, palette)` band's format
/// against its own error threshold), injected at the tail of `slot` behind a
/// primed writer chunk. This is what every chunk behind the live one looks
/// like once the seal path has run over it, so a decode against it exercises
/// the kernel's quant staging and readthrough rather than the BF16 element
/// decode the float slot measures.
///
/// Returns the bound cache and a histogram of the formats the policy chose,
/// `(k_fmt, v_fmt) → bands`, so the column names what it measured.
/// One `(k_fmt, v_fmt)` pair and how many bands the seal gave it.
type FormatBandCount = ((ArenaFormatTag, ArenaFormatTag), usize);

fn seal_history(
    backing: &ChunkedKvBacking,
    history: usize,
    level: u8,
    slot: usize,
    device: &Device,
) -> Result<(KvCache, Vec<FormatBandCount>)> {
    seal_history_with(
        backing,
        history,
        &CompressionPolicy::new(level),
        slot,
        device,
    )
}

/// [`seal_history`] through `policy` rather than a level's production one.
fn seal_history_with(
    backing: &ChunkedKvBacking,
    history: usize,
    policy: &CompressionPolicy,
    slot: usize,
    device: &Device,
) -> Result<(KvCache, Vec<FormatBandCount>)> {
    // The history alone: launches against the float slot have appended past
    // it, and a history off the chunk grid seals as a partial chunk — the
    // gap shape every turn boundary leaves behind.
    backing.truncate_sequence_to_tokens(0, history)?;
    let src = backing.record_turn(0)?;
    let copy_stream = match device {
        Device::Cuda(d) => d.cuda_stream(),
        _ => unreachable!("gated on a CUDA device"),
    };
    let mut pinned: Option<PinnedBuf> = None;
    let warm =
        quantize_sealed_in_place(backing, &[&src], policy, device, &copy_stream, &mut pinned)?;
    copy_stream
        .synchronize()
        .map_err(|e| candle::Error::Msg(format!("seal sync: {e}")))?;
    let warm = warm.into_iter().next().expect("one sealed in → one out");

    let mut formats: Vec<((ArenaFormatTag, ArenaFormatTag), usize)> = Vec::new();
    for c in &warm.chunks {
        for (k, v) in c.k_fmt.iter().zip(c.v_fmt.iter()) {
            let key = (ArenaFormatTag::from_u8(*k), ArenaFormatTag::from_u8(*v));
            match formats.iter_mut().find(|(f, _)| *f == key) {
                Some((_, n)) => *n += 1,
                None => formats.push((key, 1)),
            }
        }
    }
    // Descending by band count, so the dominant format leads the report.
    formats.sort_by_key(|f| std::cmp::Reverse(f.1));
    let bands = warm.chunks.len() * warm.chunks[0].k_fmt.len();
    assert_eq!(
        formats.iter().map(|(_, n)| n).sum::<usize>(),
        bands,
        "every (chunk, head, palette) band carries a recorded format"
    );
    assert_eq!(
        warm.chunks[0].k_fmt.len() % N_PALETTE,
        0,
        "formats are recorded per (head, palette)"
    );

    let mut cache = KvCache::new(2, 64);
    cache.force_dtype(DType::BF16);
    cache.set_chunked_backing(backing, slot, None)?;
    backing.inject_sealed_at_tail(slot, &warm)?;
    backing.push_empty_writer_chunk(slot)?;
    cache.set_current_seq_len(warm.token_count)?;
    Ok((cache, formats))
}

/// One slot's device-side decode metadata — slot header, slice table and
/// kvhead records — exactly as `build_decode_metadata` builds it. The tensors
/// and the staging generation stay alive for as long as the header is
/// launched against.
struct SlotHeaders {
    headers: GpuBuf,
    _headers_dev: Tensor,
    _generation: Generation,
    _records: Tensor,
    _slices: Tensor,
}

impl SlotHeaders {
    fn build(
        g: Geom,
        backing: &ChunkedKvBacking,
        cache: &KvCache,
        stager: &PinnedStager,
        device: &Device,
    ) -> Result<Self> {
        let seq_offset = cache.current_seq_len();
        let slot = cache
            .k_cache()
            .chunked_slot()
            .expect("cache bound to a chunked backing");
        // Ensure the write chunk first, then resolve the arenas: a history that
        // ends on an arena's last chunk puts the write chunk in a new arena, and
        // a table resolved before it exists names that arena's base as 0.
        backing.ensure_for_batch_entries(&[(slot, seq_offset)], 1)?;
        let arena_info = backing.resolve_arena_info()?;

        let chunks = cache
            .k_cache()
            .chunked_live_chunks_as_sealed()
            .unwrap_or_default();
        let writer_start = cache.k_cache().chunked_writer_start_idx().unwrap_or(0);

        let mut slot = SlotStateHost::from_sealed_chunks(
            &chunks,
            g.n_kv_head,
            g.head_dim,
            &arena_info,
            writer_start,
            false,
        );
        slot.extend_for_write_region(1, CHUNK_SIZE);

        let mut records_buf: Vec<u8> = Vec::new();
        let mut rec_offset: Vec<Option<usize>> = Vec::with_capacity(slot.slices.len());
        for s in &slot.slices {
            if s.meta.is_some() {
                rec_offset.push(None);
            } else {
                rec_offset.push(Some(records_buf.len()));
                s.serialize_record(&mut records_buf, None);
            }
        }
        let records = if records_buf.is_empty() {
            Tensor::zeros(1, DType::U8, device)?
        } else {
            Tensor::from_slice(&records_buf, records_buf.len(), device)?
        };
        let records_base = tensor_u8_device_ptr(&records)?;

        let mut slice_buf =
            Vec::with_capacity(slot.slices.len() * TokenSliceHost::SLICE_HEADER_SIZE);
        for (s, off) in slot.slices.iter().zip(&rec_offset) {
            let kvheads_ptr = match s.meta.as_ref() {
                Some(m) => m.device_addr(),
                None => records_base + off.expect("non-meta slice has a record offset") as u64,
            };
            s.serialize_slice_header(&mut slice_buf, kvheads_ptr);
        }
        let slices = Tensor::from_slice(&slice_buf, slice_buf.len(), device)?;
        let slices_base_ptr = tensor_u8_device_ptr(&slices)?;

        // Decode headers carry no position map (no decode kernel reads one),
        // exactly as `build_decode_metadata` serialises them.
        let mut hdr = Vec::with_capacity(SLOT_HEADER_BYTES);
        SlotHeaderHost {
            n_slices: slot.slices.len() as u32,
            write_slice: slot.write_slice,
            slices_ptr: slices_base_ptr,
            position_map_ptr: 0,
            rope_rung: 0,
            fresh_pos: 0,
        }
        .write(&mut hdr);

        let generation = stager.begin_generation();
        let headers_dev = Tensor::from_slice(&hdr, hdr.len(), device)?;
        let headers = GpuBuf::from_borrowed(tensor_u8_device_ptr(&headers_dev)?, hdr.len());
        Ok(Self {
            headers,
            _headers_dev: headers_dev,
            _generation: generation,
            _records: records,
            _slices: slices,
        })
    }

    /// One decode step through the production wrapper. The kernel commits
    /// the step's token into the write slice on the device copy of the slice
    /// table, so consecutive launches against one header append one token
    /// each — the decode pattern the wrapper runs in production.
    #[allow(clippy::too_many_arguments)]
    fn decode(
        &self,
        g: Geom,
        q: &Tensor,
        k_new: &Tensor,
        v_new: &Tensor,
        rope: &RopeRungs,
        qsa: Option<&QsaSelection>,
    ) -> Result<Tensor> {
        paged_decode_attn(
            None,
            q,
            self.headers.dev_ptr(),
            DType::BF16,
            g.n_head,
            g.n_kv_head,
            g.head_dim,
            1.0f32 / (g.head_dim as f32).sqrt(),
            k_new,
            v_new,
            rope,
            false,
            qsa,
        )
    }
}

/// Slot header built fresh from the host cache state, then one decode step.
#[allow(clippy::too_many_arguments)]
fn decode_one_slot(
    g: Geom,
    backing: &ChunkedKvBacking,
    cache: &KvCache,
    q: &Tensor,
    k_new: &Tensor,
    v_new: &Tensor,
    rope: &RopeRungs,
    qsa: Option<&QsaSelection>,
    stager: &PinnedStager,
    device: &Device,
) -> Result<Tensor> {
    SlotHeaders::build(g, backing, cache, stager, device)?.decode(g, q, k_new, v_new, rope, qsa)
}

// ──────────────────────────────────────────────────────────────────────
// Selections
// ──────────────────────────────────────────────────────────────────────

/// Build a selection from one entry list per row.
fn selection(rows: &[Vec<u32>], device: &Device) -> Result<QsaSelection> {
    let stride = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
    let mut flat = vec![0u32; rows.len() * stride];
    let mut cnt = Vec::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        flat[i * stride..i * stride + r.len()].copy_from_slice(r);
        cnt.push(r.len() as u32);
    }
    QsaSelection::new(
        Tensor::from_vec(flat, (rows.len(), stride), device)?,
        Tensor::from_vec(cnt, (rows.len(),), device)?,
        RATIO,
    )
}

/// A selection whose rows are all marked dense.
fn dense_selection(rows: usize, device: &Device) -> Result<QsaSelection> {
    QsaSelection::new(
        Tensor::from_vec(vec![0u32; rows], (rows, 1), device)?,
        Tensor::from_vec(vec![DENSE_ROW; rows], (rows,), device)?,
        RATIO,
    )
}

/// `rows` with the ones `dense` flags marked dense instead — their entry
/// lists stay in the table, unread behind the marker.
fn mixed_selection(rows: &[Vec<u32>], dense: &[bool], device: &Device) -> Result<QsaSelection> {
    assert_eq!(rows.len(), dense.len());
    let stride = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
    let mut flat = vec![0u32; rows.len() * stride];
    let mut cnt = Vec::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        flat[i * stride..i * stride + r.len()].copy_from_slice(r);
        cnt.push(if dense[i] { DENSE_ROW } else { r.len() as u32 });
    }
    QsaSelection::new(
        Tensor::from_vec(flat, (rows.len(), stride), device)?,
        Tensor::from_vec(cnt, (rows.len(),), device)?,
        RATIO,
    )
}

/// Every cell of `[0, visible)` named explicitly, so the kernel's binary
/// search runs over a full list rather than short-circuiting on the marker.
fn explicit_full_row(visible: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < visible {
        let cells = RATIO.min(visible - pos);
        out.push(pack_entry(pos / RATIO, cells));
        pos += RATIO;
    }
    out
}

/// A pseudo-random subset of the blocks below `visible`, always including the
/// block that holds position `visible - 1` (the query's own tail, which QSA
/// forces in) so no row can select nothing.
fn subset_row(visible: usize, seed: u64) -> (Vec<u32>, Vec<bool>) {
    let n_blocks = visible.div_ceil(RATIO);
    let tail_block = (visible - 1) / RATIO;
    let mut entries = Vec::new();
    let mut selected = vec![false; visible];
    for b in 0..n_blocks {
        let keep = b == tail_block || pseudo(b, 7, 3, seed) > 0.0;
        if !keep {
            continue;
        }
        let cells = RATIO.min(visible - b * RATIO);
        entries.push(pack_entry(b, cells));
        for c in 0..cells {
            selected[b * RATIO + c] = true;
        }
    }
    (entries, selected)
}

/// A **production-shaped** selection: a fixed budget of positions however deep
/// the cache is.
///
/// [`subset_row`] keeps roughly half the blocks, so its selection grows with
/// depth — fine for checking that the kernel honours a selection, useless for
/// asking what the kernel costs, because the thing QSA promises is exactly that
/// the attended set stops growing. This keeps `top_k` positions: the tail block
/// (which the selection always forces in) plus evenly-spread earlier blocks.
///
/// `phase` slides the spread by half its stride. The indexer scores every
/// query token on its own, so two neighbouring tokens select sets that overlap
/// in a few blocks and differ in most; a prefill block packing both walks the
/// UNION of the two. Rows built with `phase = 0` for one token and `phase = 1`
/// for its neighbour have that shape — interior blocks disjoint, tails shared —
/// which is what makes a block's tile stream twice its budget, the way the
/// model's does. With every row at phase `0` the neighbours' sets coincide and
/// the block walks one budget's worth: the case a real selection never hands
/// the kernel.
fn budget_row(visible: usize, top_k: usize, phase: usize) -> (Vec<u32>, Vec<bool>) {
    let n_blocks = visible.div_ceil(RATIO);
    let tail_block = (visible - 1) / RATIO;
    let want = (top_k / RATIO).min(n_blocks).max(1);
    let mut keep: Vec<usize> = Vec::with_capacity(want);
    // Spread the budget over the history rather than clustering it, so the
    // slice cursor advances the way a real selection makes it advance.
    let shift = phase * (tail_block / want / 2);
    for i in 0..want.saturating_sub(1) {
        let b = (i * tail_block.max(1) / want.max(1) + shift).min(tail_block.max(1) - 1);
        if keep.last() != Some(&b) {
            keep.push(b);
        }
    }
    if keep.last() != Some(&tail_block) {
        keep.push(tail_block);
    }
    let mut entries = Vec::with_capacity(keep.len());
    let mut selected = vec![false; visible];
    for &b in &keep {
        let cells = RATIO.min(visible - b * RATIO);
        entries.push(pack_entry(b, cells));
        for c in 0..cells {
            selected[b * RATIO + c] = true;
        }
    }
    (entries, selected)
}

/// A projected prefix of `history` positions laid out as consecutive pieces of
/// `piece` tokens — each its own index page, ending in a short block when
/// `piece` is off the ratio — and then the live tail's page at `history`.
fn piece_layout(history: usize, piece: usize) -> Vec<(u32, u32)> {
    let blocks_per_piece = piece.div_ceil(RATIO);
    let n_pieces = history / piece;
    assert_eq!(
        n_pieces * piece,
        history,
        "history is a whole number of pieces"
    );
    let mut layout: Vec<(u32, u32)> = (0..n_pieces)
        .map(|i| ((i * piece) as u32, (i * blocks_per_piece) as u32))
        .collect();
    layout.push((history as u32, (n_pieces * blocks_per_piece) as u32));
    layout
}

/// [`budget_row`] through a page layout: the same spread of `top_k` positions'
/// worth of blocks below the query's tail block, each entry clamped to its
/// block's own width (a page's last block is short), then the tail block.
fn paged_budget_row(layout: &Layout, visible: usize, top_k: usize, phase: usize) -> Vec<u32> {
    let tail_block = paged_block_of(layout, visible - 1);
    let want = (top_k / RATIO).min(tail_block + 1).max(1);
    let shift = phase * (tail_block / want / 2);
    let mut keep: Vec<usize> = Vec::with_capacity(want);
    for i in 0..want.saturating_sub(1) {
        let b = (i * tail_block.max(1) / want.max(1) + shift).min(tail_block.max(1) - 1);
        if keep.last() != Some(&b) {
            keep.push(b);
        }
    }
    if keep.last() != Some(&tail_block) {
        keep.push(tail_block);
    }
    keep.iter()
        .map(|&b| {
            let start = paged_block_start(layout, b);
            let end = paged_block_start(layout, b + 1).min(visible);
            pack_entry(b, RATIO.min(end - start))
        })
        .collect()
}

fn bits(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

/// Property 1's comparison: the two outputs walked the same tokens through a
/// different number of splits, so they agree to the fp32 merge order — a
/// couple of BF16 ulps at the output's own magnitude. `2^-7` is one BF16 ulp
/// of the largest value; the bound is two of them.
fn assert_same_to_bf16_ulps(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let mag = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    let tol = 2.0 * mag * (1.0 / 128.0);
    let (worst_i, worst) = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .enumerate()
        .fold((0, 0f32), |w, (i, d)| if d > w.1 { (i, d) } else { w });
    assert!(
        worst <= tol,
        "{what}: element {worst_i} moved by {worst:.3e} ({} vs {}), more than {tol:.3e} — \
         two BF16 ulps of the output's magnitude {mag:.3e}",
        a[worst_i],
        b[worst_i],
    );
}

// ──────────────────────────────────────────────────────────────────────
// Decode
// ──────────────────────────────────────────────────────────────────────

/// `skip` drops that many tokens from the head of the first chunk after the
/// prefill (its window becomes `offset = skip, usage = 32 − skip`), the shape
/// a splice or tombstone leaves behind. Every later chunk's rope base then
/// sits `skip` below a multiple of 32, so a selected 4-cell block straddles
/// two aligned token quads of the chunk and the resolve has to split it into
/// two groups with partial masks; the dense walk reads the same chunks by
/// their own window, so the two paths cross-check each other.
fn decode_case(g: Geom, history: usize, seed: u64, skip: usize) -> Result<()> {
    let _guard = gpu_serial();
    assert!(skip < CHUNK_SIZE, "skip stays inside the first chunk");
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;

    // The decode step's own token; `visible` counts it.
    let (q1, k1, v1) = make_qkv(g, 1, seed ^ 0x55, &[], &device)?;
    let q = q1.reshape((1, g.n_head, 1, g.head_dim))?;
    let k_new = k1.reshape((1, g.n_kv_head, 1, g.head_dim))?;
    let v_new = v1.reshape((1, g.n_kv_head, 1, g.head_dim))?;
    let visible = history - skip + 1;

    // Re-window the first chunk past its first `skip` tokens and shorten the
    // sequence to match, so the slot's cum positions start at prefill token
    // `skip`.
    let build = |alt: &[bool]| -> Result<(ChunkedKvBacking, KvCache)> {
        let (backing, mut cache) =
            build_history_slot(g, history, seed, alt, &rope, &stager, &device)?;
        if skip > 0 {
            backing.set_block_window(0, 0, skip as u16, (CHUNK_SIZE - skip) as u32)?;
            backing.invalidate_decode_slot(0);
            cache.set_current_seq_len(history - skip)?;
            let chunks = backing
                .live_chunks_as_sealed(0)
                .expect("slot 0 holds the history");
            assert_eq!(
                (chunks[0].offset as usize, chunks[0].token_count as usize),
                (skip, CHUNK_SIZE - skip),
                "the first chunk's window is what the header is built from"
            );
            assert!(
                chunks.len() > 1 && chunks[1].token_count as usize == CHUNK_SIZE,
                "a full chunk follows, whose rope base is now off the cell grid"
            );
        }
        Ok((backing, cache))
    };

    let none_alt = vec![false; history];
    let (backing, cache) = build(&none_alt)?;

    let run = |sel: Option<&QsaSelection>, b: &ChunkedKvBacking, c: &KvCache| -> Result<Vec<f32>> {
        bits(&decode_one_slot(
            g, b, c, &q, &k_new, &v_new, &rope, sel, &stager, &device,
        )?)
    };

    // 1. Dense marker and an explicit full list both reproduce no-selection.
    let base = run(None, &backing, &cache)?;
    let marked = run(Some(&dense_selection(1, &device)?), &backing, &cache)?;
    assert_same_to_bf16_ulps(&base, &marked, "dense-marked selection changed the output");
    let full = selection(&[explicit_full_row(visible)], &device)?;
    let listed = run(Some(&full), &backing, &cache)?;
    assert_same_to_bf16_ulps(&base, &listed, "select-everything changed the output");

    // 2. An unselected token cannot influence the answer.
    let (entries, selected) = subset_row(visible, seed);
    let sel = selection(&[entries], &device)?;
    // `selected` covers the decode token too; prefill token `t` is cum
    // position `t − skip` (the first `skip` tokens are outside the window and
    // never read), and an unselected position gets different values.
    let alt: Vec<bool> = (0..history)
        .map(|t| t >= skip && !selected[t - skip])
        .collect();
    assert!(alt.iter().any(|&a| a), "the subset selected everything");
    let (backing_b, cache_b) = build(&alt)?;

    let a = run(Some(&sel), &backing, &cache)?;
    let b = run(Some(&sel), &backing_b, &cache_b)?;
    assert_eq!(
        a, b,
        "an unselected token moved the answer — the selection is not being honoured"
    );

    // The comparison is discriminating: without the selection, the same two
    // histories DO differ, so the agreement above is the mask's doing.
    let a_dense = run(None, &backing, &cache)?;
    let b_dense = run(None, &backing_b, &cache_b)?;
    assert_ne!(
        a_dense, b_dense,
        "the two histories are indistinguishable even unmasked — the test proves nothing"
    );
    assert_ne!(
        a, a_dense,
        "the selection did not change the answer at all — it was ignored"
    );
    Ok(())
}

#[test]
fn decode_honours_selection_at_hd256_hpg12() -> Result<()> {
    decode_case(
        Geom {
            n_head: 24,
            n_kv_head: 2,
            head_dim: 256,
        },
        100,
        0xA1,
        0,
    )
}

/// The first chunk windowed past one token, so every chunk boundary behind it
/// is off the 4-cell grid and a selected block splits across two token quads.
#[test]
fn decode_honours_selection_off_grid_hd256() -> Result<()> {
    decode_case(FLASH_NEXT, 100, 0xA1, 1)
}

/// The same, three tokens in: the split lands at the other end of the quad.
#[test]
fn decode_honours_selection_off_grid_hd256_skip3() -> Result<()> {
    decode_case(FLASH_NEXT, 100, 0xA7, 3)
}

#[test]
fn decode_honours_selection_at_hd128_hpg2() -> Result<()> {
    decode_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 128,
        },
        100,
        0xB2,
        0,
    )
}

#[test]
fn decode_honours_selection_at_hd64_hpg2() -> Result<()> {
    decode_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 64,
        },
        100,
        0xC3,
        0,
    )
}

// ──────────────────────────────────────────────────────────────────────
// Decode through a page layout
// ──────────────────────────────────────────────────────────────────────

/// A projected prefix's page layout, as `QsaSelection::with_pages` takes it:
/// `{tokens_before, blocks_before}` per page, then the live tail's entry.
type Layout = [(u32, u32)];

/// Three pieces the way a projection injects them — each ending where its
/// tokens did, so a page's last block is short — with an unindexed span
/// between the second and third (a piece that carried no rows), then the live
/// tail from position 24:
///
/// | page | positions | blocks | its last block |
/// |---|---|---|---|
/// | 0 | 0..10 | 0..3 | 2 cells (8, 9) |
/// | 1 | 10..17 | 3..5 | 3 cells (14, 15, 16); a whole entry also reads 17 |
/// | — | 17..20 | — | unindexed |
/// | 2 | 20..24 | 5..6 | 4 cells |
/// | tail | 24.. | 6.. | uniform |
///
/// Block `b` of the tail therefore starts at `24 + (b − 6)·4`, not `b·4`: the
/// two short blocks put it 2 + 1 cells behind the uniform grid and the
/// unindexed span 3 ahead, so no block past page 1 sits where `b·4` says.
///
/// Block 4's whole entry reads 17 as well — the span's first cell, within
/// `ratio` of the block's start — which `qsa_selects` also maps to block 4, so
/// kernel and oracle agree on it. 18 and 19 belong to no block.
const GAPPED: [(u32, u32); 4] = [(0, 0), (10, 3), (20, 5), (24, 6)];

/// Three short-ended pieces with nothing between them, so every position
/// belongs to exactly one block and naming every block reads every position
/// once — what a select-everything comparison needs:
///
/// | page | positions | blocks | its last block |
/// |---|---|---|---|
/// | 0 | 0..10 | 0..3 | 2 cells |
/// | 1 | 10..17 | 3..5 | 3 cells |
/// | 2 | 17..23 | 5..7 | 2 cells |
/// | tail | 23.. | 7.. | uniform |
const TILED: [(u32, u32); 4] = [(0, 0), (10, 3), (17, 5), (23, 7)];

/// The last page whose prefix is at or below `key` — `qsa_page_for`.
fn page_for(layout: &Layout, key: usize, by_block: bool) -> (usize, usize) {
    let (x, y) = *layout
        .iter()
        .rev()
        .find(|&&(x, y)| (if by_block { y } else { x }) as usize <= key)
        .expect("the first page opens at 0");
    (x as usize, y as usize)
}

/// `qsa_block_of` through `layout`.
fn paged_block_of(layout: &Layout, pos: usize) -> usize {
    let (x, y) = page_for(layout, pos, false);
    y + (pos - x) / RATIO
}

/// `qsa_block_start` through `layout`.
fn paged_block_start(layout: &Layout, block: usize) -> usize {
    let (x, y) = page_for(layout, block, true);
    x + (block - y) * RATIO
}

/// An entry's block and cell count.
fn unpack(e: u32) -> (usize, usize) {
    (entry_block(e), (e & 3) as usize + 1)
}

/// Whether `entries` select `pos` — `qsa_selects` through `layout`: the
/// position's block must be named, and the position must be among the cells
/// the entry takes from that block's start.
fn paged_selects(layout: &Layout, entries: &[u32], pos: usize) -> bool {
    let block = paged_block_of(layout, pos);
    let Some(cell) = pos.checked_sub(paged_block_start(layout, block)) else {
        return false;
    };
    entries.iter().any(|&e| {
        let (b, cells) = unpack(e);
        b == block && cell < cells
    })
}

/// The same entries read UNIFORMLY — block `b` as `[b·4, b·4 + cells)` — which
/// is what a kernel ignoring the page layout attends.
fn uniform_selects(entries: &[u32], pos: usize) -> bool {
    entries.iter().any(|&e| {
        let (b, cells) = unpack(e);
        (b * RATIO..b * RATIO + cells).contains(&pos)
    })
}

/// The same entries read from each block's true start but for their FULL cell
/// count — what a walk that does not clamp a short block's entry attends: the
/// cells past a page's last block, which belong to the next block.
fn unclamped_selects(layout: &Layout, entries: &[u32], pos: usize) -> bool {
    entries.iter().any(|&e| {
        let (b, cells) = unpack(e);
        let start = paged_block_start(layout, b);
        (start..start + cells).contains(&pos)
    })
}

/// Every block of `[0, visible)` named whole, and the query's own tail block
/// for the cells it has.
fn paged_full_row(layout: &Layout, visible: usize) -> Vec<u32> {
    let tail = paged_block_of(layout, visible - 1);
    let mut out: Vec<u32> = (0..tail).map(|b| pack_entry(b, RATIO)).collect();
    out.push(pack_entry(tail, visible - paged_block_start(layout, tail)));
    out
}

/// A pseudo-random subset of `layout`'s blocks below the query's tail, plus
/// the tail. Block 2 — page 0's short last block — is always kept and block 3,
/// the next page's first, always dropped: an entry reaching past a short
/// block then reads cells the selection left out.
fn paged_subset_row(layout: &Layout, visible: usize, seed: u64) -> Vec<u32> {
    let tail = paged_block_of(layout, visible - 1);
    let mut out: Vec<u32> = (0..tail)
        .filter(|&b| b == 2 || (b != 3 && pseudo(b, 7, 3, seed) > 0.0))
        .map(|b| pack_entry(b, RATIO))
        .collect();
    out.push(pack_entry(tail, visible - paged_block_start(layout, tail)));
    out
}

/// `layout`'s page table, and a window onto it for each of `rows` rows of one
/// sequence.
fn page_tables(layout: &Layout, rows: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let pages = Tensor::from_vec(
        layout
            .iter()
            .flat_map(|&(x, y)| [x, y])
            .collect::<Vec<u32>>(),
        (layout.len(), 2),
        device,
    )?;
    let win = Tensor::from_vec(
        (0..rows)
            .flat_map(|_| [0u32, layout.len() as u32])
            .collect::<Vec<u32>>(),
        (rows, 2),
        device,
    )?;
    Ok((pages, win))
}

/// `rows` as a selection read through `layout`, every row one sequence's.
fn paged_selection(layout: &Layout, rows: &[Vec<u32>], device: &Device) -> Result<QsaSelection> {
    let (pages, win) = page_tables(layout, rows.len(), device)?;
    selection(rows, device)?.with_pages(pages, win)
}

/// **A decode through a page layout attends the cells the pages say.**
///
/// A projected prefix is pages, and each ends in a short block, so from the
/// first page on block `b` no longer starts at `b·ratio`. A kernel that walks
/// the selection's ENTRIES and turns each into `b·ratio` reads every later
/// block's cells displaced by the accumulated shortfall — and the newest, the
/// query's own tail among them, past the end of its K/V. It did: Flash-Next's
/// decode then read a context missing whatever came last, and answered an
/// earlier question in half the conversations of the degradation script, while
/// the same model reading every cell answered all of them.
///
/// Both properties of this file, through a page layout: naming every block of
/// [`TILED`] reproduces the unselected answer, and every position a subset
/// through [`GAPPED`] leaves out is negated without moving the answer. Two
/// discriminators keep the second honest — the uniform reading of the same
/// entries attends a cell the pages leave out, and the two histories disagree
/// without a selection.
fn decode_paged_case(g: Geom, seed: u64) -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let history = 100usize;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (q1, k1, v1) = make_qkv(g, 1, seed ^ 0x55, &[], &device)?;
    let q = q1.reshape((1, g.n_head, 1, g.head_dim))?;
    let k_new = k1.reshape((1, g.n_kv_head, 1, g.head_dim))?;
    let v_new = v1.reshape((1, g.n_kv_head, 1, g.head_dim))?;

    // The decode token sits at `history`, the last visible position.
    let visible = history + 1;
    let (backing, cache) = build_history_slot(
        g,
        history,
        seed,
        &none_alt(history),
        &rope,
        &stager,
        &device,
    )?;
    let run = |sel: Option<&QsaSelection>, b: &ChunkedKvBacking, c: &KvCache| -> Result<Vec<f32>> {
        bits(&decode_one_slot(
            g, b, c, &q, &k_new, &v_new, &rope, sel, &stager, &device,
        )?)
    };

    // 1. Naming every block of a tiled layout reads every position once.
    let full = paged_selection(&TILED, &[paged_full_row(&TILED, visible)], &device)?;
    let base = run(None, &backing, &cache)?;
    let listed = run(Some(&full), &backing, &cache)?;
    assert_same_to_bf16_ulps(
        &base,
        &listed,
        "naming every block of a paged prefix changed the output",
    );

    // 2. A position the paged subset leaves out cannot move the answer.
    let entries = paged_subset_row(&GAPPED, visible, seed);
    let selected: Vec<bool> = (0..history)
        .map(|p| paged_selects(&GAPPED, &entries, p))
        .collect();
    // The one direction that can fail a page-blind kernel: a cell it would
    // attend that this history then negates.
    assert!(
        (0..history).any(|p| !selected[p] && uniform_selects(&entries, p)),
        "the uniform reading attends no cell the pages leave out — a kernel ignoring the \
         layout would pass this case"
    );
    let alt: Vec<bool> = selected.iter().map(|&s| !s).collect();
    let sel = paged_selection(&GAPPED, &[entries], &device)?;
    let (backing_b, cache_b) = build_history_slot(g, history, seed, &alt, &rope, &stager, &device)?;

    let a = run(Some(&sel), &backing, &cache)?;
    let b = run(Some(&sel), &backing_b, &cache_b)?;
    assert_eq!(
        a, b,
        "a position the paged selection leaves out moved the answer — the kernel read the \
         entries without the page layout"
    );
    let a_dense = run(None, &backing, &cache)?;
    let b_dense = run(None, &backing_b, &cache_b)?;
    assert_ne!(
        a_dense, b_dense,
        "the two histories are indistinguishable even unmasked — the test proves nothing"
    );
    Ok(())
}

/// The tile kernel — Qwen3.8-Flash-Next's own decode shape.
#[test]
fn decode_honours_a_page_layout_at_hd256_hpg12() -> Result<()> {
    decode_paged_case(FLASH_NEXT, 0xD1)
}

#[test]
fn decode_honours_a_page_layout_at_hd128_hpg2() -> Result<()> {
    decode_paged_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 128,
        },
        0xD2,
    )
}

#[test]
fn decode_honours_a_page_layout_at_hd64_hpg2() -> Result<()> {
    decode_paged_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 64,
        },
        0xD3,
    )
}

// ──────────────────────────────────────────────────────────────────────
// Prefill
// ──────────────────────────────────────────────────────────────────────

/// The same two properties over the prefill kernel, where the selection is
/// per PACKED QUERY rather than per slot.
fn prefill_case(g: Geom, history: usize, q_len: usize, seed: u64) -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (q, k, v) = make_qkv(g, q_len, seed ^ 0x77, &[], &device)?;

    // Per-query selections over each query's own visible range.
    let mut rows_full = Vec::with_capacity(q_len);
    let mut rows_subset = Vec::with_capacity(q_len);
    // A history position is looked at if ANY query selects it.
    let mut looked_at = vec![false; history];
    for t in 0..q_len {
        let visible = history + t + 1;
        rows_full.push(explicit_full_row(visible));
        // One seed for every query, so the rows agree on which blocks they
        // ignore — otherwise 24 independent coin-flips per block leave no
        // history position unselected by ALL of them, and there is nothing to
        // vary. Real QSA rows correlate for the same reason: the indexer
        // scores the same blocks.
        let (entries, selected) = subset_row(visible, seed);
        for (p, s) in selected[..history].iter().enumerate() {
            looked_at[p] |= *s;
        }
        rows_subset.push(entries);
    }
    let alt: Vec<bool> = looked_at.iter().map(|s| !s).collect();
    assert!(
        alt.iter().any(|&a| a),
        "every history position was selected"
    );

    let sel_full = selection(&rows_full, &device)?;
    let sel_subset = selection(&rows_subset, &device)?;
    let sel_dense = dense_selection(q_len, &device)?;

    let run = |sel: Option<&QsaSelection>, alt: &[bool]| -> Result<Vec<f32>> {
        let (backing, mut cache) =
            build_history_slot(g, history, seed, alt, &rope, &stager, &device)?;
        backing.ensure_for_batch_entries(&[(0, history)], q_len)?;
        let generation = stager.begin_generation();
        let out = {
            let mut caches_arr: [&mut KvCache; 1] = [&mut cache];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &[history],
                &q,
                &k,
                &v,
                1,
                &[q_len],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                sel,
            )?
        };
        bits(&out.to_owned_tensor()?)
    };

    let base = run(None, &none_alt(history))?;
    assert_eq!(
        base,
        run(Some(&sel_dense), &none_alt(history))?,
        "dense-marked selection changed the prefill output"
    );
    // Naming every visible cell attends the same set as no selection, but
    // not in the same tiles: a row's explicit list ends at its own horizon,
    // so the packed walk's last tile holds only the blocks below the block's
    // rows' horizons where the dense walk stages the full 32 columns. The
    // per-(dim, tile) int8 V scale is a max-abs over the staged columns, so
    // the two runs round V differently — by less than a step of 1/127 of a
    // ±0.5 value, which this bound sits an order above.
    const FULL_TOL: f32 = 1e-2;
    let full = run(Some(&sel_full), &none_alt(history))?;
    let (worst, at) = base
        .iter()
        .zip(&full)
        .map(|(a, b)| (a - b).abs())
        .enumerate()
        .fold(
            (0f32, 0usize),
            |(w, wi), (i, d)| if d > w { (d, i) } else { (w, wi) },
        );
    eprintln!("select-everything vs no selection: worst |diff| {worst:.3e} at element {at}");
    assert!(
        worst <= FULL_TOL,
        "select-everything vs no selection: worst |diff| {worst:.3e} at element {at}"
    );

    let a = run(Some(&sel_subset), &none_alt(history))?;
    let b = run(Some(&sel_subset), &alt)?;
    assert_eq!(
        a, b,
        "an unselected history token moved the prefill answer — the selection is not honoured"
    );
    assert_ne!(
        run(None, &none_alt(history))?,
        run(None, &alt)?,
        "the two histories are indistinguishable even unmasked — the test proves nothing"
    );
    assert_ne!(a, base, "the selection did not change the prefill answer");
    Ok(())
}

fn none_alt(history: usize) -> Vec<bool> {
    vec![false; history]
}

#[test]
fn prefill_honours_per_query_selection_at_hd256() -> Result<()> {
    prefill_case(
        Geom {
            n_head: 24,
            n_kv_head: 2,
            head_dim: 256,
        },
        100,
        24,
        0xD4,
    )
}

#[test]
fn prefill_honours_per_query_selection_at_hd128() -> Result<()> {
    prefill_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 128,
        },
        100,
        24,
        0xE5,
    )
}

/// The prefill kernel through a page layout: both properties as
/// [`decode_paged_case`] states them, per packed query.
///
/// The walk once took every entry's full cell count and stepped a full `QB`
/// past every block. Across a page's short last block that read the next
/// block's first cells — once when only the short block was selected, which
/// negating an unselected position catches, and a second time when both were,
/// which the select-everything comparison catches — and a full step past a
/// short block could skip the start of the next.
fn prefill_paged_case(g: Geom, seed: u64) -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let history = 100usize;
    let q_len = 24usize;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (q, k, v) = make_qkv(g, q_len, seed ^ 0x77, &[], &device)?;

    let run = |sel: Option<&QsaSelection>, alt: &[bool]| -> Result<Vec<f32>> {
        let (backing, mut cache) =
            build_history_slot(g, history, seed, alt, &rope, &stager, &device)?;
        backing.ensure_for_batch_entries(&[(0, history)], q_len)?;
        let generation = stager.begin_generation();
        let out = {
            let mut caches_arr: [&mut KvCache; 1] = [&mut cache];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &[history],
                &q,
                &k,
                &v,
                1,
                &[q_len],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                sel,
            )?
        };
        bits(&out.to_owned_tensor()?)
    };

    // 1. Naming every block of a tiled layout attends what no selection does.
    // The tolerance is `prefill_case`'s: the packed walk's tiles round V on a
    // different per-tile scale than the dense walk's, by less than a step of
    // 1/127 of a ±0.5 value. Reading a cell twice moves it by far more.
    const PAGED_FULL_TOL: f32 = 1e-2;
    let rows_full: Vec<Vec<u32>> = (0..q_len)
        .map(|t| paged_full_row(&TILED, history + t + 1))
        .collect();
    let base = run(None, &none_alt(history))?;
    let full = run(
        Some(&paged_selection(&TILED, &rows_full, &device)?),
        &none_alt(history),
    )?;
    let worst = base
        .iter()
        .zip(&full)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        worst <= PAGED_FULL_TOL,
        "naming every block of a paged prefix moved the prefill output by {worst:.3e}"
    );

    // 2. A position every row's paged subset leaves out cannot move the answer.
    let rows: Vec<Vec<u32>> = (0..q_len)
        .map(|t| paged_subset_row(&GAPPED, history + t + 1, seed))
        .collect();
    let looked_at: Vec<bool> = (0..history)
        .map(|p| rows.iter().any(|r| paged_selects(&GAPPED, r, p)))
        .collect();
    assert!(
        (0..history)
            .any(|p| !looked_at[p] && rows.iter().any(|r| unclamped_selects(&GAPPED, r, p))),
        "no entry reaches past a short block into a cell every row leaves out — a walk that \
         does not clamp would pass this case"
    );
    let alt: Vec<bool> = looked_at.iter().map(|s| !s).collect();
    let sel = paged_selection(&GAPPED, &rows, &device)?;
    let a = run(Some(&sel), &none_alt(history))?;
    let b = run(Some(&sel), &alt)?;
    assert_eq!(
        a, b,
        "a position the paged selection leaves out moved the prefill answer"
    );
    assert_ne!(
        run(None, &none_alt(history))?,
        run(None, &alt)?,
        "the two histories are indistinguishable even unmasked — the test proves nothing"
    );

    // 3. Dense and sparse rows in one block over a page layout — a prefill
    // crossing the budget on a projected prefix. Every dense row reads every
    // position and every sparse row names every block, so each row must read
    // every position exactly once: the walk cuts a dense row's step at the
    // start of a sparse row's ragged block, and a step that skipped or
    // repeated a position would move that row's output.
    let dense: Vec<bool> = (0..q_len).map(|t| t % 2 == 0).collect();
    let (pages, win) = page_tables(&TILED, q_len, &device)?;
    let mixed = mixed_selection(&rows_full, &dense, &device)?.with_pages(pages, win)?;
    let mixed_out = run(Some(&mixed), &none_alt(history))?;
    let worst = base
        .iter()
        .zip(&mixed_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        worst <= PAGED_FULL_TOL,
        "dense and sparse rows over a paged prefix moved the prefill output by {worst:.3e}"
    );
    Ok(())
}

#[test]
fn prefill_honours_a_page_layout_at_hd256() -> Result<()> {
    prefill_paged_case(FLASH_NEXT, 0xF1)
}

#[test]
fn prefill_honours_a_page_layout_at_hd128() -> Result<()> {
    prefill_paged_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 128,
        },
        0xF2,
    )
}

/// **A prefill reads its keys where the slot places them, holes and all**
/// (`docs/placed_section_layout.md` §4.1).
///
/// A hole between the history and the queries puts every history key that
/// many positions further from every query, so it must move the answer — a
/// kernel that rotates by token count reads straight across it and answers as
/// though it were not there, which is what this prefill did: past a reserved
/// range a question read neither the knowledge base nor itself. A hole in
/// front of everything moves every key and query alike and changes no distance,
/// so it may move the answer only by the rounding of rotations at other angles
/// — far less than the real hole does. A kernel rotating a query and its keys by
/// different positions fails that second half.
fn prefill_hole_case(g: Geom, seed: u64) -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let (history, q_len, hole) = (100usize, 24usize, 1000usize);
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (q, k, v) = make_qkv(g, q_len, seed ^ 0x77, &[], &device)?;

    // `front` positions before the history, `between` between it and the
    // queries.
    let run = |front: usize, between: usize| -> Result<Vec<f32>> {
        let (backing, mut cache) = build_history_slot_after(
            g,
            history,
            seed,
            &none_alt(history),
            &rope,
            &stager,
            &device,
            front,
        )?;
        backing.push_position_gap(0, between)?;
        assert_eq!(
            backing.position_frontier(0)?,
            front + history + between,
            "the queries are read past both holes"
        );
        backing.ensure_for_batch_entries(&[(0, history)], q_len)?;
        let generation = stager.begin_generation();
        let out = {
            let mut caches_arr: [&mut KvCache; 1] = [&mut cache];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &[history],
                &q,
                &k,
                &v,
                1,
                &[q_len],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                None,
            )?
        };
        bits(&out.to_owned_tensor()?)
    };
    let worst = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };

    let flat = run(0, 0)?;
    let between = run(0, hole)?;
    let front = run(hole, 0)?;
    let moved = worst(&flat, &between);
    let shifted = worst(&flat, &front);
    eprintln!("a hole between moved the prefill by {moved:.3e}; one in front by {shifted:.3e}");
    assert!(
        moved > 0.0,
        "a {hole}-position hole between the history and the queries left the prefill answer \
         exactly where it was — the kernel reads keys by token count, not position"
    );
    assert!(
        shifted * 10.0 < moved,
        "a hole in front of everything moved the prefill by {shifted:.3e}, against {moved:.3e} \
         for one between — the queries and their keys are rotated at different positions"
    );
    Ok(())
}

#[test]
fn prefill_reads_across_a_hole_at_hd256() -> Result<()> {
    prefill_hole_case(FLASH_NEXT, 0xF5)
}

#[test]
fn prefill_reads_across_a_hole_at_hd128() -> Result<()> {
    prefill_hole_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 128,
        },
        0xF6,
    )
}

/// The query tokens one prefill block packs: the kernel's M rows over the
/// heads of a group (`i8_m_rows` in `paged_prefill_int8_kernel.cuh`).
fn prefill_block_tokens(g: Geom) -> usize {
    let m_rows = if g.head_dim >= 256 { 32 } else { 64 };
    m_rows / (g.n_head / g.n_kv_head)
}

/// **A block's tiles hold exactly the union of its rows' selections, and each
/// row sees exactly its own.**
///
/// The prefill kernel packs the positions its block's rows select into tiles
/// in position order — a tile is 32 selected positions, not 32 consecutive
/// ones — and masks each row to the columns it selected. Neither property
/// above can see a tile the walk left out or a column it let through for the
/// wrong row: an unselected token still cannot move the answer, and the
/// answer still differs from the dense one. Two exact oracles pin both, and
/// neither needs a reference:
///
/// * **Union-preserving edit.** Give one row of a block the entries another
///   row of the same block already holds. The union is unchanged, so the
///   tiles are unchanged; every other row's output must not move by a bit
///   (its columns, its mask, its probabilities are the same numbers in the
///   same order), and the edited row's must.
/// * **Union-changing edit.** Take a block that only some rows of a block
///   select out of every row that holds it. Each of those rows loses
///   columns, so each must move; rows of OTHER blocks share no tile and must
///   not move at all. A walk that never visited that block hands the edited
///   rows the same tiles either way and fails the first half.
///
/// Both run on the float arena the prefill writes and on the sealed quant
/// chunks production walks at depth. Bit for bit, because the grid covers
/// the SMs, so the launcher does not split the walk and there is no partial
/// merge whose order could differ.
///
/// The dense-marked twin is no longer an exact twin: a block holding a dense
/// row steps every position in consecutive tiles, and the int8 grouping of P
/// and V is per tile, so the same probabilities and values round differently
/// than they do in packed tiles. It stays as a tolerance check, at a query
/// gain that makes the softmax peaked enough for a column carrying the wrong
/// position's rope or value to move the argmax — the fault the exact oracles
/// are blind to, since they compare the kernel with itself.
///
/// Deep history with the released budget so most positions are skipped and
/// the packing crosses slices; a prefix off the tile grid so the fresh tiles
/// start mid-slice. Rows at alternating phases, so neighbouring rows of one
/// block disagree on most of their columns.
fn prefill_walk_case(g: Geom, history: usize, q_len: usize, seed: u64) -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;

    // The released checkpoint's indexer budget.
    const TOP_K: usize = 2048;
    // The level the session seals at (`session.rs`).
    const SEAL_LEVEL: u8 = 5;
    // The tolerance check's query gain. `pseudo` draws Q and K in ±0.5, so a
    // raw score spreads by ~0.08 after the softmax scale and every selected
    // position weighs about the same: a column carrying the wrong position
    // moves the answer by a part in two thousand, under the int8 rounding. At
    // ×16 the spread is ~1.3, a few dozen positions carry each row, and a
    // wrong column moves the argmax and the answer with it. A power of two,
    // so the scaled BF16 query is exact and the kernel's int8 Q is the same
    // codes under a scaled scale.
    const PEAK_GAIN: f64 = 16.0;
    // The dense-marked twin's allowance. The twin and the packed walk
    // quantise the same probabilities and values in different 32-column
    // groups; the per-row int8 P and the per-group int8 V each round to half
    // a step of 1/127, and the two runs' roundings are independent. Measured
    // ~1e-3 at this gain; the bound sits an order above that and an order
    // below what a misplaced column costs.
    const TWIN_TOL: f32 = 1e-2;
    let block_tok = prefill_block_tokens(g);
    assert!(block_tok >= 2, "a block must hold two rows to disagree");
    // Split-KV engages only when the grid leaves SMs idle; this many blocks
    // covers any card, so every run walks unsplit and stores O directly.
    assert!(
        q_len.div_ceil(block_tok) * g.n_kv_head >= 256,
        "the grid must cover the SMs or the launcher splits the walk"
    );
    let row_len = g.n_head * g.head_dim;
    // The last token of each block is the one marked dense in the twin.
    let dense_at = |t: usize| t % block_tok == block_tok - 1;
    let dense: Vec<bool> = (0..q_len).map(dense_at).collect();
    // Neighbouring tokens at opposite phases: the rows of a block disagree on
    // their interior blocks and share their tails.
    let (rows, selected): (Vec<Vec<u32>>, Vec<Vec<bool>>) = (0..q_len)
        .map(|t| budget_row(history + t + 1, TOP_K, t & 1))
        .unzip();
    let block_of = entry_block;

    // The edited block: the middle one of the launch, rows `t0` (even phase)
    // and `t1 = t0 + 1` (odd phase).
    let kb = q_len.div_ceil(block_tok) / 2;
    let t0 = kb * block_tok;
    let t1 = t0 + 1;
    let in_block = |t: usize| t / block_tok == kb;

    // Union-preserving: `t1` takes every block `t0` holds. `t0` sees `t1`'s
    // positions; for a block both hold, `t1`'s own entry (its cells reach at
    // least as far) stays.
    let mut rows_add = rows.clone();
    for &e in &rows[t0] {
        if !rows[t1].iter().any(|&o| block_of(o) == block_of(e)) {
            rows_add[t1].push(e);
        }
    }
    rows_add[t1].sort_by_key(|&e| block_of(e));
    assert!(
        rows_add[t1].len() > rows[t1].len(),
        "the neighbours already select the same blocks — the phases coincide"
    );

    // Union-changing: an interior history block `t1` holds and `t0` does not,
    // taken out of every row of the block that holds it.
    let interior: Vec<u32> = rows[t1][1..rows[t1].len() - 1]
        .iter()
        .copied()
        .filter(|&e| {
            (block_of(e) + 1) * RATIO <= history
                && !rows[t0].iter().any(|&o| block_of(o) == block_of(e))
        })
        .collect();
    assert!(
        !interior.is_empty(),
        "no interior block sets the neighbours apart"
    );
    let cut = block_of(interior[interior.len() / 2]);
    let holders: Vec<usize> = (t0..t0 + block_tok)
        .filter(|&t| rows[t].iter().any(|&e| block_of(e) == cut))
        .collect();
    assert!(holders.contains(&t1) && !holders.contains(&t0));
    let mut rows_del = rows.clone();
    for &t in &holders {
        rows_del[t].retain(|&e| block_of(e) != cut);
    }

    let padded = mixed_selection(&rows, &dense, &device)?;
    let sparse = selection(&rows, &device)?;
    let sel_add = selection(&rows_add, &device)?;
    let sel_del = selection(&rows_del, &device)?;

    let (q_flat, k, v) = make_qkv_at(g, history, q_len, seed, &[], &device)?;
    let q_peak = (&q_flat * PEAK_GAIN)?;
    let (backing, mut cache) = build_history_slot(
        g,
        history,
        seed,
        &none_alt(history),
        &rope,
        &stager,
        &device,
    )?;

    let run = |backing: &ChunkedKvBacking,
               cache: &mut KvCache,
               slot: usize,
               sel: &QsaSelection,
               q: &Tensor|
     -> Result<Vec<f32>> {
        // Each launch appends the chunk's tokens to the slot; cut the previous
        // launch's tail so every run prefills at the same offset.
        backing.truncate_sequence_to_tokens(slot, history)?;
        backing.ensure_for_batch_entries(&[(slot, history)], q_len)?;
        let generation = stager.begin_generation();
        let out = {
            let mut caches_arr: [&mut KvCache; 1] = [cache];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &[history],
                q,
                &k,
                &v,
                1,
                &[q_len],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                Some(sel),
            )?
        };
        let out = bits(&out.to_owned_tensor()?)?;
        assert_eq!(out.len(), q_len * row_len, "output shape");
        Ok(out)
    };
    let token = |o: &[f32], t: usize| o[t * row_len..(t + 1) * row_len].to_vec();
    let same = |a: &[f32], b: &[f32], t: usize| token(a, t) == token(b, t);

    let check_arena = |backing: &ChunkedKvBacking,
                       cache: &mut KvCache,
                       slot: usize,
                       what: &str|
     -> Result<Vec<f32>> {
        let base = run(backing, cache, slot, &sparse, &q_flat)?;
        for t in 0..q_len {
            let o = token(&base, t);
            assert!(
                o.iter().all(|x| x.is_finite()) && o.iter().any(|x| *x != 0.0),
                "{what}: query token {t} came out degenerate"
            );
        }

        let added = run(backing, cache, slot, &sel_add, &q_flat)?;
        for t in 0..q_len {
            if t == t1 {
                assert!(
                    !same(&base, &added, t),
                    "{what}: token {t1} gained its neighbour's blocks and did not move"
                );
            } else {
                assert!(
                    same(&base, &added, t),
                    "{what}: token {t} moved when token {t1} gained blocks the block's union \
                     already held — a row's mask is not exactly its own selection"
                );
            }
        }

        let removed = run(backing, cache, slot, &sel_del, &q_flat)?;
        for t in 0..q_len {
            if holders.contains(&t) {
                assert!(
                    !same(&base, &removed, t),
                    "{what}: token {t} lost block {cut} and did not move — the walk never \
                     visited it"
                );
            } else if !in_block(t) {
                assert!(
                    same(&base, &removed, t),
                    "{what}: token {t} moved when a block it does not share a tile with \
                     lost block {cut}"
                );
            }
        }

        let twin = run(backing, cache, slot, &padded, &q_peak)?;
        let packed = run(backing, cache, slot, &sparse, &q_peak)?;
        let mut worst = (0usize, 0usize, 0f32);
        for t in (0..q_len).filter(|&t| !dense_at(t)) {
            for (d, (a, b)) in token(&twin, t).iter().zip(&token(&packed, t)).enumerate() {
                let diff = (a - b).abs();
                if diff > worst.2 {
                    worst = (t, d, diff);
                }
            }
        }
        eprintln!(
            "{what}: packed walk vs dense-marked twin, worst |diff| {:.3e} at token {} dim {}",
            worst.2, worst.0, worst.1
        );
        assert!(
            worst.2 <= TWIN_TOL,
            "{what}: token {} dim {} differs by {:.3e} between the packed walk and its \
             dense-marked twin — a packed column carries the wrong position's rope or value",
            worst.0,
            worst.1,
            worst.2
        );
        Ok(base)
    };

    let base_float = check_arena(&backing, &mut cache, 0, "float arena")?;
    let (mut sealed, _formats) = seal_history(&backing, history, SEAL_LEVEL, 1, &device)?;
    check_arena(&backing, &mut sealed, 1, "sealed arena")?;

    // Positions no row selects are never staged: flip every one of them and
    // nothing may move. On the float arena only — a sealed chunk's quant
    // blocks run along its tokens, so flipping an unselected token legitimately
    // re-rounds the selected ones beside it.
    let mut looked_at = vec![false; history];
    for s in &selected {
        for (p, &x) in s[..history].iter().enumerate() {
            looked_at[p] |= x;
        }
    }
    let alt: Vec<bool> = looked_at.iter().map(|s| !s).collect();
    assert!(
        alt.iter().any(|&a| a),
        "every history position was selected"
    );
    let (backing_alt, mut cache_alt) =
        build_history_slot(g, history, seed, &alt, &rope, &stager, &device)?;
    let flipped = run(&backing_alt, &mut cache_alt, 0, &sparse, &q_flat)?;
    for t in 0..q_len {
        assert!(
            same(&base_float, &flipped, t),
            "float arena: token {t} moved when unselected history flipped — the walk \
             staged a position nobody selected"
        );
    }
    Ok(())
}

/// Qwen3.8-Flash-Next's prefill geometry: two query tokens per block, so a
/// block's walk is the merge of one sparse row and its neighbour.
#[test]
fn prefill_selected_walk_matches_masked_full_walk_at_hd256() -> Result<()> {
    prefill_walk_case(
        Geom {
            n_head: 24,
            n_kv_head: 2,
            head_dim: 256,
        },
        32_768 + 100,
        256,
        0xA11,
    )
}

/// **A verify window: a handful of query rows over a deep, sparse prefix.**
///
/// A speculative step verifies its drafts as a short prompt — five rows here —
/// and a launch that small leaves most of the card idle, so the launcher splits
/// the KV walk across `grid.z`. [`prefill_walk_case`] cannot reach that path: it
/// sizes its grid to cover the SMs precisely so the walk runs unsplit. This is
/// the split path at the depths decode runs at, against two oracles:
///
/// - **exact** — flipping every history position no row selects moves no output
///   bit (each split stages only selected positions);
/// - **tolerance** — the same rows with one row marked dense attend the same
///   positions through a different tiling (a dense row walks the whole prefix
///   block by block), so the sparse rows agree with that twin to int8 rounding
///   and no further. A split that skipped part of the selection, or staged a
///   block twice across a split boundary, misses by far more.
fn prefill_verify_window_case(history: usize, seed: u64) -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let g = FLASH_NEXT;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    // A verify window at the one-session draft ceiling: the step's token and
    // four drafts.
    const Q_LEN: usize = 5;
    // The released checkpoint's indexer budget.
    const TOP_K: usize = 2048;
    // As in `prefill_walk_case`: a gain at which a misplaced column moves the
    // answer, and the twin allowance an order above int8 rounding at it.
    const PEAK_GAIN: f64 = 16.0;
    const TWIN_TOL: f32 = 1e-2;
    // The twin's dense row. It must share a block with the rows it is compared
    // on: a block's rows share one walk, so a dense row alone in its block
    // leaves the others' walk unchanged and the twin compares nothing. With four
    // tokens to a block, row 3 puts rows 0–2 behind the dense walk.
    const DENSE_ROW_AT: usize = 3;
    assert_eq!(
        prefill_block_tokens(g),
        4,
        "the dense row must share the first block"
    );
    let row_len = g.n_head * g.head_dim;

    let (rows, selected): (Vec<Vec<u32>>, Vec<Vec<bool>>) = (0..Q_LEN)
        .map(|t| budget_row(history + t + 1, TOP_K, t & 1))
        .unzip();
    let sparse = selection(&rows, &device)?;
    let dense: Vec<bool> = (0..Q_LEN).map(|t| t == DENSE_ROW_AT).collect();
    let twin_sel = mixed_selection(&rows, &dense, &device)?;

    let (q_flat, k, v) = make_qkv_at(g, history, Q_LEN, seed, &[], &device)?;
    let q_peak = (&q_flat * PEAK_GAIN)?;
    let run = |backing: &ChunkedKvBacking,
               cache: &mut KvCache,
               sel: &QsaSelection,
               q: &Tensor|
     -> Result<Vec<f32>> {
        backing.truncate_sequence_to_tokens(0, history)?;
        backing.ensure_for_batch_entries(&[(0, history)], Q_LEN)?;
        let generation = stager.begin_generation();
        let out = {
            let mut caches_arr: [&mut KvCache; 1] = [cache];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &[history],
                q,
                &k,
                &v,
                1,
                &[Q_LEN],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                Some(sel),
            )?
        };
        let out = bits(&out.to_owned_tensor()?)?;
        assert_eq!(out.len(), Q_LEN * row_len, "output shape");
        Ok(out)
    };
    let token = |o: &[f32], t: usize| o[t * row_len..(t + 1) * row_len].to_vec();

    let (backing, mut cache) = build_history_slot(
        g,
        history,
        seed,
        &none_alt(history),
        &rope,
        &stager,
        &device,
    )?;
    let base = run(&backing, &mut cache, &sparse, &q_flat)?;
    for t in 0..Q_LEN {
        let o = token(&base, t);
        assert!(
            o.iter().all(|x| x.is_finite()) && o.iter().any(|x| *x != 0.0),
            "history {history}: query token {t} came out degenerate"
        );
    }
    // The splits run concurrently with the launch's own arena write, and a
    // greedy decode is only reproducible if their result never depends on
    // which finishes first: the same launch, repeated, is the same bits.
    for rep in 0..8 {
        assert_eq!(
            base,
            run(&backing, &mut cache, &sparse, &q_flat)?,
            "history {history}: repeat {rep} of an identical verify launch changed its output — \
             the splits race"
        );
    }

    let twin = run(&backing, &mut cache, &twin_sel, &q_peak)?;
    let packed = run(&backing, &mut cache, &sparse, &q_peak)?;
    let mut worst = (0usize, 0usize, 0f32);
    for t in (0..Q_LEN).filter(|&t| t != DENSE_ROW_AT) {
        for (d, (a, b)) in token(&twin, t).iter().zip(&token(&packed, t)).enumerate() {
            let diff = (a - b).abs();
            if diff > worst.2 {
                worst = (t, d, diff);
            }
        }
    }
    eprintln!(
        "history {history}: split sparse walk vs dense-marked twin, worst |diff| {:.3e} at \
         token {} dim {}",
        worst.2, worst.0, worst.1
    );
    assert!(
        worst.2 <= TWIN_TOL,
        "history {history}: token {} dim {} differs by {:.3e} between the split sparse walk \
         and its dense-marked twin — a split lost or doubled part of the selection",
        worst.0,
        worst.1,
        worst.2
    );

    let mut looked_at = vec![false; history];
    for s in &selected {
        for (p, &x) in s[..history].iter().enumerate() {
            looked_at[p] |= x;
        }
    }
    let alt: Vec<bool> = looked_at.iter().map(|s| !s).collect();
    assert!(
        alt.iter().any(|&a| a),
        "every history position was selected"
    );
    let (backing_alt, mut cache_alt) =
        build_history_slot(g, history, seed, &alt, &rope, &stager, &device)?;
    let flipped = run(&backing_alt, &mut cache_alt, &sparse, &q_flat)?;
    assert_eq!(
        base, flipped,
        "history {history}: an unselected history position moved a verify row — a split \
         staged a position no row selects"
    );
    Ok(())
}

#[test]
fn prefill_verify_window_honours_selection_at_4k() -> Result<()> {
    prefill_verify_window_case(4_096 + 100, 0xB01)
}

#[test]
fn prefill_verify_window_honours_selection_at_32k() -> Result<()> {
    prefill_verify_window_case(32_768 + 100, 0xB02)
}

/// What a verify window's attention launch costs, by depth.
///
/// A speculative step verifies five rows per attention layer; the selection
/// keeps each row's read at the budget whatever the depth, so the launch should
/// cost a few decode rows' worth and stay flat in depth. The timed call is the
/// prefill wrapper the layer launches, host-timed, so it carries the wrapper's
/// own host work; the attention kernel's device time is read from a profile of
/// this run (`nsys profile -t cuda`, then the per-launch durations of
/// `paged_prefill_int8_kernel`). Each geometry runs its four columns in the
/// order printed, `WARM + ITERS` launches each, and its launches have a grid
/// of their own — hpg 8 splits 2×2×55, hpg 12 3×2×36 on a 110-SM card — so a
/// profile's launches group by grid and then by position.
#[test]
#[ignore = "microbenchmark; run with: cargo test --release --features cuda \
            -p candle-transformers --test qsa_kernel_tests \
            bench_verify_window_cost -- --ignored --nocapture"]
fn bench_verify_window_cost() -> Result<()> {
    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let stager = PinnedStager::new_from_device(&device);
    // Both GQA groupings the checkpoint family runs: 16 query heads (hpg 8, a
    // prefill block packs four tokens) and 24 (hpg 12, two tokens).
    for (geometry, g) in [("hpg 8", FLASH_NEXT), ("hpg 12", FLASH_NEXT_HPG12)] {
        bench_verify_window_geometry(geometry, g, stager.clone(), device.clone())?;
    }
    Ok(())
}

/// [`bench_verify_window_cost`]'s table for one geometry.
fn bench_verify_window_geometry(
    geometry: &str,
    g: Geom,
    stager: PinnedStager,
    device: Device,
) -> Result<()> {
    use std::time::Instant;

    const Q_LEN: usize = 5;
    const TOP_K: usize = 2048;
    const WARM: usize = 5;
    const ITERS: usize = 50;
    // The level the session seals at: what a conversation's history is held in
    // once it is past its live chunk, and so what a verify at depth walks.
    const SEAL_LEVEL: u8 = 5;
    // A projected conversation's prefix is pieces — sections and spliced turns,
    // each its own index page ending in a short block — so the walk maps every
    // selected block to its position through the page table. 146 tokens is
    // 36 whole blocks and a short one of 2 cells.
    const PIECE: usize = 146;
    let rope = rope_of(g, &device)?;
    println!(
        "\n  {geometry}\n  history   rows   bf16 us/launch   bf16 dense us/launch   \
         sealed-C{SEAL_LEVEL} us/launch   sealed-C{SEAL_LEVEL} paged us/launch"
    );
    // Whole numbers of pieces; the deepest rung is a projected conversation's
    // measured depth in zend (a fresh dialogue turn materialised ~295K tokens).
    for &history in &[28 * PIECE, 224 * PIECE, 898 * PIECE, 2_020 * PIECE] {
        let (backing, mut cache) = build_history_slot(
            g,
            history,
            0x9003,
            &none_alt(history),
            &rope,
            &stager,
            &device,
        )?;
        let (q, k, v) = make_qkv_at(g, history, Q_LEN, 0x9003, &[], &device)?;
        let rows: Vec<Vec<u32>> = (0..Q_LEN)
            .map(|t| budget_row(history + t + 1, TOP_K, t & 1).0)
            .collect();
        let sel = selection(&rows, &device)?;
        let layout = piece_layout(history, PIECE);
        let paged_rows: Vec<Vec<u32>> = (0..Q_LEN)
            .map(|t| paged_budget_row(&layout, history + t + 1, TOP_K, t & 1))
            .collect();
        let paged_sel = paged_selection(&layout, &paged_rows, &device)?;
        let time_slot =
            |slot: usize, cache: &mut KvCache, sel: Option<&QsaSelection>| -> Result<f64> {
                let mut launch = || -> Result<()> {
                    backing.truncate_sequence_to_tokens(slot, history)?;
                    backing.ensure_for_batch_entries(&[(slot, history)], Q_LEN)?;
                    let generation = stager.begin_generation();
                    let mut caches_arr: [&mut KvCache; 1] = [&mut *cache];
                    paged_prefill_batched(
                        None,
                        &mut caches_arr[..],
                        &[history],
                        &q,
                        &k,
                        &v,
                        1,
                        &[Q_LEN],
                        g.n_head,
                        g.n_kv_head,
                        g.head_dim,
                        None,
                        &rope,
                        false,
                        &generation,
                        &std::cell::RefCell::new(None),
                        sel,
                    )?;
                    Ok(())
                };
                for _ in 0..WARM {
                    launch()?;
                }
                device.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..ITERS {
                    launch()?;
                }
                device.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64)
            };
        let us = time_slot(0, &mut cache, Some(&sel))?;
        let us_dense = time_slot(0, &mut cache, None)?;
        // Sealing records slot 0's chunks, so it runs after the float columns.
        let (mut sealed, _) = seal_history(&backing, history, SEAL_LEVEL, 1, &device)?;
        let us_sealed = time_slot(1, &mut sealed, Some(&sel))?;
        let us_paged = time_slot(1, &mut sealed, Some(&paged_sel))?;
        println!(
            "  {history:>7}  {Q_LEN:>5}  {us:>15.1}  {us_dense:>21.1}  {us_sealed:>22.1}  \
             {us_paged:>28.1}"
        );
    }
    Ok(())
}

/// Thirty-two query tokens per block: the widest merge the walk runs, with a
/// lane's two row slots both bound.
#[test]
fn prefill_selected_walk_matches_masked_full_walk_at_hd128() -> Result<()> {
    prefill_walk_case(
        Geom {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 128,
        },
        8_192 + 100,
        4_096,
        0xA12,
    )
}

// ──────────────────────────────────────────────────────────────────────
// Prefill output identity
// ──────────────────────────────────────────────────────────────────────

/// Qwen3.8-Flash-Next's prefill attention as the engine runs it: 24 query
/// heads over 2 KV heads at head_dim 256 — `heads_per_group` 12, so a
/// prefill block packs two query tokens.
const FLASH_NEXT_HPG12: Geom = Geom {
    n_head: 24,
    n_kv_head: 2,
    head_dim: 256,
};

/// The released checkpoint's indexer budget, for the output-identity cases.
const GOLDEN_TOP_K: usize = 2048;

/// FNV-1a over the bit pattern of every output element: two runs agree on
/// this only if they agree on every bit.
fn fnv1a(values: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// A slot with nothing in it yet, room for `tokens`: what a prompt prefilled
/// from position 0 starts from.
fn empty_slot(g: Geom, tokens: usize, device: &Device) -> Result<(ChunkedKvBacking, KvCache)> {
    let blocks = MAX_BLOCKS.max(tokens.div_ceil(CHUNK_SIZE) + 2);
    let backing = ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, device, blocks)?;
    let mut cache = KvCache::new(2, 64);
    cache.force_dtype(DType::BF16);
    cache.set_chunked_backing(&backing, 0, None)?;
    Ok((backing, cache))
}

/// `history` tokens prefilled onto `slot` of `backing`, which must have room
/// for them — [`build_history_slot`] for a slot other than the first, so two
/// sequences of one backing can share a launch.
#[allow(clippy::too_many_arguments)]
fn history_on_slot(
    g: Geom,
    backing: &ChunkedKvBacking,
    slot: usize,
    history: usize,
    seed: u64,
    rope: &RopeRungs,
    stager: &PinnedStager,
    device: &Device,
) -> Result<KvCache> {
    let (k, v) = make_kv_at(g, 0, history, seed, &[], device)?;
    prefill_history(g, backing, slot, &k, &v, rope, stager, device)
}

/// `k`/`v` (packed `[history, n_kv_head, head_dim]`) prefilled onto `slot`
/// of `backing` as its history.
#[allow(clippy::too_many_arguments)]
fn prefill_history(
    g: Geom,
    backing: &ChunkedKvBacking,
    slot: usize,
    k: &Tensor,
    v: &Tensor,
    rope: &RopeRungs,
    stager: &PinnedStager,
    device: &Device,
) -> Result<KvCache> {
    let history = k.dim(0)?;
    let mut cache = KvCache::new(2, 64);
    cache.force_dtype(DType::BF16);
    cache.set_chunked_backing(backing, slot, None)?;
    backing.ensure_for_batch_entries(&[(slot, 0)], history)?;
    let q = Tensor::zeros((history, g.n_head, g.head_dim), DType::BF16, device)?;
    let generation = stager.begin_generation();
    {
        let mut caches_arr: [&mut KvCache; 1] = [&mut cache];
        let _ = paged_prefill_batched(
            None,
            &mut caches_arr[..],
            &[0],
            &q,
            k,
            v,
            1,
            &[history],
            g.n_head,
            g.n_kv_head,
            g.head_dim,
            None,
            rope,
            false,
            &generation,
            &std::cell::RefCell::new(None),
            None,
        )?;
    }
    cache.set_current_seq_len(history)?;
    Ok(cache)
}

/// One prefill launch of `q_len` tokens following `history` on `slot`,
/// through `sel`, and the output's values. The slot is cut back to `history`
/// first, so a launch repeated on one cache prefills at the same offset.
#[allow(clippy::too_many_arguments)]
fn prefill_bits(
    g: Geom,
    backing: &ChunkedKvBacking,
    cache: &mut KvCache,
    slot: usize,
    history: usize,
    q_len: usize,
    seed: u64,
    sel: Option<&QsaSelection>,
    rope: &RopeRungs,
    stager: &PinnedStager,
    device: &Device,
) -> Result<Vec<f32>> {
    prefill_bits_bounded(
        g,
        backing,
        cache,
        slot,
        history,
        q_len,
        seed,
        sel,
        rope,
        stager,
        device,
        PrefillLaunchBounds::PRODUCTION,
    )
}

/// [`prefill_bits`] with the launch cut by `bounds`.
#[allow(clippy::too_many_arguments)]
fn prefill_bits_bounded(
    g: Geom,
    backing: &ChunkedKvBacking,
    cache: &mut KvCache,
    slot: usize,
    history: usize,
    q_len: usize,
    seed: u64,
    sel: Option<&QsaSelection>,
    rope: &RopeRungs,
    stager: &PinnedStager,
    device: &Device,
    bounds: PrefillLaunchBounds,
) -> Result<Vec<f32>> {
    let (q, k, v) = make_qkv_at(g, history, q_len, seed, &[], device)?;
    backing.truncate_sequence_to_tokens(slot, history)?;
    backing.ensure_for_batch_entries(&[(slot, history)], q_len)?;
    let generation = stager.begin_generation();
    let out = {
        let mut caches_arr: [&mut KvCache; 1] = [cache];
        paged_prefill_batched_bounded(
            None,
            &mut caches_arr[..],
            &[history],
            &q,
            &k,
            &v,
            1,
            &[q_len],
            g.n_head,
            g.n_kv_head,
            g.head_dim,
            None,
            rope,
            false,
            &generation,
            &std::cell::RefCell::new(None),
            sel,
            bounds,
        )?
    };
    let out = bits(&out.to_owned_tensor()?)?;
    assert_eq!(out.len(), q_len * g.n_head * g.head_dim, "output shape");
    Ok(out)
}

/// [`budget_row`] for every query of a `q_len`-token chunk after `history`,
/// neighbours at opposite phases — the way the indexer's rows fall.
fn budget_selection(history: usize, q_len: usize, device: &Device) -> Result<QsaSelection> {
    let rows: Vec<Vec<u32>> = (0..q_len)
        .map(|t| budget_row(history + t + 1, GOLDEN_TOP_K, t & 1).0)
        .collect();
    selection(&rows, device)
}

/// What the device is, or `None` (and a skip line) without one.
fn cuda_device() -> Option<Device> {
    match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => Some(d),
        _ => {
            eprintln!("skipping: CUDA device required");
            None
        }
    }
}

/// The prefill output of one launch, pinned to the bit by its checksum.
/// Whatever path a launch's columns take into the tile, the tile they make —
/// and so every bit after it — must not move.
fn assert_golden(what: &str, out: &[f32], want: u64) {
    let got = fnv1a(out);
    assert!(
        out.iter().all(|x| x.is_finite()),
        "{what}: a non-finite output"
    );
    assert_eq!(
        got, want,
        "{what}: output checksum {got:#018x}, golden {want:#018x} — the prefill output moved"
    );
}

/// A cut forced onto a launch: `chunk` key positions per window, `group`
/// query tokens per row group.
fn cut(chunk: usize, group: usize) -> PrefillLaunchBounds {
    PrefillLaunchBounds {
        chunk_positions: chunk,
        row_group_tokens: group,
    }
}

/// `bounds` cuts a one-sequence launch of `q_len` rows after `history` into
/// exactly `windows` key windows per row group, and carries exactly when the
/// sequence is deeper than one window — so a golden re-taken under it
/// exercises the cut it names rather than passing as one uncut launch.
fn assert_cut(g: Geom, history: usize, q_len: usize, bounds: PrefillLaunchBounds, windows: &[u32]) {
    let layout = PrefillKvStageLayout::new(
        &[q_len],
        &[history],
        g.n_head,
        g.n_kv_head,
        g.head_dim,
        bounds,
    );
    assert_eq!(
        layout.group_chunks(&[q_len], &[history]),
        windows,
        "the windows {bounds:?} cuts {q_len} rows after {history} into"
    );
    assert_eq!(
        layout.carry_tokens > 0,
        history + q_len > bounds.chunk_positions,
        "whether {bounds:?} carries"
    );
}

/// The golden `want`, re-taken under each forced cut: a launch cut into row
/// groups and key windows must answer the uncut launch's bits exactly.
fn assert_golden_under_cuts(
    what: &str,
    g: Geom,
    history: usize,
    q_len: usize,
    want: u64,
    cuts: &[(PrefillLaunchBounds, &[u32])],
    mut run: impl FnMut(PrefillLaunchBounds) -> Result<Vec<f32>>,
) -> Result<()> {
    for &(bounds, windows) in cuts {
        assert_cut(g, history, q_len, bounds, windows);
        let out = run(bounds)?;
        assert_golden(&format!("{what}, cut {bounds:?}"), &out, want);
    }
    Ok(())
}

/// A prompt prefilled from position 0: 4,096 rows, every row dense, so every
/// block walks the causal prefix tile by tile.
#[test]
fn prefill_output_golden_prefix0_dense_4k() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    const Q_LEN: usize = 4096;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, mut cache) = empty_slot(g, Q_LEN, &device)?;
    const GOLDEN: u64 = 0x84ed_1dd9_2712_32ed;
    let out = prefill_bits(
        g, &backing, &mut cache, 0, 0, Q_LEN, 0x6A01, None, &rope, &stager, &device,
    )?;
    assert_golden("prefix 0, 4,096 dense rows", &out, GOLDEN);
    // Eight carrying groups whose horizons cross one to four windows; a cut
    // under which nothing carries, which is one launch over the whole grid
    // however small its row group; one group walked through eight windows.
    assert_golden_under_cuts(
        "prefix 0, 4,096 dense rows",
        g,
        0,
        Q_LEN,
        GOLDEN,
        &[
            (cut(1024, 512), &[1, 1, 2, 2, 3, 3, 4, 4]),
            (cut(4096, 1024), &[1]),
            (cut(512, 1 << 20), &[8]),
        ],
        |bounds| {
            prefill_bits_bounded(
                g, &backing, &mut cache, 0, 0, Q_LEN, 0x6A01, None, &rope, &stager, &device, bounds,
            )
        },
    )
}

/// A prefix off the four-position grid, dense: the quad of columns that holds
/// the prefix's last positions holds the chunk's first ones too.
#[test]
fn prefill_output_golden_odd_prefix_dense() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    const HISTORY: usize = 1002;
    const Q_LEN: usize = 512;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, mut cache) = build_history_slot(
        g,
        HISTORY,
        0x6A02,
        &none_alt(HISTORY),
        &rope,
        &stager,
        &device,
    )?;
    const GOLDEN: u64 = 0xf8ee_6633_206b_04dc;
    let out = prefill_bits(
        g, &backing, &mut cache, 0, HISTORY, Q_LEN, 0x6A02, None, &rope, &stager, &device,
    )?;
    assert_golden("history 1,002, 512 dense rows", &out, GOLDEN);
    // Windows cut at 512 and 1,024 — the second just past the prefix's end,
    // inside the quad the prefix shares with the chunk.
    assert_golden_under_cuts(
        "history 1,002, 512 dense rows",
        g,
        HISTORY,
        Q_LEN,
        GOLDEN,
        &[(cut(512, 128), &[3, 3, 3, 3]), (cut(1024, 256), &[2, 2])],
        |bounds| {
            prefill_bits_bounded(
                g, &backing, &mut cache, 0, HISTORY, Q_LEN, 0x6A02, None, &rope, &stager, &device,
                bounds,
            )
        },
    )
}

/// A 2,048-row chunk over 8K of history through the released budget.
#[test]
fn prefill_output_golden_8k_selected() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    const HISTORY: usize = 8192;
    const Q_LEN: usize = 2048;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, mut cache) = build_history_slot(
        g,
        HISTORY,
        0x6A03,
        &none_alt(HISTORY),
        &rope,
        &stager,
        &device,
    )?;
    let sel = budget_selection(HISTORY, Q_LEN, &device)?;
    let out = prefill_bits(
        g,
        &backing,
        &mut cache,
        0,
        HISTORY,
        Q_LEN,
        0x6A03,
        Some(&sel),
        &rope,
        &stager,
        &device,
    )?;
    const GOLDEN: u64 = 0x47d0_50ae_5abe_eca8;
    assert_golden("history 8K, 2,048 selected rows", &out, GOLDEN);
    // Window ends cut through the rows' sparse selections.
    assert_golden_under_cuts(
        "history 8K, 2,048 selected rows",
        g,
        HISTORY,
        Q_LEN,
        GOLDEN,
        &[(cut(1024, 512), &[9, 9, 10, 10]), (cut(4096, 2048), &[3])],
        |bounds| {
            prefill_bits_bounded(
                g,
                &backing,
                &mut cache,
                0,
                HISTORY,
                Q_LEN,
                0x6A03,
                Some(&sel),
                &rope,
                &stager,
                &device,
                bounds,
            )
        },
    )
}

/// A 2,048-row chunk over 32K of history through the released budget.
#[test]
fn prefill_output_golden_32k_selected() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    const HISTORY: usize = 32_768;
    const Q_LEN: usize = 2048;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, mut cache) = build_history_slot(
        g,
        HISTORY,
        0x6A04,
        &none_alt(HISTORY),
        &rope,
        &stager,
        &device,
    )?;
    let sel = budget_selection(HISTORY, Q_LEN, &device)?;
    let out = prefill_bits(
        g,
        &backing,
        &mut cache,
        0,
        HISTORY,
        Q_LEN,
        0x6A04,
        Some(&sel),
        &rope,
        &stager,
        &device,
    )?;
    const GOLDEN: u64 = 0xd5f4_92f1_cf87_1eae;
    assert_golden("history 32K, 2,048 selected rows", &out, GOLDEN);
    assert_golden_under_cuts(
        "history 32K, 2,048 selected rows",
        g,
        HISTORY,
        Q_LEN,
        GOLDEN,
        &[(cut(4096, 1024), &[9, 9])],
        |bounds| {
            prefill_bits_bounded(
                g,
                &backing,
                &mut cache,
                0,
                HISTORY,
                Q_LEN,
                0x6A04,
                Some(&sel),
                &rope,
                &stager,
                &device,
                bounds,
            )
        },
    )
}

/// The 8K case over the history the session seals at depth: quant palettes,
/// outer scales and routed dims, decoded through the quad and element paths.
#[test]
fn prefill_output_golden_8k_sealed_selected() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    const HISTORY: usize = 8192;
    const Q_LEN: usize = 2048;
    // The level the session seals at (`session.rs`).
    const SEAL_LEVEL: u8 = 5;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, _cache) = build_history_slot(
        g,
        HISTORY,
        0x6A05,
        &none_alt(HISTORY),
        &rope,
        &stager,
        &device,
    )?;
    let (mut sealed, formats) = seal_history(&backing, HISTORY, SEAL_LEVEL, 1, &device)?;
    eprintln!("sealed formats (K, V) → bands: {formats:?}");
    let sel = budget_selection(HISTORY, Q_LEN, &device)?;
    let out = prefill_bits(
        g,
        &backing,
        &mut sealed,
        1,
        HISTORY,
        Q_LEN,
        0x6A05,
        Some(&sel),
        &rope,
        &stager,
        &device,
    )?;
    const GOLDEN: u64 = 0x8f28_b195_e505_1b95;
    assert_golden("sealed history 8K, 2,048 selected rows", &out, GOLDEN);
    assert_golden_under_cuts(
        "sealed history 8K, 2,048 selected rows",
        g,
        HISTORY,
        Q_LEN,
        GOLDEN,
        &[(cut(1024, 1024), &[9, 10])],
        |bounds| {
            prefill_bits_bounded(
                g,
                &backing,
                &mut sealed,
                1,
                HISTORY,
                Q_LEN,
                0x6A05,
                Some(&sel),
                &rope,
                &stager,
                &device,
                bounds,
            )
        },
    )
}

/// A bulk chunk through a page layout whose pieces end in short blocks, so
/// selected blocks start off the four-position grid and a warp's columns
/// start mid-quad.
#[test]
fn prefill_output_golden_paged_bulk() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    // 146 tokens is 36 whole blocks and a short one of 2 cells.
    const PIECE: usize = 146;
    const HISTORY: usize = 14 * PIECE;
    const Q_LEN: usize = 256;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, mut cache) = build_history_slot(
        g,
        HISTORY,
        0x6A06,
        &none_alt(HISTORY),
        &rope,
        &stager,
        &device,
    )?;
    let layout = piece_layout(HISTORY, PIECE);
    let rows: Vec<Vec<u32>> = (0..Q_LEN)
        .map(|t| paged_budget_row(&layout, HISTORY + t + 1, GOLDEN_TOP_K / 4, t & 1))
        .collect();
    let sel = paged_selection(&layout, &rows, &device)?;
    let out = prefill_bits(
        g,
        &backing,
        &mut cache,
        0,
        HISTORY,
        Q_LEN,
        0x6A06,
        Some(&sel),
        &rope,
        &stager,
        &device,
    )?;
    const GOLDEN: u64 = 0xe6de_568c_7761_a93b;
    assert_golden("paged history 2,044, 256 selected rows", &out, GOLDEN);
    // Window ends through a page layout whose blocks sit off the quad grid:
    // the walk resumes mid-page, and tiles straddling a window's end decode
    // their far columns.
    assert_golden_under_cuts(
        "paged history 2,044, 256 selected rows",
        g,
        HISTORY,
        Q_LEN,
        GOLDEN,
        &[(cut(512, 64), &[5, 5, 5, 5]), (cut(1024, 256), &[3])],
        |bounds| {
            prefill_bits_bounded(
                g,
                &backing,
                &mut cache,
                0,
                HISTORY,
                Q_LEN,
                0x6A06,
                Some(&sel),
                &rope,
                &stager,
                &device,
                bounds,
            )
        },
    )
}

/// What a verify-window golden reads its history through.
#[derive(Clone, Copy)]
enum VerifySel {
    /// The released budget over a prefix held in one piece.
    Budget,
    /// The released budget through a projected prefix's page layout — pieces of
    /// [`VERIFY_PIECE`] tokens, each ending in a short block.
    Paged,
    /// No selection: every row reads its whole causal prefix, so the split
    /// shards deal tiles round-robin instead of seeking to a range.
    Dense,
}

/// 36 whole blocks and a short one of 2 cells.
const VERIFY_PIECE: usize = 146;

/// A verify window — five rows over a deep prefix: the launch shape that reads
/// its few columns straight from the arena, split across the card. `sealed`
/// runs it over the history the session seals at depth.
fn verify_window_bits(
    history: usize,
    seed: u64,
    sealed: bool,
    kind: VerifySel,
) -> Result<Option<Vec<f32>>> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(None);
    };
    let g = FLASH_NEXT_HPG12;
    const Q_LEN: usize = 5;
    const SEAL_LEVEL: u8 = 5;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (backing, cache) = build_history_slot(
        g,
        history,
        seed,
        &none_alt(history),
        &rope,
        &stager,
        &device,
    )?;
    let sel = match kind {
        VerifySel::Budget => Some(budget_selection(history, Q_LEN, &device)?),
        VerifySel::Paged => {
            let layout = piece_layout(history, VERIFY_PIECE);
            let rows: Vec<Vec<u32>> = (0..Q_LEN)
                .map(|t| paged_budget_row(&layout, history + t + 1, GOLDEN_TOP_K, t & 1))
                .collect();
            Some(paged_selection(&layout, &rows, &device)?)
        }
        VerifySel::Dense => None,
    };
    let (mut cache, slot) = if sealed {
        (
            seal_history(&backing, history, SEAL_LEVEL, 1, &device)?.0,
            1,
        )
    } else {
        (cache, 0)
    };
    let out = prefill_bits(
        g,
        &backing,
        &mut cache,
        slot,
        history,
        Q_LEN,
        seed,
        sel.as_ref(),
        &rope,
        &stager,
        &device,
    )?;
    Ok(Some(out))
}

/// The SM count the verify-window goldens were recorded on (RTX PRO 5000).
///
/// A 5-row verify window fills too few blocks to cover the card, so the
/// launcher splits its walk across shards sized from the SM count — and the
/// shard ranges and the combine over them are part of the arithmetic. Another
/// card's split gives other bits from the same kernel, so these goldens hold
/// on the card that recorded them and print the checksum anywhere else.
const VERIFY_GOLDEN_SMS: usize = 110;

/// [`assert_golden`] for a split verify window: asserted on a card with
/// [`VERIFY_GOLDEN_SMS`] SMs, printed for capture on any other.
fn assert_verify_golden(what: &str, out: &[f32], want: u64) -> Result<()> {
    let Device::Cuda(dev) = Device::new_cuda(0)? else {
        unreachable!("a CUDA test")
    };
    let sms = dev.multiprocessor_count()?;
    if sms != VERIFY_GOLDEN_SMS {
        eprintln!(
            "{what}: {sms} SMs split the walk differently from the recording card's \
             {VERIFY_GOLDEN_SMS}; checksum here {:#018x}, not asserted",
            fnv1a(out)
        );
        return Ok(());
    }
    assert_golden(what, out, want);
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_float() -> Result<()> {
    if let Some(out) = verify_window_bits(4096 + 100, 0x6A07, false, VerifySel::Budget)? {
        assert_verify_golden(
            "verify window over float history",
            &out,
            0x4891_7f48_acee_558a,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_sealed() -> Result<()> {
    if let Some(out) = verify_window_bits(4096 + 100, 0x6A07, true, VerifySel::Budget)? {
        assert_verify_golden(
            "verify window over sealed history",
            &out,
            0xdc29_8a18_4966_5563,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_float_32k() -> Result<()> {
    if let Some(out) = verify_window_bits(32_768 + 100, 0x6A08, false, VerifySel::Budget)? {
        assert_verify_golden(
            "verify window over 32K float history",
            &out,
            0xe6fd_6c31_9033_e1ee,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_sealed_32k() -> Result<()> {
    if let Some(out) = verify_window_bits(32_768 + 100, 0x6A08, true, VerifySel::Budget)? {
        assert_verify_golden(
            "verify window over 32K sealed history",
            &out,
            0xdd44_1a99_f45f_2bb7,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_paged_sealed_4k() -> Result<()> {
    if let Some(out) = verify_window_bits(28 * VERIFY_PIECE, 0x6A09, true, VerifySel::Paged)? {
        assert_verify_golden(
            "verify window over 4K paged sealed history",
            &out,
            0x68af_ef5d_cd5d_4918,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_paged_sealed_128k() -> Result<()> {
    if let Some(out) = verify_window_bits(898 * VERIFY_PIECE, 0x6A0A, true, VerifySel::Paged)? {
        assert_verify_golden(
            "verify window over 128K paged sealed history",
            &out,
            0x595b_cc27_e065_ae7f,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_dense_float() -> Result<()> {
    if let Some(out) = verify_window_bits(4096 + 100, 0x6A0B, false, VerifySel::Dense)? {
        assert_verify_golden(
            "verify window over dense float history",
            &out,
            0x3552_f84d_c730_38ca,
        )?;
    }
    Ok(())
}

#[test]
fn prefill_output_golden_verify_window_dense_sealed() -> Result<()> {
    if let Some(out) = verify_window_bits(4096 + 100, 0x6A0B, true, VerifySel::Dense)? {
        assert_verify_golden(
            "verify window over dense sealed history",
            &out,
            0x5a77_bc28_d29f_3a5a,
        )?;
    }
    Ok(())
}

/// **Two sequences in one bulk launch answer exactly what each answers alone.**
///
/// A ragged launch packs both sequences' rows; each block serves one
/// sequence, rotates by that sequence's own rung and reads that sequence's
/// own prefix, so nothing of one may reach the other. Prefixes off the
/// four-position grid and on different rungs, with and without a selection.
/// Bit for bit: every launch's grid covers the SMs, so none splits its walk.
#[test]
fn ragged_bulk_launch_matches_single_launches() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    let stager = PinnedStager::new_from_device(&device);
    // Two rungs: the trained RoPE up to 1,024 positions, ×4 past it.
    let rope = RopeRungs::new(
        &RopeSchedule::yarn(
            g.head_dim,
            10_000.0,
            1024,
            vec![
                Rung {
                    ceiling: 1024,
                    factor: 1.0,
                },
                Rung {
                    ceiling: 65_536,
                    factor: 4.0,
                },
            ],
            false,
        )?,
        &device,
    )?;
    const HISTORY: [usize; 2] = [102, 2001];
    const Q_LEN: [usize; 2] = [300, 256];
    const SEED: [u64; 2] = [0x6B01, 0x6B02];
    assert_ne!(
        rope.rung_for(HISTORY[0] + Q_LEN[0])?,
        rope.rung_for(HISTORY[1] + Q_LEN[1])?,
        "the two sequences must rotate on different rungs"
    );
    let blocks = MAX_BLOCKS.max((HISTORY[1] + Q_LEN[1]).div_ceil(CHUNK_SIZE) + 2);
    let backing = ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, &device, blocks)?;
    let mut c0 = history_on_slot(g, &backing, 0, HISTORY[0], SEED[0], &rope, &stager, &device)?;
    let mut c1 = history_on_slot(g, &backing, 1, HISTORY[1], SEED[1], &rope, &stager, &device)?;

    let (q0, k0, v0) = make_qkv_at(g, HISTORY[0], Q_LEN[0], SEED[0], &[], &device)?;
    let (q1, k1, v1) = make_qkv_at(g, HISTORY[1], Q_LEN[1], SEED[1], &[], &device)?;
    let q = Tensor::cat(&[&q0, &q1], 0)?;
    let k = Tensor::cat(&[&k0, &k1], 0)?;
    let v = Tensor::cat(&[&v0, &v1], 0)?;
    let row_len = g.n_head * g.head_dim;

    let sel_rows: Vec<Vec<u32>> = (0..2)
        .flat_map(|s| {
            (0..Q_LEN[s]).map(move |t| budget_row(HISTORY[s] + t + 1, GOLDEN_TOP_K / 4, t & 1).0)
        })
        .collect();
    let single_sel: [Vec<Vec<u32>>; 2] =
        [sel_rows[..Q_LEN[0]].to_vec(), sel_rows[Q_LEN[0]..].to_vec()];

    for selected in [false, true] {
        let joint_sel = if selected {
            Some(selection(&sel_rows, &device)?)
        } else {
            None
        };
        backing.truncate_sequence_to_tokens(0, HISTORY[0])?;
        backing.truncate_sequence_to_tokens(1, HISTORY[1])?;
        backing.ensure_for_batch_entries(&[(0, HISTORY[0])], Q_LEN[0])?;
        backing.ensure_for_batch_entries(&[(1, HISTORY[1])], Q_LEN[1])?;
        let generation = stager.begin_generation();
        let joint = {
            let mut caches_arr: [&mut KvCache; 2] = [&mut c0, &mut c1];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &HISTORY,
                &q,
                &k,
                &v,
                2,
                &Q_LEN,
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                joint_sel.as_ref(),
            )?
        };
        let joint = bits(&joint.to_owned_tensor()?)?;
        let caches: [&mut KvCache; 2] = [&mut c0, &mut c1];
        for (s, cache) in caches.into_iter().enumerate() {
            let sel = if selected {
                Some(selection(&single_sel[s], &device)?)
            } else {
                None
            };
            let alone = prefill_bits(
                g,
                &backing,
                cache,
                s,
                HISTORY[s],
                Q_LEN[s],
                SEED[s],
                sel.as_ref(),
                &rope,
                &stager,
                &device,
            )?;
            let start = if s == 0 { 0 } else { Q_LEN[0] * row_len };
            assert!(
                joint[start..start + Q_LEN[s] * row_len] == alone[..],
                "sequence {s} (selected: {selected}) answered differently in the ragged launch \
                 than alone"
            );
        }
    }
    Ok(())
}

/// **A ragged launch cut into row groups and key windows answers the uncut
/// launch bit for bit.**
///
/// Three sequences: a staged one deep enough to carry through seven windows,
/// a staged one that fits the first window (its blocks finish there and sit
/// out the rest), and one too short to stage, which runs whole in its group's
/// first window. Every group but the first holds rows of only some of them.
#[test]
fn ragged_launch_under_cuts_matches_the_uncut_launch() -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    const HISTORY: [usize; 3] = [3000, 102, 2001];
    const Q_LEN: [usize; 3] = [300, 260, 40];
    const SEED: [u64; 3] = [0x6C01, 0x6C02, 0x6C03];
    let blocks = MAX_BLOCKS.max((HISTORY[0] + Q_LEN[0]).div_ceil(CHUNK_SIZE) + 2);
    let backing = ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, &device, blocks)?;
    let mut c0 = history_on_slot(g, &backing, 0, HISTORY[0], SEED[0], &rope, &stager, &device)?;
    let mut c1 = history_on_slot(g, &backing, 1, HISTORY[1], SEED[1], &rope, &stager, &device)?;
    let mut c2 = history_on_slot(g, &backing, 2, HISTORY[2], SEED[2], &rope, &stager, &device)?;
    let parts = (0..3)
        .map(|s| make_qkv_at(g, HISTORY[s], Q_LEN[s], SEED[s], &[], &device))
        .collect::<Result<Vec<_>>>()?;
    let q = Tensor::cat(&[&parts[0].0, &parts[1].0, &parts[2].0], 0)?;
    let k = Tensor::cat(&[&parts[0].1, &parts[1].1, &parts[2].1], 0)?;
    let v = Tensor::cat(&[&parts[0].2, &parts[1].2, &parts[2].2], 0)?;
    let sel_rows: Vec<Vec<u32>> = (0..3)
        .flat_map(|s| {
            (0..Q_LEN[s]).map(move |t| budget_row(HISTORY[s] + t + 1, GOLDEN_TOP_K / 4, t & 1).0)
        })
        .collect();

    // Seven windows in each of three groups; one to two-and-more in five.
    let cuts: [(PrefillLaunchBounds, &[u32]); 2] = [
        (cut(512, 128), &[7, 7, 7]),
        (cut(1024, 64), &[3, 4, 4, 4, 4]),
    ];
    for (bounds, windows) in cuts {
        let layout =
            PrefillKvStageLayout::new(&Q_LEN, &HISTORY, g.n_head, g.n_kv_head, g.head_dim, bounds);
        assert_eq!(layout.group_chunks(&Q_LEN, &HISTORY), windows, "{bounds:?}");
        // Only the deep sequence carries.
        assert_eq!(layout.carry_tokens, Q_LEN[0].min(layout.group_tokens()));
    }

    let mut launch =
        |bounds: PrefillLaunchBounds, sel: Option<&QsaSelection>| -> Result<Vec<f32>> {
            for (s, (&history, &q_len)) in HISTORY.iter().zip(&Q_LEN).enumerate() {
                backing.truncate_sequence_to_tokens(s, history)?;
                backing.ensure_for_batch_entries(&[(s, history)], q_len)?;
            }
            let generation = stager.begin_generation();
            let mut caches_arr: [&mut KvCache; 3] = [&mut c0, &mut c1, &mut c2];
            let out = paged_prefill_batched_bounded(
                None,
                &mut caches_arr[..],
                &HISTORY,
                &q,
                &k,
                &v,
                3,
                &Q_LEN,
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                sel,
                bounds,
            )?;
            bits(&out.to_owned_tensor()?)
        };
    for selected in [false, true] {
        let sel = if selected {
            Some(selection(&sel_rows, &device)?)
        } else {
            None
        };
        let uncut = launch(PrefillLaunchBounds::PRODUCTION, sel.as_ref())?;
        assert!(uncut.iter().all(|x| x.is_finite()), "a non-finite output");
        for (bounds, _) in cuts {
            let got = launch(bounds, sel.as_ref())?;
            assert!(
                got == uncut,
                "the ragged launch (selected: {selected}) cut by {bounds:?} answered \
                 {:#018x}, the uncut launch {:#018x}",
                fnv1a(&got),
                fnv1a(&uncut)
            );
        }
    }
    Ok(())
}

// ──────────────────────────────────────────────────────────────────────
// K/V pre-staging
// ──────────────────────────────────────────────────────────────────────

/// Window `w`'s scale exponent in the staging oracle's K: its absmax is
/// `127 · 2^-k`, so the window's scale is exactly `2^-k` and every code is an
/// exact product — nothing the device's fast-math division could round
/// differently from the host's.
fn stage_window_exp(w: usize) -> i32 {
    7 + (w % 3) as i32
}

/// The staging oracle's K at token `t`, KV head `h`, dim `d` (head_dim 256,
/// 16 rotary pairs — dims 0..16 rotate against 128..144, the rest are
/// pass-through):
///
/// - dim 20 of every window, a pass-through dim: `±127 · 2^-k`, the window's
///   absmax, which fixes its scale at `2^-k`;
/// - a rotating pair: one side nonzero and the other zero, alternating by dim
///   and token, so each rotated value is one rounded product whichever way a
///   contraction fuses `l·c − h·s`;
/// - every other dim: a whole number of `2^-k` steps under 60, so its code is
///   that whole number.
fn stage_k_value(t: usize, h: usize, d: usize) -> f32 {
    let (w, i) = (d / 32, d % 32);
    let unit = 2f32.powi(-stage_window_exp(w));
    let absmax = 127.0 * unit;
    if i == 20 {
        return if (t + h).is_multiple_of(2) {
            absmax
        } else {
            -absmax
        };
    }
    if (w == 0 || w == 4) && i < 16 {
        let lo_side = (i + t).is_multiple_of(2);
        if lo_side != (w == 0) {
            return 0.0;
        }
        // Under a quarter of its own window's absmax and so under half the
        // partner window's: neither window's absmax moves when RoPE turns a
        // value into the other.
        return pseudo(t, h, d, 0x5A1) * absmax * 0.5;
    }
    (pseudo(t, h, d, 0x5A2) * 120.0).round().clamp(-60.0, 60.0) * unit
}

/// The staging oracle's packed K and V for tokens `base..base + n`, BF16.
fn stage_kv_at(g: Geom, base: usize, n: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let mut k = Vec::with_capacity(n * g.n_kv_head * g.head_dim);
    let mut v = Vec::with_capacity(n * g.n_kv_head * g.head_dim);
    for t in base..base + n {
        for h in 0..g.n_kv_head {
            for d in 0..g.head_dim {
                k.push(stage_k_value(t, h, d));
                v.push(pseudo(t, h, d, 0x5A3));
            }
        }
    }
    let shape = (n, g.n_kv_head, g.head_dim);
    Ok((
        Tensor::from_vec(k, shape, device)?.to_dtype(DType::BF16)?,
        Tensor::from_vec(v, shape, device)?.to_dtype(DType::BF16)?,
    ))
}

/// One staged row, computed on the host: K rotated at `pos` on `rung` (the
/// half-split pairing, frequency `d` for the pair `(d, d + 128)`), quantised
/// per 32-dim window against its absmax — `fma(x, 127 / absmax, 1.5·2^23)`'s
/// low byte — with the scale as FP16 bits, and V as FP16 bits.
fn stage_row_cpu(
    k: &[f32],
    v: &[f32],
    pos: usize,
    rung: u32,
    rope: &RopeRungs,
) -> (Vec<i8>, Vec<u16>, Vec<u16>) {
    let hd = k.len();
    let half = hd / 2;
    let mut x = k.to_vec();
    for d in 0..half {
        let (c, s) = rope.cos_sin(rung, pos, d);
        let (l, h) = (k[d], k[d + half]);
        x[d] = l * c - h * s;
        x[d + half] = l * s + h * c;
    }
    let mut codes = Vec::with_capacity(hd);
    let mut scales = Vec::with_capacity(hd / 32);
    for win in x.chunks(32) {
        let a = win.iter().fold(0f32, |m, &e| m.max(e.abs()));
        let scale = a / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales.push(half::f16::from_f32(scale).to_bits());
        for &e in win {
            codes.push((e.mul_add(inv, 12_582_912.0).to_bits() & 0xff) as u8 as i8);
        }
    }
    let vbits = v
        .iter()
        .map(|&e| half::f16::from_f32(e).to_bits())
        .collect();
    (codes, scales, vbits)
}

/// **The pre-staging pass writes the bytes the attention kernel's own column
/// decode writes**, pinned to a host port of that arithmetic over every
/// position of a launch: a sealed history read through the quad decode (whole
/// four-aligned quads in one slice) and the per-column decode (the quad that
/// straddles the prefix), and the chunk's fresh tokens from the packed inputs
/// — rotated by the sequence's own rung, not the first.
///
/// `quantized` seals the history as a C5 turn with K forced to Q8_0 and V to
/// Q4_0 (unit outer scales, identity routing), so the decode reads quant
/// blocks; otherwise it is the float arena the prefill writes.
fn kv_stage_case(quantized: bool) -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    // Off the four-position grid: the quad 36..39 holds two sealed and two
    // fresh positions.
    const HISTORY: usize = 38;
    const Q_LEN: usize = 256;
    let stager = PinnedStager::new_from_device(&device);
    // 16 rotary pairs on two rungs: the trained RoPE to 128 positions, ×4 past.
    let schedule = RopeSchedule::yarn(
        32,
        10_000.0,
        128,
        vec![
            Rung {
                ceiling: 128,
                factor: 1.0,
            },
            Rung {
                ceiling: 65_536,
                factor: 4.0,
            },
        ],
        false,
    )?;
    let rope = RopeRungs::new(&schedule, &device)?;
    let rung = rope.rung_for(HISTORY + Q_LEN)?;
    assert_eq!(rung, 1, "the launch must rotate on the second rung");

    let (k_all, v_all) = stage_kv_at(g, 0, HISTORY + Q_LEN, &device)?;
    let backing =
        ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, &device, MAX_BLOCKS)?;
    let float = prefill_history(
        g,
        &backing,
        0,
        &k_all.narrow(0, 0, HISTORY)?.contiguous()?,
        &v_all.narrow(0, 0, HISTORY)?.contiguous()?,
        &rope,
        &stager,
        &device,
    )?;
    let (mut cache, slot) = if quantized {
        let policy = CompressionPolicy::new(5)
            .with_override_k_quant(Some(QuantFormat::Q8_0))
            .with_override_v_quant(Some(QuantFormat::Q4_0));
        let (sealed, formats) = seal_history_with(&backing, HISTORY, &policy, 1, &device)?;
        assert!(
            formats
                .iter()
                .all(|((k, v), _)| *k == ArenaFormatTag::Q8_0 && *v == ArenaFormatTag::Q4_0),
            "the override seals K as Q8_0 and V as Q4_0, got {formats:?}"
        );
        (sealed, 1)
    } else {
        (float, 0)
    };
    backing.ensure_for_batch_entries(&[(slot, HISTORY)], Q_LEN)?;

    // What the decode reads for each history position — the arena's values
    // as the kernels see them — and the packed inputs for the chunk.
    let (k_hist, v_hist) = backing.read_contiguous(slot, 0, HISTORY)?;
    let hist = |t: &Tensor| -> Result<Vec<f32>> {
        // [1, n_kv_head, HISTORY, hd] → per (head, position) rows.
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    };
    let (k_hist, v_hist) = (hist(&k_hist)?, hist(&v_hist)?);
    let k_flat = bits(&k_all)?;
    let v_flat = bits(&v_all)?;
    let hd = g.head_dim;
    let row = |flat: &[f32], hist: &[f32], h: usize, p: usize| -> Vec<f32> {
        if p < HISTORY {
            hist[(h * HISTORY + p) * hd..(h * HISTORY + p + 1) * hd].to_vec()
        } else {
            flat[(p * g.n_kv_head + h) * hd..(p * g.n_kv_head + h + 1) * hd].to_vec()
        }
    };

    let k_fresh = k_all.narrow(0, HISTORY, Q_LEN)?.contiguous()?;
    let v_fresh = v_all.narrow(0, HISTORY, Q_LEN)?.contiguous()?;
    let generation = stager.begin_generation();
    let stage = {
        let caches_arr: [&mut KvCache; 1] = [&mut cache];
        paged_prefill_kv_stage(
            &caches_arr[..],
            &[HISTORY],
            &k_fresh,
            &v_fresh,
            &[Q_LEN],
            g.n_kv_head,
            g.head_dim,
            &rope,
            false,
            &generation,
        )?
    };
    assert_eq!(stage.positions, HISTORY + Q_LEN, "one row per position");

    let mut rotated = false;
    for h in 0..g.n_kv_head {
        for p in 0..HISTORY + Q_LEN {
            let (k, v) = (row(&k_flat, &k_hist, h, p), row(&v_flat, &v_hist, h, p));
            let (codes, scales, vbits) = stage_row_cpu(&k, &v, p, rung, &rope);
            let what = format!("head {h} position {p} (quantized: {quantized})");
            assert_eq!(stage.k_codes(h, p), &codes[..], "{what}: K codes");
            assert_eq!(stage.k_scales(h, p), &scales[..], "{what}: K scales");
            assert_eq!(stage.v(h, p), &vbits[..], "{what}: V");
            // The raw bytes the construction fixes, whatever the port says:
            // window scales 2^-7, 2^-8, 2^-9 (FP16 0x2000, 0x1c00, 0x1800), and
            // the absmax dim at ±127.
            for w in 0..hd / 32 {
                let want_scale = [0x2000u16, 0x1c00, 0x1800][w % 3];
                assert_eq!(
                    stage.k_scales(h, p)[w],
                    want_scale,
                    "{what}: window {w} scale"
                );
                let want_code: i8 = if (p + h) % 2 == 0 { 127 } else { -127 };
                assert_eq!(
                    stage.k_codes(h, p)[32 * w + 20],
                    want_code,
                    "{what}: dim 20"
                );
            }
            // The first rung would have rotated this position differently: the
            // stage used the sequence's own.
            if p > 0 {
                let (rung0, _, _) = stage_row_cpu(&k, &v, p, 0, &rope);
                rotated |= rung0 != codes;
            }
        }
    }
    assert!(
        rotated,
        "no position's codes depend on the rung — the case cannot tell the rungs apart"
    );
    Ok(())
}

#[test]
fn kv_stage_matches_host_port_over_float_history() -> Result<()> {
    kv_stage_case(false)
}

#[test]
fn kv_stage_matches_host_port_over_quantized_history() -> Result<()> {
    kv_stage_case(true)
}

/// The formats a slice may mix and have its quads decoded without a dispatch
/// (`candle-kernels/src/paged-prefill/linear_block.cuh`).
const LINEAR_FORMATS: [QuantFormat; 13] = [
    QuantFormat::Q8_0,
    QuantFormat::Q5_1,
    QuantFormat::Q3_0,
    QuantFormat::Q4_1,
    QuantFormat::Q2_S,
    QuantFormat::Q5_0,
    QuantFormat::Q2_A,
    QuantFormat::Q4_0,
    QuantFormat::Q1_S,
    QuantFormat::Q3_1,
    QuantFormat::Q8_1,
    QuantFormat::Q2_0,
    QuantFormat::Q2_1,
];

/// The rest, whose slices are decoded a column and a format at a time.
const OTHER_FORMATS: [QuantFormat; 8] = [
    QuantFormat::Q8_KS,
    QuantFormat::Q4_KS,
    QuantFormat::Q0_V,
    QuantFormat::Q1_A,
    QuantFormat::Q0_X,
    QuantFormat::Q0_M2,
    QuantFormat::Q0_M4,
    QuantFormat::Q0,
];

/// `source`'s chunks with a different format in each palette of every head:
/// the first [`LINEAR_FORMATS`]`.len()` chunks mix linear formats alone, the
/// rest hold one of [`OTHER_FORMATS`] among them. The dims are routed by a
/// shuffled map and every palette is read through an outer scale of its own,
/// `scales` for the four of K and of V.
fn mixed_palettes(
    backing: &ChunkedKvBacking,
    source: &SealedSequence,
    head_dim: usize,
    scales: [f32; N_PALETTE],
    device: &Device,
) -> Result<SealedSequence> {
    let Device::Cuda(cuda) = device else {
        unreachable!("gated on a CUDA device")
    };
    let seal = |f: QuantFormat| -> Result<SealedSequence> {
        let policy = CompressionPolicy::new(5)
            .with_override_k_quant(Some(f))
            .with_override_v_quant(Some(f));
        let mut pinned: Option<PinnedBuf> = None;
        let stream = cuda.cuda_stream();
        let mut out =
            quantize_sealed_in_place(backing, &[source], &policy, device, &stream, &mut pinned)?;
        Ok(out.remove(0))
    };
    let linear = LINEAR_FORMATS
        .iter()
        .map(|&f| seal(f))
        .collect::<Result<Vec<_>>>()?;
    let other = OTHER_FORMATS
        .iter()
        .map(|&f| seal(f))
        .collect::<Result<Vec<_>>>()?;
    let mut mixed = source.clone();
    for (c, chunk) in mixed.chunks.iter_mut().enumerate() {
        // Side 0 is K, side 1 is V.
        let sealed = |side: usize, p: usize| {
            let from = if c >= linear.len() && p == c % N_PALETTE {
                &other[(c + side) % other.len()]
            } else {
                &linear[(c + 3 * p + 5 * side) % linear.len()]
            };
            &from.chunks[c]
        };
        let heads = chunk.gids.n_kv_head();
        let (mut gids, mut k_fmt, mut v_fmt) = (Vec::new(), Vec::new(), Vec::new());
        for h in 0..heads {
            for p in 0..N_PALETTE {
                let (k, v) = (sealed(0, p), sealed(1, p));
                gids.push(k.gids.k_gid_pal(h, p).clone());
                gids.push(v.gids.v_gid_pal(h, p).clone());
                k_fmt.push(k.k_fmt[h * N_PALETTE + p]);
                v_fmt.push(v.v_fmt[h * N_PALETTE + p]);
            }
        }
        let map =
            |seed: u64| Arc::new(shuffled_pal_map(head_dim, seed)[..head_dim / 4].repeat(heads));
        chunk.gids = HeadGids::from_vec(gids);
        chunk.k_fmt = Arc::new(k_fmt);
        chunk.v_fmt = Arc::new(v_fmt);
        chunk.k_pal = map(c as u64);
        chunk.v_pal = map(0x100 + c as u64);
        chunk.k_scale = Arc::new(scales.repeat(heads));
        chunk.v_scale = Arc::new(scales.repeat(heads));
        chunk.meta = None;
    }
    Ok(mixed)
}

/// **Palettes of different formats are staged as an element at a time reads
/// them**, whatever path their columns take: every quant format beside others
/// in one head, behind a scattered routing and outer scales that are no power
/// of two. Pinned to the checksums of a decode that dispatched on the format
/// of every element.
///
/// `cut` drops that many tokens off the first chunk, so every later quad lies
/// off its chunk's four-token grid and some straddle two chunks.
fn kv_stage_mixed_case(cut: u16, golden: u64) -> Result<()> {
    let _guard = gpu_serial();
    let Some(device) = cuda_device() else {
        return Ok(());
    };
    let g = FLASH_NEXT_HPG12;
    const CHUNKS: usize = 2 * LINEAR_FORMATS.len();
    const Q_LEN: usize = 256;
    const SEED: u64 = 0x5A7;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let backing =
        ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, &device, MAX_BLOCKS)?;
    let written = CHUNKS * CHUNK_SIZE;
    history_on_slot(g, &backing, 0, written, SEED, &rope, &stager, &device)?;
    backing.truncate_sequence_to_tokens(0, written)?;
    let source = backing.record_turn(0)?;

    let stage = |scales: [f32; N_PALETTE]| -> Result<(KvStageHost, Tensor)> {
        let mut mixed = mixed_palettes(&backing, &source, g.head_dim, scales, &device)?;
        mixed.chunks[0].token_count -= cut;
        mixed.token_count -= cut as usize;
        let history = mixed.token_count;
        let mut cache = KvCache::new(2, 64);
        cache.force_dtype(DType::BF16);
        cache.set_chunked_backing(&backing, 1, None)?;
        backing.truncate_sequence_to_blocks(1, 0)?;
        backing.inject_sealed_at_tail(1, &mixed)?;
        backing.push_empty_writer_chunk(1)?;
        cache.set_current_seq_len(history)?;
        backing.ensure_for_batch_entries(&[(1, history)], Q_LEN)?;
        let (k, v) = make_kv_at(g, history, Q_LEN, SEED, &[], &device)?;
        let generation = stager.begin_generation();
        let stage = paged_prefill_kv_stage(
            &[&mut cache],
            &[history],
            &k,
            &v,
            &[Q_LEN],
            g.n_kv_head,
            g.head_dim,
            &rope,
            false,
            &generation,
        )?;
        Ok((stage, backing.read_contiguous(1, 0, history)?.1))
    };

    // Through unit scales every value is exact, so V is what the host reads.
    let (exact, v) = stage([1.0; N_PALETTE])?;
    let history = v.dim(2)?;
    let v = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    for (i, want) in v.chunks(g.head_dim).enumerate() {
        let (h, p) = (i / history, i % history);
        let got = exact.v(h, p);
        for (d, (&got, &want)) in got.iter().zip(want).enumerate() {
            let got = half::f16::from_bits(got).to_f32();
            assert!(
                (got - want).abs() <= want.abs() * 1e-3 + 1e-6,
                "head {h} position {p} dim {d}: staged {got}, stored {want}"
            );
        }
    }

    let (scaled, _) = stage([3.0, 0.7, 11.0, 1.9])?;
    let mut sum = 0xcbf2_9ce4_8422_2325u64;
    for s in [&exact, &scaled] {
        for h in 0..g.n_kv_head {
            for p in 0..s.positions {
                let codes = s.k_codes(h, p).iter().map(|&c| c as u8);
                let halves = s.k_scales(h, p).iter().chain(s.v(h, p));
                for b in codes.chain(halves.flat_map(|x| x.to_le_bytes())) {
                    sum = (sum ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
    }
    assert_eq!(
        sum, golden,
        "cut {cut}: staged bytes {sum:#018x}, golden {golden:#018x} — a staged column moved"
    );
    Ok(())
}

#[test]
fn kv_stage_golden_over_mixed_palettes() -> Result<()> {
    kv_stage_mixed_case(0, 0xe10a_75b9_6a7d_0b1b)
}

#[test]
fn kv_stage_golden_over_mixed_palettes_off_the_token_grid() -> Result<()> {
    kv_stage_mixed_case(3, 0x4c5b_fe10_4a27_171f)
}

// ──────────────────────────────────────────────────────────────────────
// Depth
// ──────────────────────────────────────────────────────────────────────

/// Qwen3.8-Flash-Next's own attention geometry.
///
/// `n_head / n_kv_head = 8`, which is what routes this model to the **stripe**
/// kernel — the other decode kernels take a different traversal. None of the
/// cases above lands there at `head_dim = 256` (the `hd256` case is hpg 12), so
/// the path the released checkpoint actually decodes through had no coverage of
/// its own.
const FLASH_NEXT: Geom = Geom {
    n_head: 16,
    n_kv_head: 2,
    head_dim: 256,
};

/// The selection must still be honoured **at conversational depth**.
///
/// The shallow cases above run 100 tokens of history, which is one slice-cursor
/// step and a handful of blocks. The kernel's sparse walk maps a work index to a
/// rope position and then to a slice, and every one of those mappings is
/// identity-ish at 100 tokens — a cursor bug, an off-by-one in the prefix scan,
/// or a wrong slice for a position all need real depth and many slices before
/// they can show. This runs the same sign-only property at 32K.
#[test]
fn decode_honours_selection_at_depth() -> Result<()> {
    decode_case(FLASH_NEXT, 32_768, 0xD0E9, 0)
}

/// **Decode cost must not grow with the cache.**
///
/// This is the property QSA exists to provide and the one the engine was not
/// getting: the selection keeps a fixed budget of positions however deep the
/// cache is, so a decode step should cost the same at 128K as at 8K. Measured
/// end to end on the real checkpoint it did not — `decode:kernel` went
/// 112 ms → 28,111 ms across 8K→128K, 251× for 16× depth, while the span that
/// *computes* the selection stayed flat.
///
/// Timing the kernel directly is the short iteration: a full-model run pays
/// minutes of checkpoint load and prefill to reach one data point, and the
/// question is entirely about one launch.
///
/// Prints ms per call against depth. Flat is the pass condition; the assertion
/// is deliberately loose because this is a benchmark on a shared device, and
/// what it is guarding against is a return to super-linear growth, not a few
/// percent of noise.
#[test]
#[ignore = "microbenchmark; run with: cargo test --release --features cuda \
            -p candle-transformers --test qsa_kernel_tests \
            bench_decode_cost_vs_depth -- --ignored --nocapture"]
fn bench_decode_cost_vs_depth() -> Result<()> {
    use std::time::Instant;

    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let g = FLASH_NEXT;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    let (q1, k1, v1) = make_qkv(g, 1, 0x9001, &[], &device)?;
    let q = q1.reshape((1, g.n_head, 1, g.head_dim))?;
    let k_new = k1.reshape((1, g.n_kv_head, 1, g.head_dim))?;
    let v_new = v1.reshape((1, g.n_kv_head, 1, g.head_dim))?;

    // The released checkpoint's indexer budget.
    const TOP_K: usize = 2048;
    const WARM: usize = 3;
    const ITERS: usize = 20;
    // Every launch against one header appends the step's token to the write
    // slice; a column's launches must stay inside it.
    const _: () = assert!(WARM + ITERS < CHUNK_SIZE);
    // The level the session seals at (`session.rs`); the cache behind the live
    // chunk is quantized at this level for the whole of a conversation.
    const SEAL_LEVEL: u8 = 5;
    let mut first: Option<f64> = None;
    let mut worst = 0f64;
    let mut deepest_frac = 1f64;
    let mut sealed_first: Option<f64> = None;
    let mut sealed_worst = 0f64;
    // The dense column is the control, measured in the same run on the same
    // device: the launcher's unselected route — its own split heuristic over
    // the whole cache, the shape a short-context decode runs. A selection that
    // is genuinely driving the iteration is both far cheaper than it and far
    // flatter across depth; one that is merely *masking* a dense walk tracks it.
    //
    // The BF16 columns measure the kernel's float path — the arena format the
    // prefill writes and the live chunk keeps. The sealed column measures what
    // production decode actually walks at depth: the same history quantized
    // through the session's compression policy, staged as quant block runs and
    // read through as int8, which is a different kernel path with its own cost.
    //
    // The slot header is built once per column and the timed loop launches
    // the wrapper alone, so the columns are the decode path — kernel, split
    // combine, commit — and not the harness's host-side slice-table build,
    // which grows with depth (4,096 kvhead records at 128K) and would swamp a
    // kernel that takes a tenth of a millisecond.
    println!(
        "\n  depth      selected   sparse ms   dense ms   sealed-C{SEAL_LEVEL} ms   \
         sparse vs 8K   sparse/dense   sealed vs 8K"
    );
    let mut sealed_formats = Vec::new();
    for &history in &[8_192usize, 32_768, 131_072] {
        let visible = history + 1;
        let none_alt = vec![false; history];
        let (backing, cache) =
            build_history_slot(g, history, 0x9001, &none_alt, &rope, &stager, &device)?;
        let (entries, selected) = budget_row(visible, TOP_K, 0);
        let n_sel = selected.iter().filter(|&&s| s).count();
        let sel = selection(&[entries], &device)?;

        let time_it = |c: &KvCache, s: Option<&QsaSelection>| -> Result<f64> {
            let headers = SlotHeaders::build(g, &backing, c, &stager, &device)?;
            // Warm: the first launch pays module load.
            for _ in 0..WARM {
                headers.decode(g, &q, &k_new, &v_new, &rope, s)?;
            }
            device.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                headers.decode(g, &q, &k_new, &v_new, &rope, s)?;
            }
            device.synchronize()?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0 / ITERS as f64)
        };
        let ms = time_it(&cache, Some(&sel))?;
        let ms_dense = time_it(&cache, None)?;
        // Sealing records slot 0's chunks, so it runs after the float columns
        // have finished with them.
        let (sealed, formats) = seal_history(&backing, history, SEAL_LEVEL, 1, &device)?;
        let ms_sealed = time_it(&sealed, Some(&sel))?;
        sealed_formats = formats;

        let base = *first.get_or_insert(ms);
        let rel = ms / base;
        worst = worst.max(rel);
        let frac = ms / ms_dense;
        deepest_frac = frac;
        let sealed_rel = ms_sealed / *sealed_first.get_or_insert(ms_sealed);
        sealed_worst = sealed_worst.max(sealed_rel);
        println!(
            "  {history:>7}  {n_sel:>9}  {ms:>9.3}  {ms_dense:>9.3}  {ms_sealed:>12.3}  \
             {rel:>12.2}×  {frac:>13.3}  {sealed_rel:>12.2}×"
        );
    }
    println!("  sealed formats (K, V) → bands: {sealed_formats:?}");
    // The selected walk is O(selection): the kernel enumerates the row's
    // entries, resolves each run to its 32-token tile, and while a tile's K/V
    // quads are read straight into registers the staging warp resolves the
    // next tile's descriptors and prefetches its spans into L2. What depth
    // still costs is the working set: 2,048 tiles scattered over 16 MB sit in
    // L2, over 268 MB they do not, and each tile's first touch is a DRAM round
    // trip — under ncu that is 11 µs warm against 19 µs cold at every rung,
    // and this harness reads 0.023–0.031 ms across 8K→128K (kernel + split
    // combine + commit, pipelined). The guards hold the two properties that
    // make the selection worth having — cost bounded across depth, and well
    // under the unselected walk at the deepest rung — with headroom for the
    // machine's own variance (a single run on the same build has swung by a
    // quarter).
    assert!(
        worst < 2.5,
        "decode cost grew {worst:.2}× across 16× depth at a fixed selection budget — \
         the sparse walk has regressed to scanning the cache"
    );
    assert!(
        deepest_frac < 0.9,
        "at the deepest rung the selection cost {deepest_frac:.3} of a dense walk — \
         a selection that does not beat walking everything is not being used to \
         drive the iteration"
    );
    assert!(
        sealed_worst < 2.5,
        "sealed-chunk decode cost grew {sealed_worst:.2}× across 16× depth at a fixed \
         selection budget — the quant staging path has regressed to scanning the cache"
    );
    Ok(())
}

/// **Prefill cost must not grow with the cache either.**
///
/// [`bench_decode_cost_vs_depth`] holds for one query. A prompt chunk is the
/// same question asked `q_len` times at once: every packed query keeps a fixed
/// budget of positions, so one prefill launch over a chunk against 128K of
/// history should cost what it costs against 8K. Measured end to end on the
/// real checkpoint it did not — `prefill:kernel` went 2,370 → 9,821 →
/// 40,201 ms across 8K → 16K → 32K of prompt, 4.1× per doubling — and the
/// speculative verify, a multi-token step through the same kernel, carried the
/// only depth term left in decode once the decode kernel was flat.
///
/// The chunk is the engine's own prefill width; the selection is the released
/// checkpoint's budget, spread over the history the way [`budget_row`] spreads
/// it, so a query tile's selected positions land in scattered 32-token tiles
/// rather than clustered ones — the least favourable case for a walk that
/// visits only the tiles a tile of queries selects. The dense column is the
/// same launch with no selection: a kernel that applies the selection as a
/// mask over a full causal walk tracks it; one that walks the selection is far
/// cheaper and flat.
///
/// The timed call is the prefill wrapper — slot headers, kernel, split
/// combine, fresh K/V writeback — which is what a prefill layer launches.
#[test]
#[ignore = "microbenchmark; run with: cargo test --release --features cuda \
            -p candle-transformers --test qsa_kernel_tests \
            bench_prefill_cost_vs_depth -- --ignored --nocapture"]
fn bench_prefill_cost_vs_depth() -> Result<()> {
    use std::time::Instant;

    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let g = FLASH_NEXT;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    // One prompt chunk, at the width the engine prefills in.
    const Q_LEN: usize = 2048;
    // The released checkpoint's indexer budget.
    const TOP_K: usize = 2048;
    const WARM: usize = 2;
    const ITERS: usize = 5;
    let deepest = 131_072usize;

    let mut first: Option<f64> = None;
    let mut worst = 0f64;
    let mut deepest_frac = 1f64;
    println!(
        "\n  history   chunk   selected/query   sparse ms   dense ms   sparse vs 8K   sparse/dense"
    );
    for &history in &[8_192usize, 32_768, deepest] {
        let (backing, mut cache) = build_history_slot(
            g,
            history,
            0x9002,
            &none_alt(history),
            &rope,
            &stager,
            &device,
        )?;
        // The chunk's own tokens follow the history, so the values are the
        // ones a single-call build of `history + Q_LEN` would have produced.
        let (q, k, v) = make_qkv_at(g, history, Q_LEN, 0x9002, &[], &device)?;
        // Neighbouring tokens at opposite phases: the block walks two budgets'
        // worth of blocks, the way it does under the indexer.
        let mut rows = Vec::with_capacity(Q_LEN);
        let mut n_sel = 0;
        for t in 0..Q_LEN {
            let (entries, selected) = budget_row(history + t + 1, TOP_K, t & 1);
            n_sel = selected.iter().filter(|&&s| s).count();
            rows.push(entries);
        }
        let sel = selection(&rows, &device)?;

        let mut time_it = |s: Option<&QsaSelection>| -> Result<f64> {
            let mut launch = |s: Option<&QsaSelection>| -> Result<()> {
                // Each launch appends the chunk's tokens to the slot; cut the
                // previous launch's tail so every run prefills at the same
                // offset. Both walks pay it, in the timed loop.
                backing.truncate_sequence_to_tokens(0, history)?;
                backing.ensure_for_batch_entries(&[(0, history)], Q_LEN)?;
                let generation = stager.begin_generation();
                let mut caches_arr: [&mut KvCache; 1] = [&mut cache];
                paged_prefill_batched(
                    None,
                    &mut caches_arr[..],
                    &[history],
                    &q,
                    &k,
                    &v,
                    1,
                    &[Q_LEN],
                    g.n_head,
                    g.n_kv_head,
                    g.head_dim,
                    None,
                    &rope,
                    false,
                    &generation,
                    &std::cell::RefCell::new(None),
                    s,
                )?;
                Ok(())
            };
            for _ in 0..WARM {
                launch(s)?;
            }
            device.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                launch(s)?;
            }
            device.synchronize()?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0 / ITERS as f64)
        };
        let ms = time_it(Some(&sel))?;
        let ms_dense = time_it(None)?;

        let base = *first.get_or_insert(ms);
        let rel = ms / base;
        worst = worst.max(rel);
        let frac = ms / ms_dense;
        deepest_frac = frac;
        println!(
            "  {history:>7}  {Q_LEN:>6}  {n_sel:>14}  {ms:>9.1}  {ms_dense:>9.1}  \
             {rel:>12.2}×  {frac:>13.3}"
        );
    }
    assert!(
        worst < 2.5,
        "prefill cost grew {worst:.2}× across 16× depth at a fixed selection budget — \
         the prefill walk is scanning the cache"
    );
    assert!(
        deepest_frac < 0.9,
        "at the deepest rung a selected prefill cost {deepest_frac:.3} of a dense one — \
         the selection is a mask over a full walk, not the walk"
    );
    Ok(())
}

/// **A bulk launch shared by many sequences.** The engine's ingest groups put
/// eight members of about a thousand rows each into one forward, every one deep
/// enough to be staged and to carry, where [`bench_prefill_production_shape`]
/// times one member of 8K rows. Same rows, same budget, same depth per member:
/// the columns differ only in how the rows are split across sequences.
#[test]
#[ignore = "microbenchmark; run with: cargo test --release --features cuda \
            -p candle-transformers --test qsa_kernel_tests \
            bench_prefill_many_members -- --ignored --nocapture"]
fn bench_prefill_many_members() -> Result<()> {
    use std::time::Instant;

    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let g = FLASH_NEXT;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    const HISTORY: usize = 65_536;
    const ROWS: usize = 8192;
    const TOP_K: usize = 2048;
    const WARM: usize = 1;
    const ITERS: usize = 3;
    const MEMBERS: usize = 8;

    // Every member's history in its own slot of one backing, built the way
    // `build_history_slot` builds slot 0: each row reads only its tail block.
    let blocks = MEMBERS * ((HISTORY + ROWS) / CHUNK_SIZE + 2);
    let backing = ChunkedKvBacking::new(4, g.n_kv_head, g.head_dim, DType::BF16, &device, blocks)?;
    let mut caches: Vec<KvCache> = Vec::with_capacity(MEMBERS);
    let (k_hist, v_hist) = make_kv_at(g, 0, HISTORY, 0x9004, &none_alt(HISTORY), &device)?;
    let q_hist = Tensor::zeros((HISTORY, g.n_head, g.head_dim), DType::BF16, &device)?;
    let tail_only: Vec<Vec<u32>> = (0..HISTORY)
        .map(|t| budget_row(t + 1, RATIO, 0).0)
        .collect();
    let tail_only = selection(&tail_only, &device)?;
    for slot in 0..MEMBERS {
        let mut cache = KvCache::new(2, 64);
        cache.force_dtype(DType::BF16);
        cache.set_chunked_backing(&backing, slot, None)?;
        backing.ensure_for_batch_entries(&[(slot, 0)], HISTORY)?;
        let generation = stager.begin_generation();
        {
            let mut arr: [&mut KvCache; 1] = [&mut cache];
            let _ = paged_prefill_batched(
                None,
                &mut arr[..],
                &[0],
                &q_hist,
                &k_hist,
                &v_hist,
                1,
                &[HISTORY],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                Some(&tail_only),
            )?;
        }
        cache.set_current_seq_len(HISTORY)?;
        caches.push(cache);
    }

    // The same 8K rows, one member of them or split evenly across all.
    let mut time_split = |members: usize| -> Result<f64> {
        let q_len = ROWS / members;
        let (q, k, v) = make_qkv_at(g, HISTORY, q_len, 0x9004, &[], &device)?;
        let rep = |t: &Tensor| -> Result<Tensor> { Tensor::cat(&vec![t.clone(); members], 0) };
        let (q, k, v) = (rep(&q)?, rep(&k)?, rep(&v)?);
        let rows: Vec<Vec<u32>> = (0..members)
            .flat_map(|_| (0..q_len).map(|t| budget_row(HISTORY + t + 1, TOP_K, t & 1).0))
            .collect();
        let sel = selection(&rows, &device)?;
        let offsets = vec![HISTORY; members];
        let q_lens = vec![q_len; members];
        let launch = |caches: &mut [KvCache]| -> Result<()> {
            for slot in 0..members {
                backing.truncate_sequence_to_tokens(slot, HISTORY)?;
                backing.ensure_for_batch_entries(&[(slot, HISTORY)], q_len)?;
            }
            let generation = stager.begin_generation();
            let mut arr: Vec<&mut KvCache> = caches[..members].iter_mut().collect();
            paged_prefill_batched(
                None,
                &mut arr[..],
                &offsets,
                &q,
                &k,
                &v,
                members,
                &q_lens,
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                Some(&sel),
            )?;
            Ok(())
        };
        for _ in 0..WARM {
            launch(&mut caches)?;
        }
        device.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            launch(&mut caches)?;
        }
        device.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0 / ITERS as f64)
    };
    let one = time_split(1)?;
    let two = time_split(2)?;
    let eight = time_split(MEMBERS)?;
    println!(
        "\n  history {HISTORY} per member, {ROWS} rows, budget {TOP_K}\n  \
         1 member {one:.1} ms   2 members {two:.1} ms   {MEMBERS} members {eight:.1} ms"
    );
    Ok(())
}

/// **The prefill launch the engine actually issues at depth.**
///
/// [`bench_prefill_cost_vs_depth`] times a 2K chunk over a BF16 history held in
/// one piece. A production bulk chunk differs on three axes at once: it is the
/// engine's 8K width, the history behind it is sealed through the compression
/// policy, and a projected context is assembled from placed pieces — each its
/// own index page ending in a short block, so selected blocks sit off the
/// four-position grid the pre-stage copies in quads. Each column changes one
/// axis from its left neighbour, so a cost that appears only in production
/// lands in the column that introduced it.
#[test]
#[ignore = "microbenchmark; run with: cargo test --release --features cuda \
            -p candle-transformers --test qsa_kernel_tests \
            bench_prefill_production_shape -- --ignored --nocapture"]
fn bench_prefill_production_shape() -> Result<()> {
    use std::time::Instant;

    let _guard = gpu_serial();
    let device = match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => d,
        _ => {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        }
    };
    let g = FLASH_NEXT;
    let stager = PinnedStager::new_from_device(&device);
    let rope = rope_of(g, &device)?;
    const Q_LEN: usize = 8192;
    const TOP_K: usize = 2048;
    // 36 whole blocks and a short one of 2 cells, as a placed file read leaves.
    const PIECE: usize = 146;
    const SEAL_LEVEL: u8 = 5;
    const WARM: usize = 1;
    const ITERS: usize = 3;
    // A whole number of pieces at the harness's depth ceiling.
    let history = (131_072 / PIECE) * PIECE;

    let (backing, mut cache) = build_history_slot(
        g,
        history,
        0x9003,
        &none_alt(history),
        &rope,
        &stager,
        &device,
    )?;
    let (q, k, v) = make_qkv_at(g, history, Q_LEN, 0x9003, &[], &device)?;
    let flat_rows: Vec<Vec<u32>> = (0..Q_LEN)
        .map(|t| budget_row(history + t + 1, TOP_K, t & 1).0)
        .collect();
    let flat_sel = selection(&flat_rows, &device)?;
    let layout = piece_layout(history, PIECE);
    let paged_rows: Vec<Vec<u32>> = (0..Q_LEN)
        .map(|t| paged_budget_row(&layout, history + t + 1, TOP_K, t & 1))
        .collect();
    let paged_sel = paged_selection(&layout, &paged_rows, &device)?;

    let time_it = |cache: &mut KvCache, slot: usize, s: &QsaSelection| -> Result<f64> {
        let mut launch = || -> Result<()> {
            backing.truncate_sequence_to_tokens(slot, history)?;
            backing.ensure_for_batch_entries(&[(slot, history)], Q_LEN)?;
            let generation = stager.begin_generation();
            let mut caches_arr: [&mut KvCache; 1] = [&mut *cache];
            paged_prefill_batched(
                None,
                &mut caches_arr[..],
                &[history],
                &q,
                &k,
                &v,
                1,
                &[Q_LEN],
                g.n_head,
                g.n_kv_head,
                g.head_dim,
                None,
                &rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                Some(s),
            )?;
            Ok(())
        };
        for _ in 0..WARM {
            launch()?;
        }
        device.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            launch()?;
        }
        device.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0 / ITERS as f64)
    };
    // Stratified selection at production depth ranks one budget per window, so
    // a row attends `windows × budget`: four windows' worth at ~500K.
    const STRATA_WINDOWS: usize = 4;
    let strata_rows: Vec<Vec<u32>> = (0..Q_LEN)
        .map(|t| paged_budget_row(&layout, history + t + 1, TOP_K * STRATA_WINDOWS, t & 1))
        .collect();
    let strata_sel = paged_selection(&layout, &strata_rows, &device)?;

    let bf16_flat = time_it(&mut cache, 0, &flat_sel)?;
    let bf16_paged = time_it(&mut cache, 0, &paged_sel)?;
    let (mut sealed, formats) = seal_history(&backing, history, SEAL_LEVEL, 1, &device)?;
    let sealed_flat = time_it(&mut sealed, 1, &flat_sel)?;
    let sealed_paged = time_it(&mut sealed, 1, &paged_sel)?;
    let sealed_strata = time_it(&mut sealed, 1, &strata_sel)?;
    println!(
        "\n  history {history}, chunk {Q_LEN}, budget {TOP_K}, piece {PIECE}, sealed C{SEAL_LEVEL} \
         ({formats:?})\n  bf16 flat {bf16_flat:.1} ms   bf16 paged {bf16_paged:.1} ms   \
         sealed flat {sealed_flat:.1} ms   sealed paged {sealed_paged:.1} ms   \
         sealed paged ×{STRATA_WINDOWS} windows {sealed_strata:.1} ms"
    );
    // **Index pages at production granularity.** A projected context closes an
    // index page at every reasoning boundary and break token, so a page can be a
    // few tokens long: every one of them ends in a short block, and every block
    // after it starts off the four-position grid the pre-stage copies in quads.
    // Each divides the history (146 · 897), so the sealed slot serves every one.
    for piece in [39usize, 13, 3] {
        let layout = piece_layout(history, piece);
        let rows: Vec<Vec<u32>> = (0..Q_LEN)
            .map(|t| paged_budget_row(&layout, history + t + 1, TOP_K * STRATA_WINDOWS, t & 1))
            .collect();
        let sel = paged_selection(&layout, &rows, &device)?;
        let ms = time_it(&mut sealed, 1, &sel)?;
        println!(
            "  piece {piece:>3}: {} pages, sealed ×{STRATA_WINDOWS} windows {ms:.1} ms",
            layout.len()
        );
    }
    Ok(())
}
