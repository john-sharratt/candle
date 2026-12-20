//! Synthetic decode-fixture construction.
//!
//! A [`Fixture`] is a fully-built paged-decode problem: a KV arena populated
//! by prefilling deterministic synthetic tokens at a chosen storage format,
//! plus the freshly-projected decode-step Q/K/V. [`Fixture::decode`] builds
//! the per-slot `SlotHeader` array, launches one decode step, and advances
//! every slot past the token it scattered.
//!
//! The slot-state the kernel walks is built by the production decode metadata
//! path (`ChunkedKvBacking::sync_decode_gpu_chunks_snapshot` on the live
//! device-resident slot, the same call `build_decode_metadata_at` makes), so
//! any A/B divergence points at the kernel, not the harness — and the timings
//! see the memory placement production sees.

use std::time::Duration;

use rayon::prelude::*;

use candle::quantized::pinned_staging::{PinnedBuf, PinnedStager};
use candle::{DType, Device, Result, Tensor};
use candle_nn::kv_cache::{
    quantize_sealed_in_place, ChunkedKvBacking, CompressionPolicy, KvCache, KvFormat, CHUNK_SIZE,
};
use candle_transformers::models::prefill_utils::{
    paged_decode_attn, paged_decode_attn_q8, paged_prefill_batched, CLASSES,
};
use candle_transformers::models::rope_schedule::{RopeRungs, RopeSchedule};
use candle_transformers::models::slot_header::{SlotHeaderHost, SLOT_HEADER_BYTES};

use crate::adapter::{class_sums, f16_rounded, HarnessAdapter};
use crate::formats::ArenaFmt;
use crate::scenarios::Scenario;
use crate::timing::gpu_timed;

/// Resolve the (qkv, arena_dtype, force_dtype) triple for a (scenario, format).
///
/// `qkv` is the dtype of the decode-step Q/k_new/v_new and the kernel output.
/// `arena_dtype` is what `paged_decode_attn` is told the arena is (it selects
/// the typed kernel path). `force` is the cache's active-chunk write dtype.
fn resolve_dtypes(sc: &Scenario, fmt: ArenaFmt) -> (DType, DType, DType) {
    match fmt {
        ArenaFmt::Float(DType::F16) => (DType::F16, DType::F16, DType::F16),
        ArenaFmt::Float(DType::BF16) => (DType::BF16, DType::BF16, DType::BF16),
        // FP8 float arenas dispatch through the bf16 typed path in v2.
        ArenaFmt::Float(DType::F8E4M3) => (DType::BF16, DType::F8E4M3, DType::F8E4M3),
        ArenaFmt::Float(other) => (sc.compute, other, other),
        ArenaFmt::Quant(_) => (sc.compute, sc.compute, sc.compute),
        // RealQuant: source/active arena is F16, decode computes in F16.
        ArenaFmt::RealQuant { .. } => (DType::F16, DType::F16, DType::F16),
    }
}

/// Which rotary table the fixture is built with.
///
/// The golden gate compares the kernel against a plain FP32 attention that
/// does not replicate RoPE, so it builds with `Identity` (all-zero inverse
/// frequencies: cos = 1, sin = 0 — the kernel still runs its rotary path,
/// the rotation is just the identity). The bench builds with `Real` so the
/// rotary arithmetic is timed as production runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rope {
    Identity,
    Real,
}

/// Which decode a step runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodePath {
    /// `paged_decode_attn`: the normalised row in the compute dtype.
    Plain,
    /// `paged_decode_attn_q8`: the gate fused, the row emitted as q8a1024.
    Q8Gated,
}

/// A built, ready-to-run synthetic decode problem.
pub struct Fixture {
    pub scenario: Scenario,
    backing: ChunkedKvBacking,
    caches: Vec<KvCache>,
    q_dec: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    /// The q8 decode's output gate, `[num_slots, n_q_head · head_dim]` BF16.
    gate: Tensor,
    /// The reading adapter every decode applies, once attached.
    adapter: Option<HarnessAdapter>,
    rope_rungs: RopeRungs,
    /// The Q/K/V and kernel-output dtype.
    qkv_dt: DType,
    arena_dtype: DType,
    softmax_scale: f32,
    /// Device time the real-quant seal took (format selection + palette
    /// conversion) summed over the slots; zero for a directly-typed arena.
    pub seal: Duration,
}

impl Fixture {
    /// Build the arena (prefill `ctx_len` synthetic tokens per slot) and the
    /// decode-step inputs. Returns an `Err` if the (scenario, format) pairing
    /// is unsupported (e.g. a format that cannot be a uniform sealing format);
    /// the caller treats that as a skip, not a fatal error.
    pub fn build(
        sc: &Scenario,
        fmt: ArenaFmt,
        rope: Rope,
        device: &Device,
        stager: &PinnedStager,
    ) -> Result<Fixture> {
        let (qkv_dt, arena_dtype, force_dt) = resolve_dtypes(sc, fmt);
        let max_blocks = sc.kv_len().div_ceil(CHUNK_SIZE) + 2;
        let max_seq = max_blocks * CHUNK_SIZE;

        // RealQuant builds an adaptive F16-source backing whose compression
        // candidate arenas are pre-warmed, then quantizes the sealed sequence
        // after prefill (see below).
        let policy: Option<CompressionPolicy> = match fmt {
            ArenaFmt::RealQuant {
                level,
                override_fmt,
            } => {
                let mut p = CompressionPolicy::new(level);
                if let Some(qf) = override_fmt {
                    p = p
                        .with_override_k_quant(Some(qf))
                        .with_override_v_quant(Some(qf));
                }
                Some(p)
            }
            _ => None,
        };

        // A segmented layout is built through one scratch slot past the
        // active ones: each segment is prefilled there, sealed, and injected
        // onto its slot.
        let n_backing_slots = sc.num_slots + usize::from(!sc.segments.is_empty());
        let backing = if let Some(pol) = &policy {
            ChunkedKvBacking::new_with_format_adaptive(
                n_backing_slots,
                sc.n_kv_head,
                sc.head_dim,
                KvFormat::Float(DType::F16),
                KvFormat::Float(DType::F16),
                device,
                max_seq,
                Some(*pol),
            )?
        } else {
            match fmt.kv_format() {
                KvFormat::Float(dt) => ChunkedKvBacking::new(
                    n_backing_slots,
                    sc.n_kv_head,
                    sc.head_dim,
                    dt,
                    device,
                    max_seq,
                )?,
                kf @ KvFormat::Quantized(_) => ChunkedKvBacking::new_with_format(
                    n_backing_slots,
                    sc.n_kv_head,
                    sc.head_dim,
                    kf,
                    kf,
                    device,
                    max_seq,
                )?,
            }
        };

        let inv_freq = make_inv_freq(sc.head_dim, rope);
        let rope_rungs = RopeRungs::new(&RopeSchedule::stated(inv_freq, usize::MAX)?, device)?;

        let mut caches = Vec::with_capacity(sc.num_slots);
        let mut seal = Duration::ZERO;
        for slot in 0..sc.num_slots {
            let mut cache = KvCache::new(2, max_seq);
            cache.force_dtype(force_dt);
            cache.set_chunked_backing(&backing, slot, None)?;
            let seed = 0x51A7_0000u64 ^ (slot as u64).wrapping_mul(0x9E37_79B9);
            let (q, k, v) = make_prefill_qkv(sc, sc.ctx_len, seed, qkv_dt, device)?;
            if sc.segments.is_empty() {
                // The prefill writes into the slot's write region, which the
                // scheduler allocates before the pass; the harness does the same.
                backing.ensure_for_batch_entries(&[(slot, 0)], sc.ctx_len)?;
                run_prefill(&mut cache, &q, &k, &v, sc.ctx_len, sc, &rope_rungs, stager)?;
            } else {
                // Segment by segment through the scratch slot: prefill it
                // fresh, drop the empty writer chunk the prefill's decode
                // priming may have appended, seal, inject onto this slot. The
                // slot's chunk usages come out exactly as `segments` says, and
                // every segment after the first starts in a fresh chunk — the
                // projection's own mechanism. Stored K is unrotated, so the
                // scratch prefill's positions do not matter; the decode ropes
                // by the injected position.
                let scratch = sc.num_slots;
                let mut scratch_cache = KvCache::new(2, max_seq);
                scratch_cache.force_dtype(force_dt);
                scratch_cache.set_chunked_backing(&backing, scratch, None)?;
                let mut start = 0usize;
                for &len in sc.segments {
                    let qs = q.narrow(0, start, len)?.contiguous()?;
                    let ks = k.narrow(0, start, len)?.contiguous()?;
                    let vs = v.narrow(0, start, len)?.contiguous()?;
                    backing.truncate_sequence_to_blocks(scratch, 0)?;
                    scratch_cache.set_current_seq_len(0)?;
                    backing.ensure_for_batch_entries(&[(scratch, 0)], len)?;
                    run_prefill(
                        &mut scratch_cache,
                        &qs,
                        &ks,
                        &vs,
                        len,
                        sc,
                        &rope_rungs,
                        stager,
                    )?;
                    backing.truncate_sequence_to_blocks(scratch, len.div_ceil(CHUNK_SIZE))?;
                    let sealed = backing.record_turn(scratch)?;
                    backing.inject_sealed_at_tail(slot, &sealed)?;
                    start += len;
                    cache.set_current_seq_len(start)?;
                }
                assert_eq!(start, sc.ctx_len, "segments sum to ctx_len");
            }

            // RealQuant: convert the freshly-sealed R16 sequence into genuine
            // palette4-quantized chunks via the production quantize-on-evict
            // path, then re-inject so the decode reads quantized K/V. The
            // adaptive policy yields non-unity palette maps; an override policy
            // yields a uniform format with a unity palette.
            if let Some(pol) = &policy {
                // The chunks actually holding tokens — a holed layout has more
                // of them than `ctx_len / 32` — less the empty writer chunk the
                // prefill's decode priming may have appended past them.
                let real_chunks = if sc.segments.is_empty() {
                    sc.ctx_len.div_ceil(CHUNK_SIZE).max(1)
                } else {
                    backing.sequence_block_count(slot).unwrap_or(0).max(1)
                };
                backing.truncate_sequence_to_blocks(slot, real_chunks)?;
                let r16 = backing.record_turn(slot)?;
                let copy_stream = match device {
                    Device::Cuda(d) => d.cuda_stream(),
                    _ => candle::bail!("real-quant requires a CUDA device"),
                };
                let mut scratch: Option<PinnedBuf> = None;
                let (warm, dt) = gpu_timed(device, || {
                    quantize_sealed_in_place(
                        &backing,
                        &[&r16],
                        pol,
                        device,
                        &copy_stream,
                        &mut scratch,
                    )
                })?;
                seal += dt;
                backing.truncate_sequence_to_blocks(slot, 0)?;
                backing.inject_sealed_at_tail(slot, &warm[0])?;
                cache.set_current_seq_len(sc.ctx_len)?;
            }

            // The persistent decode slot buffer's lengths self-increment only
            // on decode steps; the prefill's tokens sit past its stale tail
            // until the writer region is re-serialised — marked once, after
            // the prefill, as the engine's `mark_decode_slot_states` does, and
            // re-serialised by the first sync.
            backing.mark_decode_writer_stale(&[(slot, cache.current_seq_len())])?;
            caches.push(cache);
        }

        let (q_dec, k_new, v_new) = make_decode_qkv(sc, qkv_dt, device)?;
        let gate = Tensor::zeros(
            (sc.num_slots, sc.n_q_head * sc.head_dim),
            DType::BF16,
            device,
        )?;

        Ok(Fixture {
            scenario: sc.clone(),
            backing,
            caches,
            q_dec,
            k_new,
            v_new,
            gate,
            adapter: None,
            rope_rungs,
            qkv_dt,
            arena_dtype,
            softmax_scale: 1.0f32 / (sc.head_dim as f32).sqrt(),
            seal,
        })
    }

    /// Every decode and prefill after this applies the reading adapter of the
    /// scenario's sections ([`HarnessAdapter`]) — or with `empty` one that
    /// corrects nothing — its class tables exactly as long as the slots'
    /// chunks, as placement declares them: the chunks the steps after them
    /// write lie past the table and read uncorrected.
    pub fn attach_adapter(&mut self, empty: bool, device: &Device) -> Result<()> {
        let chunks = (0..self.scenario.num_slots)
            .map(|s| self.backing.sequence_block_count(s).unwrap_or(0))
            .max()
            .unwrap_or(0);
        self.adapter = Some(HarnessAdapter::build(
            &self.scenario,
            chunks,
            empty,
            device,
        )?);
        Ok(())
    }

    /// Every decode after this applies the class bias of the scenario's
    /// sections ([`HarnessAdapter::build_bias`]), its class tables as long as
    /// the slots' chunks, as [`Fixture::attach_adapter`] lays them.
    pub fn attach_bias(&mut self, device: &Device) -> Result<()> {
        let chunks = (0..self.scenario.num_slots)
            .map(|s| self.backing.sequence_block_count(s).unwrap_or(0))
            .max()
            .unwrap_or(0);
        self.adapter = Some(HarnessAdapter::build_bias(&self.scenario, chunks, device)?);
        Ok(())
    }

    /// The attached adapter.
    pub fn adapter(&self) -> Option<&HarnessAdapter> {
        self.adapter.as_ref()
    }

    /// Slot `slot`'s stored context — its `ctx_len` prefilled tokens — as the
    /// kernels read it: dequantized, divided by each palette's outer scale,
    /// dims placed by the chunk's palette map (`read_contiguous`). Token-major
    /// `(ctx_len, n_kv_head, head_dim)`, flattened.
    pub fn stored_context(&self, slot: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let (k, v) = self
            .backing
            .read_contiguous(slot, 0, self.scenario.ctx_len)?;
        let token_major = |t: Tensor| -> Result<Vec<f32>> {
            // (1, n_kv_head, ctx, head_dim) → (ctx, n_kv_head, head_dim)
            t.squeeze(0)?
                .transpose(0, 1)?
                .to_dtype(DType::F32)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        Ok((token_major(k)?, token_major(v)?))
    }

    /// Prefill `n_tokens` fresh tokens onto every slot at once — one batched
    /// launch whose prior context is the fixture's stored (possibly
    /// quantized) arena, the way a later turn's prefill reads sealed chunks —
    /// and advance every slot past them. Returns the attention output,
    /// `(num_slots · n_tokens, n_q_head, head_dim)` slot-major, and the device
    /// time. Repeated calls walk each context forward, as [`Fixture::decode`]
    /// does.
    pub fn prefill_step(
        &mut self,
        n_tokens: usize,
        device: &Device,
        stager: &PinnedStager,
    ) -> Result<(Tensor, Duration)> {
        let sc = &self.scenario;
        let qkv_dt = self.qkv_dt;
        let offsets: Vec<usize> = self.caches.iter().map(|c| c.current_seq_len()).collect();
        let entries: Vec<(usize, usize)> = offsets.iter().copied().enumerate().collect();
        self.backing.ensure_for_batch_entries(&entries, n_tokens)?;

        // One (n_tokens, head, dim) block per slot, stacked token-major into
        // the ragged (total_q, head, dim) layout the batched prefill reads.
        let mut qs = Vec::with_capacity(sc.num_slots);
        let mut ks = Vec::with_capacity(sc.num_slots);
        let mut vs = Vec::with_capacity(sc.num_slots);
        for (slot, &off) in offsets.iter().enumerate() {
            let (q, k, v) = make_prefill_qkv(sc, n_tokens, fresh_seed(slot, off), qkv_dt, device)?;
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        // Built outside the timed region: assembling the harness's input.
        let q = Tensor::cat(&qs, 0)?;
        let k = Tensor::cat(&ks, 0)?;
        let v = Tensor::cat(&vs, 0)?;
        let q_lens = vec![n_tokens; sc.num_slots];

        let generation = stager.begin_generation();
        let mut caches: Vec<&mut KvCache> = self.caches.iter_mut().collect();
        let (out, dt) = gpu_timed(device, || {
            paged_prefill_batched(
                None,
                &mut caches[..],
                &offsets,
                &q,
                &k,
                &v,
                sc.num_slots,
                &q_lens,
                sc.n_q_head,
                sc.n_kv_head,
                sc.head_dim,
                None,
                &self.rope_rungs,
                sc.rope_interleaved,
                &generation,
                &std::cell::RefCell::new(None),
                None,
                self.adapter.as_ref().map(|a| &a.launch),
            )
        })?;
        for (cache, &off) in caches.iter_mut().zip(&offsets) {
            cache.set_current_seq_len(off + n_tokens)?;
        }
        let advanced: Vec<(usize, usize)> = offsets
            .iter()
            .enumerate()
            .map(|(s, &o)| (s, o + n_tokens))
            .collect();
        self.backing.mark_decode_writer_stale(&advanced)?;
        Ok((out, dt))
    }

    /// Run one INT8 decode step at every slot's current position, then advance
    /// each slot by the token the kernel just scattered — the same two moves
    /// the production scheduler makes per token, so repeated calls walk the
    /// context forward one token at a time (through write-chunk boundaries
    /// included) instead of replaying a frozen state. Returns the output and
    /// the device-synchronized kernel wall time.
    pub fn decode(&mut self, device: &Device, stager: &PinnedStager) -> Result<(Tensor, Duration)> {
        self.decode_step(DecodePath::Plain, device, stager)
    }

    /// [`Fixture::decode`] on the path a model whose output projection reads
    /// int8 takes (`paged_decode_attn_q8`): the output gate fused into the
    /// combine and the row emitted as q8a1024, the gate's logits zero (every
    /// row halved).
    pub fn decode_q8(
        &mut self,
        device: &Device,
        stager: &PinnedStager,
    ) -> Result<(Tensor, Duration)> {
        self.decode_step(DecodePath::Q8Gated, device, stager)
    }

    fn decode_step(
        &mut self,
        path: DecodePath,
        device: &Device,
        stager: &PinnedStager,
    ) -> Result<(Tensor, Duration)> {
        let sc = &self.scenario;

        // Ensure every slot's writer chunk exists BEFORE resolving arena
        // pointers — matching the production scheduler order. Resolving first
        // and then growing a (quantized) arena per-slot inside the loop would
        // leave already-built headers pointing at stale, reallocated base
        // addresses → CUDA illegal access. This is why batched + quant decode
        // failed while float / single-slot did not.
        let entries: Vec<(usize, usize)> = self
            .caches
            .iter()
            .enumerate()
            .map(|(slot, c)| (slot, c.current_seq_len()))
            .collect();
        self.backing.ensure_for_batch_entries(&entries, 1)?;
        let arena_info = self.backing.resolve_arena_info()?;

        // The slot-state (slice headers + KvHead records) comes from the same
        // path production decode uses: `sync_decode_gpu_chunks_snapshot` with
        // an all-false snapshot mask is the LIVE path — each sequence's
        // serialised chunk state lives in its device-resident slot-state slot,
        // and the kernel's own `commit_decode_write_len_kernel` advances the
        // write chunk's length on device after every token. Memory placement is
        // part of what is being measured: the kernel opens on a dependent chain
        // of descriptor loads, so a zero-copy host mapping here would add a
        // PCIe round trip per link that production never pays.
        let generation = stager.begin_generation();
        let snapshot_mask = vec![false; entries.len()];
        let (seq_ptrs, _stats) = self.backing.sync_decode_gpu_chunks_snapshot(
            &entries,
            &arena_info,
            &generation,
            &snapshot_mask,
        )?;

        // Decode headers carry no position map (the field is zero — the
        // kernel derives positions from the slice walk). Each slot's rung is
        // the one its reach after this token falls on.
        let mut hdr_all: Vec<u8> = Vec::with_capacity(SLOT_HEADER_BYTES * sc.num_slots);
        for (&(slices_ptr, n_slices, write_slice), &(_, len)) in seq_ptrs.iter().zip(&entries) {
            SlotHeaderHost {
                n_slices,
                write_slice,
                slices_ptr,
                position_map_ptr: 0,
                rope_rung: self.rope_rungs.rung_for(len + 1)?,
                fresh_pos: 0,
            }
            .write(&mut hdr_all);
        }

        // Device-resident, as `build_decode_metadata_at` submits them: every
        // block opens on its slot header.
        let mut pinned = generation.alloc(hdr_all.len())?;
        pinned.copy_from_slice(&hdr_all);
        let headers_gpu = generation.submit_resident(pinned)?;
        let headers_ptr = headers_gpu.dev_ptr();

        // Pure GPU kernel time (see `timing`): the host-side launch/sync
        // overhead would otherwise be added to every format alike and
        // compress the ratios between them.
        // This is a kernel A/B harness, not the wave path: it times one decode
        // in isolation, so there is no generation to carve from and the output
        // is an ordinary pool allocation.
        let (out, elapsed) = gpu_timed(device, || match path {
            DecodePath::Plain => paged_decode_attn(
                None,
                &self.q_dec,
                headers_ptr,
                self.arena_dtype,
                sc.n_q_head,
                sc.n_kv_head,
                sc.head_dim,
                self.softmax_scale,
                &self.k_new,
                &self.v_new,
                &self.rope_rungs,
                sc.rope_interleaved,
                None,
                self.adapter.as_ref().map(|a| &a.launch),
            ),
            DecodePath::Q8Gated => paged_decode_attn_q8(
                None,
                &self.q_dec,
                headers_ptr,
                self.arena_dtype,
                sc.n_q_head,
                sc.n_kv_head,
                sc.head_dim,
                self.softmax_scale,
                &self.k_new,
                &self.v_new,
                &self.rope_rungs,
                sc.rope_interleaved,
                Some(&self.gate),
                None,
                self.adapter.as_ref().map(|a| &a.launch),
            ),
        })?;
        drop(headers_gpu);

        // The kernel scattered this token's K/V into each slot's write chunk
        // and committed the new write length on device; the host-side offset
        // follows, so the next call decodes the token after it.
        for cache in &mut self.caches {
            let len = cache.current_seq_len();
            cache.set_current_seq_len(len + 1)?;
        }
        Ok((out, elapsed))
    }
}

/// RoPE inverse frequencies for `head_dim` (theta = 10000), `head_dim/2` of
/// them. [`Rope::Identity`] is all-zeros, so the rotation is the identity and
/// the FP32 golden can be plain attention with no RoPE to replicate; the
/// kernels still run their rotary path (cos=1, sin=0).
fn make_inv_freq(head_dim: usize, rope: Rope) -> Vec<f32> {
    let half = head_dim / 2;
    if rope == Rope::Identity {
        return vec![0.0; half];
    }
    (0..half)
        .map(|i| 1.0f32 / 10000f32.powf((2 * i) as f32 / head_dim as f32))
        .collect()
}

/// The synthetic context slot `slot` was prefilled with, F16-rounded as the
/// arena stores it: token-major `(ctx_len, n_kv_head, head_dim)`, flattened.
/// The unquantized truth a quantized arena approximates.
pub fn synthetic_context(
    sc: &Scenario,
    slot: usize,
    device: &Device,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let seed = 0x51A7_0000u64 ^ (slot as u64).wrapping_mul(0x9E37_79B9);
    let (_, kp, vp) = make_prefill_qkv(sc, sc.ctx_len, seed, DType::F32, device)?;
    let f16_rounded = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    Ok((f16_rounded(&kp)?, f16_rounded(&vp)?))
}

/// FP32 decode attention over a context, assuming identity RoPE (so only valid
/// against a [`Rope::Identity`] fixture). `context(slot)` supplies each slot's
/// context K/V: [`synthetic_context`] for the unquantized truth, or
/// [`Fixture::stored_context`] for exactly what the arena holds — the
/// reference a correct kernel matches to its own INT8 arithmetic whatever the
/// storage format, so a divergence from it is structural.
pub fn golden_decode(
    sc: &Scenario,
    device: &Device,
    context: impl Fn(usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<Tensor> {
    let (nq, nkv, hd) = (sc.n_q_head, sc.n_kv_head, sc.head_dim);
    let group = nq / nkv;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let to_f16_vec = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    // Decode-step Q/k_new/v_new (num_slots, n_head, hd), F16-rounded.
    let (q_d, k_d, v_d) = make_decode_qkv(sc, DType::F16, device)?;
    let qv = to_f16_vec(&q_d)?;
    let knv = to_f16_vec(&k_d)?;
    let vnv = to_f16_vec(&v_d)?;

    let mut out = vec![0f32; sc.num_slots * nq * hd];
    for slot in 0..sc.num_slots {
        let (kpv, vpv) = context(slot)?; // (ctx, nkv, hd)
        let ctx = sc.ctx_len;
        for h in 0..nq {
            let g = h / group;
            let qbase = slot * nq * hd + h * hd;
            // logits over ctx prefill tokens + 1 decode token
            let mut logits = vec![0f32; ctx + 1];
            for (t, lg) in logits.iter_mut().enumerate().take(ctx) {
                // token-major (ctx, nkv, hd): token t, kv-group g.
                let kbase = (t * nkv + g) * hd;
                let mut dot = 0f32;
                for d in 0..hd {
                    dot += qv[qbase + d] * kpv[kbase + d];
                }
                *lg = dot * scale;
            }
            let knbase = (slot * nkv + g) * hd;
            let mut dot = 0f32;
            for d in 0..hd {
                dot += qv[qbase + d] * knv[knbase + d];
            }
            logits[ctx] = dot * scale;
            // softmax
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for lg in logits.iter_mut() {
                *lg = (*lg - m).exp();
                sum += *lg;
            }
            let inv = 1.0f32 / sum;
            // weighted sum of V
            let obase = slot * nq * hd + h * hd;
            for d in 0..hd {
                let mut acc = 0f32;
                for (t, &w) in logits.iter().enumerate().take(ctx) {
                    acc += w * vpv[(t * nkv + g) * hd + d];
                }
                acc += logits[ctx] * vnv[knbase + d];
                out[obase + d] = acc * inv;
            }
        }
    }
    Tensor::from_vec(out, (sc.num_slots, nq, hd), device)
}

/// FP32 reference of the reading adapter's correction for one decode step
/// over each slot's `context`, as [`golden_decode`] takes the step: per slot
/// and query head the row's per-class sums ([`class_sums`]) and the class
/// core's correction of them. `(num_slots · n_q_head · head_dim)`, flattened.
pub fn golden_correction(
    sc: &Scenario,
    device: &Device,
    adapter: &HarnessAdapter,
    context: impl Fn(usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<Vec<f32>> {
    let (nq, nkv, hd) = (sc.n_q_head, sc.n_kv_head, sc.head_dim);
    let group = nq / nkv;
    let (q_d, k_d, v_d) = make_decode_qkv(sc, DType::F16, device)?;
    let (qv, knv, vnv) = (f16_rounded(&q_d)?, f16_rounded(&k_d)?, f16_rounded(&v_d)?);
    let mut out = Vec::with_capacity(sc.num_slots * nq * hd);
    for slot in 0..sc.num_slots {
        let (k_ctx, v_ctx) = context(slot)?;
        for h in 0..nq {
            let g = h / group;
            let q = &qv[(slot * nq + h) * hd..(slot * nq + h + 1) * hd];
            let kn = &knv[(slot * nkv + g) * hd..(slot * nkv + g + 1) * hd];
            let vn = &vnv[(slot * nkv + g) * hd..(slot * nkv + g + 1) * hd];
            let x = class_sums(
                q,
                &k_ctx,
                &v_ctx,
                kn,
                vn,
                &adapter.token_class[slot],
                nkv,
                g,
                hd,
            );
            out.extend(adapter.correction(g, &x, hd));
        }
    }
    Ok(out)
}

/// Seed of the fresh tokens [`Fixture::prefill_step`] prefills onto `slot` at
/// offset `off`.
fn fresh_seed(slot: usize, off: usize) -> u64 {
    0xF111_0000u64 ^ (slot as u64).wrapping_mul(0x9E37_79B9) ^ off as u64
}

/// FP32 reference for the first [`Fixture::prefill_step`] after a build:
/// causal attention of `n_tokens` fresh tokens per slot over the slot's
/// context (`context(slot)`, as for [`golden_decode`]) and the fresh tokens up
/// to and including their own. Identity RoPE (only valid against a
/// [`Rope::Identity`] fixture); the fresh Q/K/V F16-rounded, as the kernel's
/// inputs are. Shape `(num_slots · n_tokens, n_q_head, head_dim)`, slot-major.
pub fn golden_prefill(
    sc: &Scenario,
    n_tokens: usize,
    device: &Device,
    context: impl Fn(usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<Tensor> {
    let (nq, nkv, hd) = (sc.n_q_head, sc.n_kv_head, sc.head_dim);
    let group = nq / nkv;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let to_f16_vec = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    let ctx = sc.ctx_len;
    let mut out = vec![0f32; sc.num_slots * n_tokens * nq * hd];
    for slot in 0..sc.num_slots {
        let (kpv, vpv) = context(slot)?;
        let (qf, kf, vf) =
            make_prefill_qkv(sc, n_tokens, fresh_seed(slot, ctx), DType::F32, device)?;
        let (qfv, kfv, vfv) = (to_f16_vec(&qf)?, to_f16_vec(&kf)?, to_f16_vec(&vf)?);
        // Key/value row `t` of the causal sequence: the stored context, then
        // the fresh tokens. Token-major (tokens, nkv, hd).
        let k_row = |t: usize, g: usize| -> &[f32] {
            if t < ctx {
                &kpv[(t * nkv + g) * hd..][..hd]
            } else {
                &kfv[((t - ctx) * nkv + g) * hd..][..hd]
            }
        };
        let v_row = |t: usize, g: usize| -> &[f32] {
            if t < ctx {
                &vpv[(t * nkv + g) * hd..][..hd]
            } else {
                &vfv[((t - ctx) * nkv + g) * hd..][..hd]
            }
        };
        // One output row per (fresh token, query head), each independent: the
        // rows are computed in parallel, every row's arithmetic in order.
        let slot_out = &mut out[slot * n_tokens * nq * hd..(slot + 1) * n_tokens * nq * hd];
        slot_out
            .par_chunks_mut(hd)
            .enumerate()
            .for_each(|(row, o)| {
                let (i, h) = (row / nq, row % nq);
                let n_keys = ctx + i + 1;
                let g = h / group;
                let q = &qfv[(i * nq + h) * hd..][..hd];
                let mut logits: Vec<f32> = (0..n_keys)
                    .map(|t| q.iter().zip(k_row(t, g)).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for lg in logits.iter_mut() {
                    *lg = (*lg - m).exp();
                    sum += *lg;
                }
                let inv = 1.0f32 / sum;
                for (t, &w) in logits.iter().enumerate() {
                    for (o, &v) in o.iter_mut().zip(v_row(t, g)) {
                        *o += w * v;
                    }
                }
                for o in o.iter_mut() {
                    *o *= inv;
                }
            });
    }
    Tensor::from_vec(out, (sc.num_slots * n_tokens, nq, hd), device)
}

/// FP32 reference of the reading adapter's correction for the first
/// [`Fixture::prefill_step`] after a build, as [`golden_prefill`] takes the
/// step: per fresh token and query head, the row's softmax weights over the
/// context and the fresh tokens up to its own, times V, summed by token class
/// (the fresh tokens uncorrected) and normalised, and the class core's
/// correction of those sums. `(num_slots · n_tokens · n_q_head · head_dim)`,
/// flattened, slot-major.
pub fn golden_prefill_correction(
    sc: &Scenario,
    n_tokens: usize,
    device: &Device,
    adapter: &HarnessAdapter,
    context: impl Fn(usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<Vec<f32>> {
    let (nq, nkv, hd) = (sc.n_q_head, sc.n_kv_head, sc.head_dim);
    let group = nq / nkv;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let ctx = sc.ctx_len;
    let mut out = vec![0f32; sc.num_slots * n_tokens * nq * hd];
    for slot in 0..sc.num_slots {
        let (kpv, vpv) = context(slot)?;
        let (qf, kf, vf) =
            make_prefill_qkv(sc, n_tokens, fresh_seed(slot, ctx), DType::F32, device)?;
        let (qfv, kfv, vfv) = (f16_rounded(&qf)?, f16_rounded(&kf)?, f16_rounded(&vf)?);
        let classes = &adapter.token_class[slot];
        let row_of = |t: usize, g: usize, ctx_rows: &[f32], fresh: &[f32]| -> Vec<f32> {
            if t < ctx {
                ctx_rows[(t * nkv + g) * hd..][..hd].to_vec()
            } else {
                fresh[((t - ctx) * nkv + g) * hd..][..hd].to_vec()
            }
        };
        let slot_out = &mut out[slot * n_tokens * nq * hd..(slot + 1) * n_tokens * nq * hd];
        slot_out
            .par_chunks_mut(hd)
            .enumerate()
            .for_each(|(row, o)| {
                let (i, h) = (row / nq, row % nq);
                let n_keys = ctx + i + 1;
                let g = h / group;
                let q = &qfv[(i * nq + h) * hd..][..hd];
                let logits: Vec<f32> = (0..n_keys)
                    .map(|t| {
                        let k = row_of(t, g, &kpv, &kfv);
                        q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
                let inv = 1.0f32 / w.iter().sum::<f32>();
                let mut x = vec![vec![0f32; hd]; CLASSES + 1];
                for (t, &wt) in w.iter().enumerate() {
                    let class = if t < ctx { classes[t] } else { 0 };
                    for (xo, v) in x[class].iter_mut().zip(row_of(t, g, &vpv, &vfv)) {
                        *xo += wt * inv * v;
                    }
                }
                o.copy_from_slice(&adapter.correction(g, &x, hd));
            });
    }
    Ok(out)
}

/// Deterministic pseudo-random value in roughly [-0.5, 0.5].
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
    let v = (x as i64 as f32) / (i64::MAX as f32);
    v * 0.5
}

/// Synthetic prefill Q/K/V, shape `(n_tokens, n_head, head_dim)` in `dtype`.
/// The fixture asks for the compute dtype, which is what the prefill kernel
/// validates its operands against; the FP32 golden asks for F32 and rounds
/// itself. Q uses `n_q_head`, K/V use `n_kv_head`.
fn make_prefill_qkv(
    sc: &Scenario,
    n_tokens: usize,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut q = Vec::with_capacity(n_tokens * sc.n_q_head * sc.head_dim);
    let mut k = Vec::with_capacity(n_tokens * sc.n_kv_head * sc.head_dim);
    let mut v = Vec::with_capacity(n_tokens * sc.n_kv_head * sc.head_dim);
    for t in 0..n_tokens {
        for h in 0..sc.n_q_head {
            for d in 0..sc.head_dim {
                q.push(pseudo(t, h, d, seed ^ 0x111));
            }
        }
        for h in 0..sc.n_kv_head {
            for d in 0..sc.head_dim {
                k.push(pseudo(t, h, d, seed ^ 0x222));
                v.push(pseudo(t, h, d, seed ^ 0x333));
            }
        }
    }
    // Flat / ragged prefill layout: token-major (total_q, n_head, head_dim).
    // The vec was filled token-major (t, h, d), so it maps directly with no
    // transpose. `paged_prefill_batched` takes total_q = sum(q_lens) rows.
    // Built once per fixture, outside anything timed: the conversion is the
    // harness choosing its input type, not a cast on the kernel's path.
    let q = Tensor::from_vec(q, (n_tokens, sc.n_q_head, sc.head_dim), device)?.to_dtype(dtype)?;
    let k = Tensor::from_vec(k, (n_tokens, sc.n_kv_head, sc.head_dim), device)?.to_dtype(dtype)?;
    let v = Tensor::from_vec(v, (n_tokens, sc.n_kv_head, sc.head_dim), device)?.to_dtype(dtype)?;
    Ok((q, k, v))
}

/// Synthetic decode-step Q/k_new/v_new, shape `(num_slots, n_head, head_dim)`
/// in the compute dtype. Per-slot seeds keep the batch heterogeneous.
fn make_decode_qkv(
    sc: &Scenario,
    qkv_dt: DType,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut q = Vec::with_capacity(sc.num_slots * sc.n_q_head * sc.head_dim);
    let mut k = Vec::with_capacity(sc.num_slots * sc.n_kv_head * sc.head_dim);
    let mut v = Vec::with_capacity(sc.num_slots * sc.n_kv_head * sc.head_dim);
    for s in 0..sc.num_slots {
        let seed = 0xDEC0_0000u64 ^ (s as u64).wrapping_mul(0x1000_0001B3);
        for h in 0..sc.n_q_head {
            for d in 0..sc.head_dim {
                q.push(pseudo(s, h, d, seed ^ 0xA11));
            }
        }
        for h in 0..sc.n_kv_head {
            for d in 0..sc.head_dim {
                k.push(pseudo(s, h, d, seed ^ 0xB22));
                v.push(pseudo(s, h, d, seed ^ 0xC33));
            }
        }
    }
    let q = Tensor::from_vec(q, (sc.num_slots, sc.n_q_head, sc.head_dim), device)?
        .to_dtype(qkv_dt)?
        .contiguous()?;
    let k = Tensor::from_vec(k, (sc.num_slots, sc.n_kv_head, sc.head_dim), device)?
        .to_dtype(qkv_dt)?
        .contiguous()?;
    let v = Tensor::from_vec(v, (sc.num_slots, sc.n_kv_head, sc.head_dim), device)?
        .to_dtype(qkv_dt)?
        .contiguous()?;
    Ok((q, k, v))
}

/// Prefill `seq_len` tokens into a single slot's cache.
// Mirrors the kernel launch's own argument list.
#[allow(clippy::too_many_arguments)]
/// Prefill `n_tokens` rows of `q`/`k`/`v` onto `cache` at its current offset.
fn run_prefill(
    cache: &mut KvCache,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_tokens: usize,
    sc: &Scenario,
    rope: &RopeRungs,
    stager: &PinnedStager,
) -> Result<()> {
    let offset = cache.current_seq_len();
    let generation = stager.begin_generation();
    let mut caches_arr: [&mut KvCache; 1] = [cache];
    let _ = paged_prefill_batched(
        None,
        &mut caches_arr[..],
        &[offset],
        q,
        k,
        v,
        1,
        &[n_tokens],
        sc.n_q_head,
        sc.n_kv_head,
        sc.head_dim,
        None,
        rope,
        sc.rope_interleaved,
        &generation,
        // No shared position-map cache in this one-shot fixture prefill.
        &std::cell::RefCell::new(None),
        None,
        None,
    )?;
    caches_arr[0].set_current_seq_len(offset + n_tokens)?;
    Ok(())
}
