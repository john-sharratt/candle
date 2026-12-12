//! Running a group of input projections that share one operand, and splitting
//! the result without a copy per part.
//!
//! Several projections in a block are the same contraction against the same
//! activation, differing only in output width — a DeltaNet layer's `[Q|K|V]`,
//! `z`, `β` and `α`, or an attention block's `q`, `k` and `v`. A loader that can
//! row-concatenate their weights turns N GEMMs into one.
//!
//! # The split is the whole problem, and it has exactly one good answer
//!
//! A stacked weight's output is **token-major**: `[t, Σrows]`, with each token's
//! parts adjacent and every part row-strided down the buffer. The consumers all
//! index by their own width, so each part has to be made dense.
//!
//! Three ways to do that, and the arithmetic of the first two is why this module
//! looks the way it does:
//!
//! * **One `contiguous()` per part.** N allocations and N copy launches. Tried,
//!   measured: `dn:proj` came out flat (106.4 → 107.5 ms) because the copies ate
//!   the saved GEMM launches exactly, and attention lost outright
//!   (`prefill:qkv_proj` 22.1 → 25.6 ms).
//! * **Don't stack at all.** Separate GEMMs write separate wave-arena
//!   allocations, which a bump allocator already lays down adjacent and dense —
//!   zero copies, but N launches, and N narrower GEMMs.
//! * **Stack, then split with ONE ragged scatter.** `rows_scatter` takes a
//!   descriptor table of `{src, src row stride, dst, dst row stride, rows,
//!   words}` and runs every copy in a single launch (hot-path invariant 2b), and
//!   its `row_geometry` accepts any row stride so long as the channel stride is
//!   1 — which is exactly what a narrowed view of a stacked output is. The
//!   destination is **one** bump allocation the parts carve up.
//!
//! The third is what this does: **one GEMM launch, one copy launch, one
//! allocation**, against the unstacked path's N GEMMs and N allocations. The
//! bytes copied are unchanged from the per-part form — the win is launches and
//! allocations, which is what costs at decode, where the parts are a handful of
//! rows and the GEMM does almost no work.
//!
//! # Why a *list* of weights, not one
//!
//! Stacking is a byte append over the GGUF block layout, so it must happen
//! before `QMatMul::from_qtensor_with_mode` repacks to the lane-major KO twin
//! (`QTensor::concat_rows_cuda` refuses a KO input by name). A loader applying a
//! *per-tensor* narrowing schedule therefore cannot stack the tensors it narrows
//! differently: qwen35's streaming schedule narrows `attn_qkv` to `Q4_KO` and
//! leaves `attn_gate`, `ssm_beta` and `ssm_alpha` alone, and one stacked weight
//! takes one target. So the packing is the loader's decision, and this is the
//! one code path that serves either — not a fallback and not a feature flag. A
//! weight holding exactly one part hands it over untouched, so the unstacked
//! case pays nothing for the generality and issues no scatter at all.

use std::ops::Range;

use candle::quantized::cuda::DynamicActs;
use candle::{DType, Device, LiveTensor, Result};
use candle_nn::kv_cache::WaveGeneration;

use crate::models::latent_moe::scatter::{rows_scatter_inline, RowRun};
use crate::models::quantized_matmul::QMatMul;
use crate::models::wave_buffers::wave_empty;

/// Project `acts` through `weights` and split the result into parts of `widths`.
///
/// `weights` covers `widths` in order and each weight must end on a part
/// boundary — one weight per part (unstacked), one weight for all of them
/// (fully stacked), or any grouping between.
///
/// `acts` is the block input as its producer left it: an int8 operand is read
/// by every weight as it stands, so an unstacked group quantizes nothing.
pub fn project_grouped<'w>(
    acts: &DynamicActs<'w>,
    weights: &[QMatMul],
    widths: &[usize],
    out_dtype: DType,
    what: &str,
    wave: Option<&'w WaveGeneration>,
) -> Result<Vec<LiveTensor<'w>>> {
    if weights.is_empty() {
        candle::bail!("{what}: no projection weights");
    }
    let mut outs = Vec::with_capacity(weights.len());
    for w in weights {
        outs.push(w.forward_dynamic(acts.as_dynamic(), out_dtype)?);
    }
    split_group(outs, widths, what, wave)
}

/// The splitting half of [`project_grouped`], for callers that produce the
/// group's outputs themselves.
///
/// The attention block is one: its three projections share a **pre-quantized**
/// int8 activation, so they go through `forward_dynamic` rather than
/// `forward_live_as` and the outputs arrive already computed. The split is the
/// same either way, and there is one definition of it so the two cannot drift.
/// `wave` is the open layer phase, used only when the projection outputs carry
/// no ticket of their own to inherit — see the block allocation below.
pub fn split_group<'w>(
    outs: Vec<LiveTensor<'w>>,
    widths: &[usize],
    what: &str,
    wave: Option<&'w WaveGeneration>,
) -> Result<Vec<LiveTensor<'w>>> {
    if outs.is_empty() {
        candle::bail!("{what}: no projection outputs");
    }
    // **The output axis is the LAST one, not dimension 1.** These come back at
    // whatever rank their operand had — `[rows, out]` from a flat activation,
    // `[batch, seq, out]` from a batched one — so splitting on dimension 1 would
    // cut a batched projection along its *sequence*. Caught rather than assumed:
    // the width check below is what turned that into "the projection group is
    // 134 wide but its parts need 13312" instead of three tensors of plausible
    // shape holding the wrong rows.
    let axis = outs[0].rank() - 1;
    let mut have = 0usize;
    for (i, o) in outs.iter().enumerate() {
        if o.rank() - 1 != axis {
            candle::bail!(
                "{what}: output {i} is rank {} but output 0 is rank {} — a group's projections \
                 share an operand, so they cannot differ in rank",
                o.rank(),
                axis + 1
            );
        }
        have += o.dim(axis)?;
    }
    let want: usize = widths.iter().sum();
    if have != want {
        candle::bail!(
            "{what}: the projection group is {have} wide but its parts need {want} \
             ({widths:?}) — the stacked weight was built for a different geometry"
        );
    }

    // Fast path with nothing to scatter: every weight holds exactly one part, so
    // each output already *is* a part. This is the unstacked loader, and it must
    // not pay a launch for a copy that would be the identity.
    //
    // **Per-part widths are checked here, not just the total.** Returning `outs`
    // asserts that output `i` IS part `i`, which the sum above does not
    // establish: a group whose parts were stacked differently can match on count
    // and on total while every part is the wrong one. Nothing downstream would
    // notice — several groups in this tree carry same-width parts (β and α, for
    // one), so a swap type-checks, produces plausible shapes, and shows up only
    // as a wrong number much later.
    if outs.len() == widths.len() {
        for (i, (o, &w)) in outs.iter().zip(widths.iter()).enumerate() {
            let got = o.dim(axis)?;
            if got != w {
                candle::bail!(
                    "{what}: part {i} of the projection group is {got} wide but the geometry \
                     says {w} ({widths:?}) — the parts total correctly, so this is a group \
                     stacked in a different order rather than a different size"
                );
            }
        }
        return Ok(outs);
    }

    // The leading axes, flattened: `rows_scatter` walks rows, and a rank-3
    // `[b, s, W]` is `[b·s, W]` with row stride `W` — a view, not a copy,
    // because a contiguous output's leading strides are exactly that product.
    let lead: Vec<usize> = outs[0].dims()[..axis].to_vec();
    let rows: usize = lead.iter().product();
    let dev = outs[0].device().clone();
    if !matches!(dev, Device::Cuda(_)) {
        candle::bail!("{what}: a stacked projection group is CUDA-only");
    }

    // **ONE destination for every part, and nothing else allocated.**
    // `empty_beside` relays the source's wave ticket, so this is a pointer bump
    // in the arena the projections already live in — not a pool allocation, and
    // not a memset: the scatter writes every byte of it, which is exactly the
    // condition invariant 6 requires for `alloc_uninit`.
    //
    // **The operand does not always carry one.** A projection over a `Float`
    // activation is the activation cloned — `to_dynamic` allocates nothing in
    // that mode — so on a stack whose residual is pool-backed the whole group
    // arrives ticketless and this block, the widest thing the projection
    // allocates, fell to the pool with it. Rooting on the open phase instead is
    // the same arena the ticketed path would have chosen; `wave` is `None` off
    // CUDA and wherever no phase is open, which is the old behaviour exactly.
    let block = match (outs[0].wave_ticket(), wave) {
        (None, Some(_)) => wave_empty(rows * want, outs[0].dtype(), outs[0].device(), wave)?,
        _ => outs[0].empty_beside(rows * want, outs[0].dtype())?,
    };

    let mut runs = Vec::with_capacity(widths.len());
    let mut parts = Vec::with_capacity(widths.len());
    let mut oi = 0usize;
    let mut off = 0usize;
    let mut dst_off = 0usize;
    for (pi, &w) in widths.iter().enumerate() {
        let cur = &outs[oi];
        let cw = cur.dim(axis)?;
        if off + w > cw {
            candle::bail!(
                "{what}: part {pi} ({w} wide) straddles the end of weight {oi} ({cw} wide, \
                 {off} consumed) — a stacked weight must end on a part boundary, or the split \
                 would cut a projection in half"
            );
        }
        // Both sides are VIEWS. The source is the stacked output read where it
        // lies — a row stride wider than the part is what `row_geometry`
        // explicitly permits — and the destination is this part's slice of the
        // one block. No tensor is copied to build the run; `RowRun` holds `Arc`
        // handles, which is why it takes the wave lifetime.
        let src = cur.flatten_to(axis - 1)?.narrow(1, off, w)?;
        let dst = block.narrow(0, dst_off, rows * w)?.reshape((rows, w))?;
        runs.push(RowRun::new(src, &dst, 0));
        let mut shape = lead.clone();
        shape.push(w);
        parts.push(dst.reshape(shape)?);
        dst_off += rows * w;
        off += w;
        if off == cw {
            oi += 1;
            off = 0;
        }
    }

    // Every part in ONE launch, with the descriptor in kernel parameters rather
    // than staged — so this path opens no generation, takes no global stager
    // mutex, and puts nothing on the bus for the device to read back.
    rows_scatter_inline(&runs)?;
    Ok(parts)
}

/// The groups a loader can stack, given the parts' stored formats in order:
/// each maximal run of consecutive parts sharing one format.
///
/// Stacking appends stored blocks, so it joins only parts of one format — a
/// checkpoint quantized as a mix (Q4_K_M keeps `attn_v` at Q6_K beside a Q4_K
/// `attn_q`/`attn_k`, and a small `ssm_beta_alpha` at BF16 beside a Q6_K
/// `attn_qkv_gate`) stacks what it can and hands the rest over as their own
/// weights, each repacked from its own format. Converting a part to a common
/// format instead would replace the checkpoint's bytes with a second rounding
/// of them and, for a narrow part, a wider twin than it shipped.
pub fn same_format_runs<T: PartialEq>(formats: &[T]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for (i, f) in formats.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if formats[r.start] == *f => r.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gpu_test_lock::gpu_serial;
    use candle::quantized::cuda::to_dynamic;
    use candle::quantized::{GgmlDType, Int8Mode, QTensor};
    use candle::Tensor;

    #[test]
    fn same_format_runs_splits_at_every_change_of_format() {
        use GgmlDType::{BF16, Q4_K, Q6_K, Q8_0};
        assert_eq!(
            same_format_runs::<GgmlDType>(&[]),
            Vec::<Range<usize>>::new()
        );
        assert_eq!(same_format_runs(&[Q8_0, Q8_0, Q8_0, Q8_0]), vec![0..4]);
        // Qwen4-35B Q4_K_M: attention `[q, k, v]`, DeltaNet `[qkv_gate, beta_alpha]`.
        assert_eq!(same_format_runs(&[Q4_K, Q4_K, Q6_K]), vec![0..2, 2..3]);
        assert_eq!(same_format_runs(&[Q6_K, BF16]), vec![0..1, 1..2]);
        // A format that returns after a change starts a new run: only
        // neighbours stack, because the parts' order is the output's order.
        assert_eq!(
            same_format_runs(&[Q4_K, Q6_K, Q4_K, Q4_K]),
            vec![0..1, 1..2, 2..4]
        );
    }

    fn lcg(shape: &[usize], seed: u64, scale: f32, dev: &Device) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * scale
            })
            .collect();
        Tensor::from_vec(v, shape, dev).unwrap()
    }

    /// An unstacked group reading ONE shared q8a128 operand projects exactly what
    /// it projected when each weight quantized its own copy of the float — the
    /// same quantizer over the same float, so the same bytes and the same
    /// products. At the activation widths a layer hands over (F16, BF16, F32).
    #[test]
    fn a_shared_operand_projects_what_per_weight_quantizes_did() {
        let _gpu = gpu_serial();
        let Ok(dev) = Device::new_cuda(0) else { return };
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        let mode = Int8Mode::auto(&dev);
        assert!(mode.is_int8(), "this card must run the int8 path");
        let hidden = 512usize;
        let widths = [64usize, 32, 32];
        let weights: Vec<QMatMul> = widths
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let t = lcg(&[w, hidden], 80 + i as u64, 0.1, &dev);
                QMatMul::from_qtensor_with_mode(
                    QTensor::quantize(&t, GgmlDType::Q8_0).unwrap(),
                    mode,
                )
                .unwrap()
            })
            .collect();
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for rows in [1usize, 5, 40] {
                let x = lcg(&[rows, hidden], 90 + rows as u64, 2.0, &dev)
                    .to_dtype(dtype)
                    .unwrap();
                let float = DynamicActs::Float(x.clone());
                let shared = to_dynamic(&x, mode, cuda, weights[0].sum_scale()).unwrap();
                let want =
                    project_grouped(&float, &weights, &widths, DType::F32, "t", None).unwrap();
                let got =
                    project_grouped(&shared, &weights, &widths, DType::F32, "t", None).unwrap();
                for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                    let bits =
                        |t: &LiveTensor<'_>| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    assert_eq!(bits(g), bits(w), "{dtype:?} {rows} rows, part {i}");
                }
            }
        }
    }
}
