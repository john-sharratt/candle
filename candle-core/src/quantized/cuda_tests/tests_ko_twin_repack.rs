//! Repacking a weight into its KO twin on the load path.
//!
//! The repack writes into a destination inside the device reservation, so a
//! repack that fails part-way must not free the memory it was lent. The test
//! provokes a failure after the lease and checks that a recycling request still
//! sees the sentinel. The band size is asserted to be independent of tensor
//! size, which guards against a whole-tensor f32 buffer held for the life of the
//! process. Float sources are reconstructed on the CPU and matched across band
//! boundaries, with Q8_0 as the control.

use super::*;

/// A repack that fails part-way must not free the destination it was lent.
///
/// **The highest-consequence shape of bug this file can have.** `repack_ko_into` takes an
/// optional `dst`, and on the load path that is an address inside the device reservation — the
/// dense block. `dest_slice` wraps it with `upgrade_device_ptr`, which produces a `CudaSlice`
/// that *owns* its pointer, so anything that drops that slice calls `cuMemFreeAsync` on memory
/// the caller does not own. Every weight placed after it would then be sitting on ground the
/// pool believes is free.
///
/// For a long time that was safe by accident: there was no `?` between `dest_slice` and the
/// constructor, so the slice could not be dropped. Banding the repack added two fallible steps
/// inside that window, and nothing failed — because nothing exercised the window. This does.
///
/// The provocation is a source `dequantize_f32_into` refuses on the first band, which is
/// *after* `dest_slice` and before the destination is written. The
/// detector is recycling pressure — a freed block goes back to the CUDA pool, and a same-sized
/// request immediately afterwards is very likely to be handed it, so a lease that was wrongly
/// freed shows up as a clobbered sentinel rather than as a silent success.
#[test]
pub(super) fn a_failed_repack_does_not_free_its_leased_destination() -> Result<()> {
    use crate::cuda_backend::wave_provenance::LeaseOrigin;
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());
    let stream = dev.cuda_stream();
    let (nrows, ncols) = (2048usize, 2048usize);
    let shape = crate::Shape::from((nrows, ncols));

    // Stand-in for the dense block: memory this test owns, which the repack is lent and must
    // return untouched. Big enough that the allocator will recycle it on a matching request.
    let dst_len = crate::quantized::cuda::ko_repacked_bytes(&shape, GgmlDType::Q4_KO)?;
    let sentinel = vec![0xA5u8; dst_len];
    let mut lease = unsafe { dev.alloc::<u8>(dst_len)? };
    dev.memcpy_htod(&sentinel, &mut lease)?;
    let lease_ptr = {
        let (p, _g) = lease.device_ptr(&stream);
        p
    };

    // A source with a tileable shape, so it reaches the band loop, and no device dequant
    // kernel, so the loop's first dequantize refuses.
    //
    // **This was F16, and F16 stopped working as a provocation** when the float formats gained
    // a widening arm in `dequantize_f32_into` — they now repack like any block format, which
    // is the whole point of that change. `P2` is a pure arena-routing format with no matmul
    // path at all, so it is refused for a reason that will not be engineered away: a weight is
    // never a palette index.
    let w = crate::Tensor::zeros((nrows, ncols), crate::DType::F32, &device)?;
    let src = crate::quantized::QTensor::quantize(&w, GgmlDType::P2)?;
    let storage = match src.storage() {
        crate::quantized::QStorage::Cuda(s) => s,
        _ => panic!("expected CUDA storage"),
    };

    let err = storage
        .repack_ko_into(
            &shape,
            GgmlDType::Q4_KO,
            Some((lease_ptr, LeaseOrigin::Foreign)),
        )
        .expect_err("a P2 source has no QType and must not repack");
    let msg = err.to_string();
    assert!(
        msg.contains("has no device dequant kernel"),
        "expected the failure to come from the band loop's dequantize, got: {msg}"
    );

    // Recycling pressure. If the lease was freed, this request is the one that takes it.
    let clobber = vec![0x5Au8; dst_len];
    let mut probe = unsafe { dev.alloc::<u8>(dst_len)? };
    dev.memcpy_htod(&clobber, &mut probe)?;
    dev.synchronize()?;

    let back: Vec<u8> = dev
        .memcpy_dtov(&lease.slice(..))
        .map_err(crate::Error::wrap)?;
    assert_eq!(
        back, sentinel,
        "the failed repack freed the destination it was lent — on the load path that address \
         is inside the device reservation, and the pool has just handed it to someone else"
    );
    Ok(())
}

/// **The band is bounded whatever the tensor — asserted without a device.**
///
/// The history this protects: `repack_ko` is dequantize-then-requantize composed through an
/// f32 buffer, and that buffer used to be the whole tensor — 4,850 MiB for the 27B's
/// `[248320, 5120]` head. Not merely large but *permanent*: `dense_span` sized the span's
/// `cuMemAddressReserve` smaller by exactly that figure, and a reservation cannot grow, so a
/// buffer alive for one tensor during load cost a third of the card until the process exited.
/// Repacking a row band at a time caps the intermediate at `REPACK_BAND_BYTES` whatever the
/// tensor's size.
///
/// `candle-core/tests/vram_bounds.rs` measures that end to end, through free VRAM. This one
/// computes the same number the allocation uses, so it needs no device and no quiet card —
/// it runs anywhere, every time, which is what makes it the primary guard rather than the
/// backstop.
///
/// The regression it would catch is the one that motivated the banding: a
/// whole-tensor f32, which at 8192×8192 is 256 MiB and grows with the model.
#[test]
pub(super) fn ko_repack_band_is_bounded_regardless_of_tensor_size() {
    use crate::quantized::cuda::{repack_band_bytes, REPACK_BAND_BYTES};
    // Square, tall-thin and short-wide, across three orders of magnitude.
    for (nrows, ncols) in [
        (8192usize, 8192usize),
        (65536, 8192),
        (1024, 1024),
        (8, 32768),
        (131072, 256),
    ] {
        let band = repack_band_bytes(nrows, ncols);
        let whole = nrows * ncols * std::mem::size_of::<f32>();
        assert!(
            band <= REPACK_BAND_BYTES.max(ncols * 8 * std::mem::size_of::<f32>()),
            "{nrows}x{ncols}: band {band} B exceeds the {REPACK_BAND_BYTES} B bound \
             (one row-group is the floor, for a tensor too wide to fit even that)"
        );
        assert!(
            band <= whole,
            "{nrows}x{ncols}: a band may never exceed the whole tensor it is banding"
        );
    }
    // And it does NOT grow with row count: the whole point of banding.
    assert_eq!(
        repack_band_bytes(8192, 8192),
        repack_band_bytes(65536, 8192),
        "the band must not scale with rows — that is what makes it a band"
    );
}

// The three repack-band tests that used to sit here now live in
// `candle-core/tests/vram_bounds.rs`. They bracket an operation with
// `get_vram_info`, which reports free memory for the whole card, so every
// allocation the other tests in this binary made inside that window landed in
// the delta — 1,226 MiB measured against a 258 MiB entitlement, failing at
// random while the same three passed under `--test-threads=1`. An integration
// test is its own process, which is the only place that measurement means
// anything.

/// **The host-banded read must match the device one for every source it accepts**, not just
/// the float ones that motivated it.
///
/// The loader routes *every* repackable projection through `repack_ko_from_host` when it has
/// the mapping, so a bug that only shows on block-quantized sources is a bug in most of the
/// model — and the first version of this file tested BF16 alone, which is how a whole
/// checkpoint's worth of weights went unchecked.
#[test]
pub(super) fn a_host_banded_repack_matches_the_device_one_for_quantized_sources_too() -> Result<()>
{
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());

    // Shapes and formats a real checkpoint actually carries, including a non-square
    // projection and a source whose blocks are 256 wide.
    for (nrows, ncols, dtype, ko) in [
        (4096usize, 4096usize, GgmlDType::Q6_K, GgmlDType::Q6_KO),
        (12288, 4096, GgmlDType::Q6_K, GgmlDType::Q6_KO),
        (4096, 12288, GgmlDType::Q4_K, GgmlDType::Q5_KO),
        (2048, 4096, GgmlDType::Q8_0, GgmlDType::Q8_KO),
    ] {
        let n = nrows * ncols;
        let w: Vec<f32> = (0..n)
            .map(|i| ((i % 313) as f32 - 156.0) * 0.00390625)
            .collect();
        let w_t = crate::Tensor::from_vec(w, (nrows, ncols), &device)?;
        let src = crate::quantized::QTensor::quantize(&w_t, dtype)?;
        let shape = src.shape().clone();
        let host: Vec<u8> = src.data()?.to_vec();

        let want = {
            let storage = match src.storage() {
                crate::quantized::QStorage::Cuda(s) => s,
                _ => panic!("expected CUDA storage"),
            };
            storage.repack_ko(&shape, ko)?.data()?
        };
        let got: Vec<u8> =
            crate::quantized::cuda::repack_ko_from_host(&dev, &host, &shape, dtype, ko, None)?
                .data()?;

        assert_eq!(
            got.len(),
            want.len(),
            "{dtype:?} [{nrows}, {ncols}] → {ko:?}: twin length differs"
        );
        assert_eq!(
            got, want,
            "{dtype:?} [{nrows}, {ncols}] → {ko:?}: the host-banded read produced different \
             bytes from the device one. Every projection in a mapped load takes this path."
        );
    }
    Ok(())
}

/// **A float source's KO twin must hold the source's numbers, not merely agree with itself.**
///
/// Every other test around this path compares the host-banded read against the device one. That
/// catches a *disagreement* and is blind to the case where both routes are wrong together —
/// which is the case that matters here, because they share `dequantize_f32_into` and the float
/// arms of it are the newest code in the file.
///
/// So this one is semantic: quantize to a KO twin, pull the bytes back, and reconstruct them
/// with `ko_quant::dequant_ko` — a CPU reference implementation that shares nothing with the
/// CUDA path. If the widen reads at the wrong stride, swaps the halves of a bf16 word, or
/// widens the wrong element count, the reconstruction is wrong and no amount of host/device
/// agreement hides it.
///
/// `Q8_0` is here as the control. It is what the reference checkpoint carries for `ssm_out`
/// and is known-good in production, so a failure on the float rows *with* `Q8_0` passing is a
/// float-widen bug, and a failure on all four is a bug in the repack proper.
///
/// # Why this path is worth its own test
///
/// A float weight had no KO twin at all until recently: `to_ko` bailed, and the loader left
/// float projections on the FP path (see `quantized_qwen35.rs`, which records that being the
/// prime suspect behind the 0.8B's KV factors sitting ~3× tighter than its siblings'). Giving
/// floats a twin routed a whole class of weight through the int8 kernels for the first time,
/// and the checkpoints that carry them — third-party conversions with BF16 `ssm_*` tensors
/// where the reference has `F32`/`Q8_0` — are exactly the ones that generate word salad.
#[test]
pub(super) fn a_float_sources_ko_twin_reconstructs_its_source_values() -> Result<()> {
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());

    // A DeltaNet output projection's proportions, small enough to reconstruct on the CPU.
    let (nrows, ncols) = (512usize, 1024usize);
    let n = nrows * ncols;
    // Deliberately not symmetric about zero and not a round power of two: an affine twin with
    // a sign error or a dropped `min` still reconstructs symmetric data passably.
    let w: Vec<f32> = (0..n)
        .map(|i| ((i % 397) as f32 - 120.0) * 0.011_718_75)
        .collect();
    let w_t = crate::Tensor::from_vec(w.clone(), (nrows, ncols), &device)?;

    for dtype in [
        GgmlDType::Q8_0,
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::BF16,
    ] {
        let cast = match dtype {
            GgmlDType::F16 => w_t.to_dtype(crate::DType::F16)?,
            GgmlDType::BF16 => w_t.to_dtype(crate::DType::BF16)?,
            _ => w_t.clone(),
        };
        let src = crate::quantized::QTensor::quantize(&cast, dtype)?;
        assert_eq!(
            src.dtype(),
            dtype,
            "{dtype:?}: source did not keep its format"
        );
        let shape = src.shape().clone();
        let host: Vec<u8> = src.data()?.to_vec();

        // **Both routes, because the loader picks between them on a condition unrelated to
        // correctness.** `host_banded` takes the mapping when there is one; `QMatMul::build`
        // repacks the device tensor when there is not. A weight is equally live either way, so
        // a float bug in one of them is a float bug in half the loads — and testing only the
        // host route is how this test first passed while the model still generated garbage.
        let device_twin = {
            let storage = match src.storage() {
                crate::quantized::QStorage::Cuda(s) => s,
                _ => panic!("expected CUDA storage"),
            };
            storage.repack_ko(&shape, GgmlDType::Q8_KO)?.data()?
        };
        let host_twin: Vec<u8> = crate::quantized::cuda::repack_ko_from_host(
            &dev,
            &host,
            &shape,
            dtype,
            GgmlDType::Q8_KO,
            None,
        )?
        .data()?;

        // The source's own loss plus Q8's. BF16 keeps 8 mantissa bits, so it dominates its row;
        // the others are bounded by the Q8 grid over this data's range.
        let tol = match dtype {
            GgmlDType::BF16 => 0.12,
            GgmlDType::F16 => 0.05,
            _ => 0.05,
        };
        for (route, bytes) in [("host-banded", &host_twin), ("device", &device_twin)] {
            let back =
                crate::quantized::ko_quant::dequant_ko(bytes, nrows, ncols, GgmlDType::Q8_KO);
            assert_eq!(
                back.len(),
                n,
                "{dtype:?} via {route}: reconstruction has the wrong length"
            );

            let mut worst = 0f32;
            let mut worst_at = 0usize;
            for (i, (g, s)) in back.iter().zip(w.iter()).enumerate() {
                let d = (g - s).abs();
                if d > worst {
                    worst = d;
                    worst_at = i;
                }
            }
            assert!(
                worst <= tol,
                "{dtype:?} → Q8_KO via {route}: reconstruction is wrong. Worst element \
                 {worst_at}: twin says {}, source says {} (off by {worst}, tolerance {tol}). \
                 The twin does not hold this weight's numbers, so every matmul against it is \
                 wrong.",
                back[worst_at],
                w[worst_at]
            );
        }

        assert_eq!(
            host_twin, device_twin,
            "{dtype:?} → Q8_KO: the two routes produced different bytes, so which one a load \
             happens to take changes the weights"
        );
    }
    Ok(())
}

/// The widening arm itself, in isolation and against every float format.
///
/// `dequantize_f32_into` is what makes a float source readable by the banded repack, and it is
/// a *cast* where the quantized arms are dequant kernels — F32 is not even that, it is a copy.
/// Three different routines behind one signature is three chances to widen the wrong number of
/// elements or read at the wrong stride, and the band loop hides an off-by-one inside the
/// second band where a single-band test would never look. So the tensor is deliberately larger
/// than one band.
#[test]
pub(super) fn the_float_widen_matches_its_source_across_band_boundaries() -> Result<()> {
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());
    // 24 MiB of f32 — several bands at 48 MiB per band's worth of f32? No: bands are sized in
    // f32 bytes, so 32 M elements is 128 MiB of f32 and crosses the boundary twice.
    let n = 32 * 1024 * 1024usize;
    let (nrows, ncols) = (n / 4096, 4096);
    let w: Vec<f32> = (0..n)
        .map(|i| ((i % 509) as f32 - 254.0) * 0.0078125)
        .collect();
    let w_t = crate::Tensor::from_vec(w.clone(), (nrows, ncols), &device)?;

    for dtype in [GgmlDType::F32, GgmlDType::F16, GgmlDType::BF16] {
        let cast = match dtype {
            GgmlDType::F16 => w_t.to_dtype(crate::DType::F16)?,
            GgmlDType::BF16 => w_t.to_dtype(crate::DType::BF16)?,
            _ => w_t.clone(),
        };
        let q = crate::quantized::QTensor::quantize(&cast, dtype)?;
        assert_eq!(q.dtype(), dtype);
        let back = q.dequantize(&device)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(back.len(), n, "{dtype:?} widened the wrong element count");

        // The tolerance is the format's own, not the kernel's: F32 is exact, F16 and BF16 lose
        // mantissa bits at conversion and nothing downstream can recover them. A single
        // tolerance for all three would either fail F32's exactness or hide a BF16 bug.
        let tol = match dtype {
            GgmlDType::F32 => 0.0,
            GgmlDType::F16 => 1e-3,
            _ => 1e-2,
        };
        for (i, (g, s)) in back.iter().zip(w.iter()).enumerate() {
            assert!(
                (g - s).abs() <= tol,
                "{dtype:?} element {i}: widened {g}, source {s}"
            );
        }
    }
    Ok(())
}

/// Every affine KO twin has a fused-QKV format code, and every code is in the kernel's range.
///
/// **The failure mode here is silence, which is why it needs its own test.** `ko_fmt_code`
/// turns a dtype into the `fmt` index the segmented kernel switches on, and that switch's
/// `default` arm cannot fault — it falls through, leaving that segment's output columns
/// unwritten. A caller sees a completed launch and plausible numbers for the other two
/// segments. So an unmapped dtype must be refused in Rust, before a code is ever produced, and
/// a mapped one must land inside `QKV_FMT_COUNT`.
///
/// `MXFP4_KO` is the one KO format deliberately without a code: it is not affine, its per-sub
/// scale fold is a different kernel, and the fused-QKV path never carries it.
#[test]
pub(super) fn every_affine_ko_twin_has_a_qkv_format_code() -> Result<()> {
    // Must equal `QKV_FMT_COUNT` in `candle-kernels/src/quantized/impl/qkv_segmented_f32.cu`,
    // which bounds both the `kuni` dispatch table and the launcher's range check.
    const QKV_FMT_COUNT: i32 = 6;

    let mut codes = Vec::new();
    for &dtype in crate::quantized::ko_quant::ALL_KO_DTYPES {
        let got = super::super::ko_fmt_code(dtype);
        if dtype == GgmlDType::MXFP4_KO {
            assert!(
                got.is_err(),
                "MXFP4_KO is not affine and the fused-QKV path does not carry it"
            );
            continue;
        }
        let code = got.map_err(|e| {
            crate::Error::Msg(format!(
                "{dtype:?} has no fused-QKV format code, so a q/k/v projection at that width \
                 fails the whole model: {e}"
            ))
        })?;
        assert!(
            (0..QKV_FMT_COUNT).contains(&code),
            "{dtype:?} maps to fmt {code}, outside the kernel's 0..{QKV_FMT_COUNT} switch — \
             the default arm leaves that segment's columns unwritten"
        );
        codes.push(code);
    }

    // Distinct codes: two dtypes sharing one index is a segment silently multiplied by another
    // format's weights, which produces plausible numbers rather than an error.
    let n = codes.len();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(
        n,
        codes.len(),
        "two KO dtypes share a fused-QKV format code"
    );

    // A non-KO dtype must be refused rather than coerced onto some default index.
    for d in [GgmlDType::Q4_K, GgmlDType::Q8_0, GgmlDType::F16] {
        assert!(
            super::super::ko_fmt_code(d).is_err(),
            "{d:?} is not a KO twin and must not receive a format code"
        );
    }
    Ok(())
}

/// Every KO twin loads from GGUF bytes, and the loaded tensor is byte-identical to what was
/// written.
///
/// **The gap this closes was a hard refusal, not a slow path.** `qtensor_from_ggml`'s KO arm
/// listed the formats by name and its fallback is `bail!`, so a prepared GGUF carrying a format
/// missing from that list could not be opened at all — and `Q2_KO` was missing from the day it
/// was added, because nothing here swept the set. Listing the dtypes in a test is no better
/// than listing them in the loader unless the list is derived, so this sweeps every `is_ko()`
/// dtype and skips only what it cannot synthesise.
///
/// The byte comparison matters as much as the acceptance: this path is the one that must copy
/// straight to VRAM with **no** `MATRIX_ROW_PADDING` and no reinterpret, so a tensor that
/// loaded but grew a padding tail would still be wrong for the KO matmul, which reads chunks.
#[test]
pub(super) fn every_ko_twin_loads_from_ggml_bytes() -> Result<()> {
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());
    let (nrows, ncols) = (64usize, 256usize);
    let w: Vec<f32> = (0..nrows * ncols)
        .map(|i| ((i % 251) as f32 - 125.0) * 0.004)
        .collect();

    let mut covered = 0usize;
    for &dtype in crate::quantized::ko_quant::ALL_KO_DTYPES {
        // MXFP4_KO is not affine — `quantize_ko` cannot produce it, and its GGUF form comes
        // from `mxfp4_native_to_ko_gpu_chunk` over native MXFP4 blocks instead.
        let bytes = if dtype == GgmlDType::MXFP4_KO {
            crate::quantized::ko_quant::mxfp4_ko_to_gpu_chunk(
                &crate::quantized::ko_quant::quantize_mxfp4_ko(&w, nrows, ncols),
                nrows,
                ncols,
            )
        } else {
            crate::quantized::ko_quant::quantize_ko(&w, nrows, ncols, dtype)
        };

        // What the GGUF header would compute for this tensor must equal the bytes we hold, or
        // the loader slices the wrong length out of the file.
        let expect = nrows * ncols / dtype.block_size() * dtype.type_size();
        assert_eq!(
            bytes.len(),
            expect,
            "{dtype:?}: type_size accounting disagrees with the emitted chunk"
        );

        let qt = crate::quantized::ggml_file::qtensor_from_ggml(
            dtype,
            &bytes,
            vec![nrows, ncols],
            &device,
        )
        .map_err(|e| crate::Error::Msg(format!("{dtype:?} failed to load from GGUF bytes: {e}")))?;
        assert_eq!(qt.dtype(), dtype, "{dtype:?} loaded as another dtype");
        assert_eq!(
            qt.storage_size_in_bytes(),
            bytes.len(),
            "{dtype:?}: the KO load path must not pad — the matmul reads whole chunks"
        );
        let back = qt.data()?;
        assert_eq!(
            &back[..],
            &bytes[..],
            "{dtype:?} round trip is not byte-exact"
        );
        covered += 1;
    }
    assert_eq!(
        covered,
        crate::quantized::ko_quant::ALL_KO_DTYPES.len(),
        "every KO dtype must be exercised"
    );
    Ok(())
}

/// **An IQ4_NL weight repacks to its 4-bit KO twin, and the twin holds the codebook's numbers.**
///
/// IQ4_NL is the one block source with no `QType` slot and no GEMX kernel — it is widened by its
/// own standalone dequant (`run_dequantize_iq4nl`, kept off the locked QTYPE tables like MXFP4),
/// the same arrangement that lets the gather-fed PLE table coexist with a matmul-weight IQ4_NL.
/// This proves the whole repack path end to end, three ways that each fail differently:
///
/// 1. **Bit-exact against an independent f32 reference.** The repack's only lossy step is the
///    shared `quantize_ko`. So if the device IQ4_NL widen reproduces exactly what the CPU codec
///    (`BlockIq4Nl::to_float`) produces, then feeding those same f32 to `quantize_ko` as a plain
///    F32 source must yield byte-identical twin bytes. Any stride slip, swapped nibble half, or
///    wrong codebook entry in the device kernel breaks this equality — and it shares nothing with
///    the CPU codec but the codebook values themselves.
/// 2. **Host-banded == device route**, as every other source in this file is held to: the loader
///    picks between them on a condition unrelated to correctness.
/// 3. **Semantic reconstruction** via `dequant_ko`, a CPU reference that shares no code with the
///    CUDA repack, so a twin that passed (1) and (2) by a shared bug still has to hold the
///    source's actual magnitudes.
#[test]
pub(super) fn an_iq4_nl_weight_repacks_to_its_4bit_twin() -> Result<()> {
    use crate::quantized::k_quants::{BlockIq4Nl, GgmlType};
    use crate::quantized::{QStorage, QTensor};
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());

    // IQ4_NL's Performance twin is the same-width Q4_KO (the Q4_0/Q4_1/Q4_K row).
    assert_eq!(
        GgmlDType::Iq4Nl.to_ko(Int8Mode::Performance)?,
        GgmlDType::Q4_KO
    );
    assert!(crate::quantized::cuda::repackable_to_ko(GgmlDType::Iq4Nl));

    for (nrows, ncols) in [(256usize, 512usize), (512, 1024), (1024, 256)] {
        let n = nrows * ncols;
        // Not symmetric about zero and not a round power of two, so an affine twin that dropped
        // its `min` or flipped a sign still would not reconstruct this passably.
        let w: Vec<f32> = (0..n)
            .map(|i| ((i % 397) as f32 - 120.0) * 0.011_718_75)
            .collect();
        let w_t = crate::Tensor::from_vec(w, (nrows, ncols), &device)?;
        let iq4 = QTensor::quantize(&w_t, GgmlDType::Iq4Nl)?;
        assert_eq!(iq4.dtype(), GgmlDType::Iq4Nl, "source did not keep IQ4_NL");
        let shape = iq4.shape().clone();
        let iq4_host: Vec<u8> = iq4.data()?.to_vec();

        // Independent CPU reference: the exact f32 the device widen must reproduce.
        let nblocks = n / GgmlDType::Iq4Nl.block_size();
        let blocks =
            unsafe { std::slice::from_raw_parts(iq4_host.as_ptr() as *const BlockIq4Nl, nblocks) };
        let mut ref_f32 = vec![0f32; n];
        BlockIq4Nl::to_float(blocks, &mut ref_f32);
        let ref_t = crate::Tensor::from_vec(ref_f32.clone(), (nrows, ncols), &device)?;
        let ref_src = QTensor::quantize(&ref_t, GgmlDType::F32)?;

        let ko = GgmlDType::Q4_KO;
        let twin_from_iq4 = {
            let s = match iq4.storage() {
                QStorage::Cuda(s) => s,
                _ => panic!("expected CUDA storage"),
            };
            s.repack_ko(&shape, ko)?.data()?
        };
        let twin_from_f32 = {
            let s = match ref_src.storage() {
                QStorage::Cuda(s) => s,
                _ => panic!("expected CUDA storage"),
            };
            s.repack_ko(&shape, ko)?.data()?
        };
        let twin_host = crate::quantized::cuda::repack_ko_from_host(
            &dev,
            &iq4_host,
            &shape,
            GgmlDType::Iq4Nl,
            ko,
            None,
        )?
        .data()?;

        // (1) The device IQ4_NL widen reproduces the CPU codec exactly, so its twin equals the
        //     F32-source twin of those same values — bit for bit, through the shared quantize_ko.
        assert_eq!(
            twin_from_iq4, twin_from_f32,
            "[{nrows}, {ncols}]: the IQ4_NL device widen does not match BlockIq4Nl::to_float — \
             its KO twin differs from the twin of the identical dequantized f32 values"
        );
        // (2) Both routes agree.
        assert_eq!(
            twin_from_iq4, twin_host,
            "[{nrows}, {ncols}]: the host-banded IQ4_NL repack produced different bytes from the \
             device one"
        );

        // (3) Semantic reconstruction holds the codebook's numbers. This is the weakest of the
        //     three — check (1) is the real correctness guard, because a swapped nibble half or a
        //     wrong codebook entry changes the widened f32 and so fails the bit-exact equality
        //     against the independent F32-source twin long before it shows here. The point of (3)
        //     is only that the magnitudes are sane. Q4_KO is a **4-bit per-128 affine** grid, so
        //     the tolerance is one grid step over this data's range (`maxabs·2/15`, with margin),
        //     not the Q8_KO float test's 0.05.
        let back = crate::quantized::ko_quant::dequant_ko(&twin_from_iq4, nrows, ncols, ko);
        assert_eq!(back.len(), n);
        let maxabs = ref_f32.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let tol = (maxabs * 2.0 / 15.0) * 1.5;
        let mut worst = 0f32;
        let mut worst_at = 0usize;
        for (i, (g, s)) in back.iter().zip(ref_f32.iter()).enumerate() {
            let d = (g - s).abs();
            if d > worst {
                worst = d;
                worst_at = i;
            }
        }
        assert!(
            worst <= tol,
            "[{nrows}, {ncols}] → Q4_KO: reconstruction off by {worst} at {worst_at} (tol {tol}) \
             (twin {}, source {ref})",
            back[worst_at],
            ref = ref_f32[worst_at],
        );
    }
    Ok(())
}

/// **The IQ4_NL repack is no slower than the same repack from a Q4_K source — perf must not
/// regress from adding the format.** Both repack the same shape to the same `Q4_KO` twin, so the
/// only difference is the per-band widen: the standalone IQ4_NL codebook kernel against the
/// QTYPE-indexed Q4_K block kernel. A warmed median over many repacks, with a generous relative
/// ceiling, keeps the guard from being flaky on a shared card while still catching a widen that
/// is, say, launched per element or reads with a device-wide sync.
#[test]
pub(super) fn the_iq4_nl_repack_is_within_noise_of_a_q4_k_repack() -> Result<()> {
    use crate::quantized::{QStorage, QTensor};
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());
    let (nrows, ncols) = (4096usize, 4096usize);
    let n = nrows * ncols;
    let w: Vec<f32> = (0..n)
        .map(|i| ((i % 397) as f32 - 120.0) * 0.011_718_75)
        .collect();
    let w_t = crate::Tensor::from_vec(w, (nrows, ncols), &device)?;
    let iq4 = QTensor::quantize(&w_t, GgmlDType::Iq4Nl)?;
    let q4k = QTensor::quantize(&w_t, GgmlDType::Q4_K)?;
    let shape = iq4.shape().clone();
    let ko = GgmlDType::Q4_KO;

    let median = |qt: &QTensor| -> Result<f64> {
        let s = match qt.storage() {
            QStorage::Cuda(s) => s,
            _ => panic!("expected CUDA storage"),
        };
        // Warm up: first repack pays the scratch allocation and any JIT.
        for _ in 0..5 {
            let _ = s.repack_ko(&shape, ko)?;
        }
        dev.synchronize()?;
        let mut us = Vec::new();
        for _ in 0..40 {
            let t = Instant::now();
            let twin = s.repack_ko(&shape, ko)?;
            let _ = twin.data()?; // force the stream to finish this repack
            us.push(t.elapsed().as_secs_f64() * 1e6);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(us[us.len() / 2])
    };

    let m_iq4 = median(&iq4)?;
    let m_q4k = median(&q4k)?;
    println!("repack median: IQ4_NL {m_iq4:.1} us, Q4_K {m_q4k:.1} us");
    assert!(
        m_iq4 <= m_q4k * 2.0 + 300.0,
        "IQ4_NL repack ({m_iq4:.1} us) is far slower than Q4_K ({m_q4k:.1} us) to the same \
         Q4_KO twin — the standalone widen has regressed the load path"
    );
    Ok(())
}

/// Repro guard for the offline-KO GGUF load path: a Q8_KO weight built from CPU
/// `quantize_ko` bytes uploaded via `load_repacked` (what `qtensor_from_ggml` now does for a
/// pre-KO GGUF) must forward-via-int8 identically to the same weight repacked on-GPU by
/// `repack_for_optimization` (the Cat2 at-load path). Both feed the SAME Q8_0-dequantized f32,
/// so any divergence (or crash) isolates the offline-load path from the engine.
#[test]
pub(super) fn ko_offline_load_forward_matches_gpu_repack() -> Result<()> {
    use crate::quantized::ko_quant::quantize_ko;
    use crate::quantized::{QMatMul, QTensor};
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());
    let (nrows, ncols, m) = (256usize, 512usize, 32usize); // out, in, batch
    let mut rng = rand::rng();
    let wf32: Vec<f32> = (0..nrows * ncols)
        .map(|_| rng.random_range(-0.1f32..0.1))
        .collect();
    let act: Vec<f32> = (0..m * ncols)
        .map(|_| rng.random_range(-1.0f32..1.0))
        .collect();
    let w_t = crate::Tensor::from_vec(wf32, (nrows, ncols), &device)?;
    let act_t = crate::Tensor::from_vec(act, (m, ncols), &device)?;

    // Path A (known-good, Cat2): Q8_0 → GPU repack_for_optimization → forward_via_int8.
    let q8 = QMatMul::from_qtensor(QTensor::quantize(&w_t, GgmlDType::Q8_0)?)?;
    let opt_a = q8.repack_for_optimization(Int8Mode::Performance)?;
    let y_a: Vec<f32> = opt_a
        .forward_via_int8(&act_t, Int8Mode::Performance, act_t.dtype(), SumScale::Raw)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    // Path B (offline emulation): dequant the SAME Q8_0 → CPU quantize_ko → load_repacked → wrap.
    let w_q8_deq = QTensor::quantize(&w_t, GgmlDType::Q8_0)?.dequantize(&device)?;
    let w_q8_vec = w_q8_deq.flatten_all()?.to_vec1::<f32>()?;
    let ko_bytes = quantize_ko(&w_q8_vec, nrows, ncols, GgmlDType::Q8_KO);
    let storage_b = crate::quantized::cuda::load_repacked(&dev, &ko_bytes, GgmlDType::Q8_KO)?;
    let qt_b = QTensor::new(storage_b, vec![nrows, ncols])?;
    let mm_b = QMatMul::from_qtensor(qt_b)?;
    let y_b: Vec<f32> = mm_b
        .forward_via_int8(&act_t, Int8Mode::Performance, act_t.dtype(), SumScale::Raw)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let rel = rel_l2(&y_a, &y_b);
    println!("offline-KO-load vs GPU-repack rel_l2 = {rel:.3e}");
    assert!(
        rel < 1e-3,
        "offline-KO-load path diverged from GPU repack: rel_l2={rel}"
    );
    Ok(())
}

/// **An IQ4_NL projection forwards through `forward_via_int8` — the real engine entry point.**
///
/// Everything else in this file stops at the repacked *bytes*. This drives the whole load-time
/// path a checkpoint actually takes for an IQ4_NL matmul weight: `QMatMul::from_qtensor` keeps
/// it quantized (IQ4_NL is not a float, so it is not dequantized at build like F32/F16/BF16),
/// `repack_for_optimization(Performance)` widens it through `run_dequantize_iq4nl` and
/// requantizes to its `Q4_KO` twin, and `forward_via_int8` runs the q8a128 int8 kernel over
/// that twin. Two checks that each fail differently:
///
/// 1. **Byte-for-byte against a known-good twin, end to end through the forward.** Path B builds
///    the `Q4_KO` twin a second, independent way — CPU `quantize_ko` of the same dequantized
///    values, uploaded via `load_repacked`, which is the offline-GGUF path proven by
///    `ko_offline_load_forward_matches_gpu_repack`. If the engine's GPU widen+requant of the
///    IQ4_NL source produces a different twin, or routes IQ4_NL anywhere but the int8 kernel,
///    the two forwards diverge. This is the tight guard: `rel_l2 < 1e-3`, same input → same
///    kernel → same output.
/// 2. **Absolute sanity against an f32 reference matmul.** Both twins could be wrong together if
///    `quantize_ko` itself were broken, so this compares the int8 forward to a plain float
///    matmul of the IQ4_NL-dequantized weight. `Q4_KO` is a 4-bit per-128 affine grid and the
///    activations are quantized to int8, so the ceiling is a few percent, not `1e-3` — a loose
///    bound whose only job is to catch a twin that forwards *self-consistently* but holds the
///    wrong magnitudes.
#[test]
pub(super) fn iq4_nl_forwards_through_int8_like_its_q4_ko_twin() -> Result<()> {
    use crate::quantized::ko_quant::quantize_ko;
    use crate::quantized::{QMatMul, QTensor};
    let dev = CudaDevice::new(0)?;
    let device = crate::Device::Cuda(dev.clone());
    let (nrows, ncols, m) = (256usize, 512usize, 32usize); // out, in, batch
    let mut rng = rand::rng();
    let wf32: Vec<f32> = (0..nrows * ncols)
        .map(|_| rng.random_range(-0.1f32..0.1))
        .collect();
    let act: Vec<f32> = (0..m * ncols)
        .map(|_| rng.random_range(-1.0f32..1.0))
        .collect();
    let w_t = crate::Tensor::from_vec(wf32, (nrows, ncols), &device)?;
    let act_t = crate::Tensor::from_vec(act, (m, ncols), &device)?;

    // The source weight, and its dequantized values — both the f32 reference and Path B's
    // CPU-built twin are taken from these, so the only thing under test on each side is the
    // engine's own GPU widen+requant of the IQ4_NL storage.
    let iq4 = QTensor::quantize(&w_t, GgmlDType::Iq4Nl)?;
    assert_eq!(iq4.dtype(), GgmlDType::Iq4Nl, "source did not keep IQ4_NL");
    let w_deq = iq4.dequantize(&device)?;
    let w_deq_vec = w_deq.flatten_all()?.to_vec1::<f32>()?;

    // Path A: the real engine path. from_qtensor keeps IQ4_NL quantized, repack_for_optimization
    // widens it (run_dequantize_iq4nl) and requantizes to Q4_KO, forward runs the int8 kernel.
    let mm_a = QMatMul::from_qtensor(iq4)?;
    assert!(
        mm_a.qtensor().is_some(),
        "from_qtensor dequantized IQ4_NL — it must stay quantized so repack sees its storage"
    );
    let opt_a = mm_a.repack_for_optimization(Int8Mode::Performance)?;
    assert_eq!(
        opt_a.qtensor().map(|q| q.dtype()),
        Some(GgmlDType::Q4_KO),
        "IQ4_NL did not repack to its Q4_KO Performance twin"
    );
    let y_a: Vec<f32> = opt_a
        .forward_via_int8(&act_t, Int8Mode::Performance, act_t.dtype(), SumScale::Raw)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    // Path B: an independent Q4_KO twin of the same values, via the offline-GGUF load path.
    let ko_bytes = quantize_ko(&w_deq_vec, nrows, ncols, GgmlDType::Q4_KO);
    let storage_b = crate::quantized::cuda::load_repacked(&dev, &ko_bytes, GgmlDType::Q4_KO)?;
    let qt_b = QTensor::new(storage_b, vec![nrows, ncols])?;
    let mm_b = QMatMul::from_qtensor(qt_b)?;
    let y_b: Vec<f32> = mm_b
        .forward_via_int8(&act_t, Int8Mode::Performance, act_t.dtype(), SumScale::Raw)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    // (1) The engine's IQ4_NL forward is byte-for-byte the offline Q4_KO forward.
    let rel_ab = rel_l2(&y_a, &y_b);
    println!("IQ4_NL int8 forward vs offline-Q4_KO forward rel_l2 = {rel_ab:.3e}");
    assert!(
        rel_ab < 1e-3,
        "the IQ4_NL int8 forward diverged from an independent Q4_KO twin of the same values \
         (rel_l2={rel_ab}) — the engine widen+requant or the int8 routing differs from the \
         offline-load path"
    );

    // (2) Absolute sanity: the int8 forward tracks a float matmul of the dequantized weight.
    let y_ref: Vec<f32> = act_t
        .matmul(&w_deq.t()?.contiguous()?)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let rel_ref = rel_l2(&y_a, &y_ref);
    println!("IQ4_NL int8 forward vs f32 reference rel_l2 = {rel_ref:.5}");
    assert!(
        rel_ref < 0.1,
        "the IQ4_NL int8 forward does not track a float matmul of its own dequantized weight \
         (rel_l2={rel_ref}) — the Q4_KO twin holds the wrong magnitudes"
    );
    Ok(())
}
