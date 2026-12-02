//! the selectors' smoke tests and their no-pass fallbacks.
//!
//! The CPU and GPU selectors run, fall back to the least-error quantized
//! format when none passes, and never invent a float format from quantized
//! input.

use super::*;

#[test]
pub(super) fn cpu_smoke() {
    let n_batch = 2;
    let n_head = 2;
    let head_dim = 128; // production head_dim; small values make palette overhead dominate
    let values = make_synthetic_batch(n_batch, n_head, head_dim);
    let candidates = candidate_formats();

    let surface = sample_error_surface_cpu(
        &values,
        n_batch,
        n_head,
        CHUNK_SIZE,
        head_dim,
        7,
        &candidates,
        SampleSide::Value,
        None,
    )
    .expect("cpu sampling");

    assert_eq!(surface.n_batch, n_batch);
    assert_eq!(surface.n_head, n_head);
    assert_eq!(surface.n_dim, head_dim);
    assert_eq!(surface.n_quant, candidates.len());

    let q0_err = surface.get(0, 0, 0, 0);
    let q8_idx = candidates
        .iter()
        .position(|f| *f == SampleFormat::Q8_0)
        .expect("q8 index");
    let q8_err = surface.get(0, 0, q8_idx, 0);
    assert!(
        q8_err <= q0_err,
        "higher-fidelity quant should not be worse"
    );

    let winners = select_smallest_passing(&surface, 0.02, &candidates, None);
    let summary =
        model_compression_from_surface(&surface, &winners, &candidates, None).expect("model");

    assert!(summary.ideal_cr >= summary.palette4_cr);
    assert!(summary.head_cr > 1.0);
    assert!(summary.palette4_cr > 1.0);
}

#[test]
pub(super) fn cpu_no_pass_uses_least_error_quant_fallback() {
    let mut block = [0.0f32; SELECT_BLOCK];
    for (i, x) in block.iter_mut().enumerate() {
        *x = ((i as f32) * 0.173).sin() * 1.7 + ((i as f32) * 0.071).cos() * 0.35;
    }

    let candidates = [SampleFormat::Q0, SampleFormat::Q8KS];
    let k_fmt = select_best_passing_format(&block, &candidates, -1.0, true);
    let v_fmt = select_best_passing_format(&block, &candidates, -1.0, false);

    assert_eq!(k_fmt, SampleFormat::Q8KS);
    assert_eq!(v_fmt, SampleFormat::Q8KS);
}

#[test]
#[cfg(feature = "cuda")]
pub(super) fn gpu_palette4_reduction_does_not_invent_float_formats_from_uniform_quant_input() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    let dev = candle::Device::cuda_if_available(0).expect("cuda_if_available");
    let cuda_dev = match &dev {
        candle::Device::Cuda(d) => d.clone(),
        _ => return,
    };

    let n_batch = 2;
    let n_head = 2;
    let head_dim = 128;
    // Staged as the float arenas hold it: palette bands, each token-major.
    let values = token_major_bands(
        &make_synthetic_batch(n_batch, n_head, head_dim),
        n_head,
        head_dim,
    );
    let per_chunk_len = n_head * head_dim * CHUNK_SIZE;
    let chunk_refs: Vec<&[f32]> = values.chunks_exact(per_chunk_len).collect();

    let (_backing, gpu_inputs) = PagedSelectionGpuInputs::from_f32_chunks(
        &chunk_refs,
        &chunk_refs,
        n_head * head_dim,
        n_head,
        DEFAULT_REPORT_ARENA_CHUNKS,
        None,
        &cuda_dev,
    )
    .expect("stage paged GPU inputs");

    let candidates: Vec<SampleFormat> = candidate_formats()
        .into_iter()
        .filter(|fmt| !fmt.is_float())
        .collect();

    let (
        k_palette_rows,
        v_palette_rows,
        _k_pal_scale,
        _v_pal_scale,
        _k_map,
        _v_map,
        _k_amax,
        _v_amax,
    ) = gpu_inputs
        .select_palette4_formats_fused(
            &candidates,
            &candidates,
            K_QREL_HIGH_THRESHOLDS[4],
            K_QREL_LOW_THRESHOLDS[4],
            PRODUCTION_V_QREL_HIGH_THRESHOLDS[4],
            PRODUCTION_V_QREL_LOW_THRESHOLDS[4],
            None,
            None,
        )
        .expect("GPU fused palette4 selection for uniform quant input");

    assert!(
        k_palette_rows
            .iter()
            .flat_map(|row| row.iter())
            .all(|fmt| !fmt.is_float()),
        "K fused selection invented a float format from quant-only candidate list"
    );
    assert!(
        v_palette_rows
            .iter()
            .flat_map(|row| row.iter())
            .all(|fmt| !fmt.is_float()),
        "V fused selection invented a float format from quant-only candidate list"
    );
}

#[test]
#[cfg(feature = "cuda")]
pub(super) fn gpu_no_pass_uses_least_error_quant_fallback() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    let dev = candle::Device::cuda_if_available(0).expect("cuda_if_available");
    let cuda_dev = match &dev {
        candle::Device::Cuda(d) => d.clone(),
        _ => return,
    };

    let n_batch = 1;
    let n_head = 1;
    let head_dim = 128;
    // Staged as the float arenas hold it: palette bands, each token-major.
    let values = token_major_bands(
        &make_synthetic_batch(n_batch, n_head, head_dim),
        n_head,
        head_dim,
    );
    let per_chunk_len = n_head * head_dim * CHUNK_SIZE;
    let chunk_refs: Vec<&[f32]> = values.chunks_exact(per_chunk_len).collect();

    let (_backing, gpu_inputs) = PagedSelectionGpuInputs::from_f32_chunks(
        &chunk_refs,
        &chunk_refs,
        n_head * head_dim,
        n_head,
        DEFAULT_REPORT_ARENA_CHUNKS,
        None,
        &cuda_dev,
    )
    .expect("stage paged GPU inputs");

    let candidates = vec![SampleFormat::Q0, SampleFormat::Q8KS];
    // Use 0.0 thresholds: when q_spread=0 (no Q-capture data), the kernel falls back to
    // sqrt(lo * hi) = sqrt(0) = 0.0. Real quantization error is always > 0, so no format
    // passes → fallback = last candidate = Q8KS. (Threshold -1.0 was wrong here because
    // sqrt((-1)*(-1))=1.0 lets Q0 pass at threshold=1.0 when q_spread=0.)
    let (k_formats, v_formats, _k_sidx, _v_sidx, _k_amax, _v_amax) = gpu_inputs
        .select_block_formats(&candidates, &candidates, 0.0, 0.0, 0.0, 0.0)
        .expect("GPU least-error fallback selection");

    assert!(k_formats.iter().all(|fmt| *fmt == SampleFormat::Q8KS));
    assert!(v_formats.iter().all(|fmt| *fmt == SampleFormat::Q8KS));
}

#[test]
#[cfg(feature = "cuda")]
pub(super) fn gpu_quant_only_selector_never_returns_float_formats() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    let dev = candle::Device::cuda_if_available(0).expect("cuda_if_available");
    let cuda_dev = match &dev {
        candle::Device::Cuda(d) => d.clone(),
        _ => return,
    };

    let n_batch = 2;
    let n_head = 2;
    let head_dim = 128;
    // Staged as the float arenas hold it: palette bands, each token-major.
    let values = token_major_bands(
        &make_synthetic_batch(n_batch, n_head, head_dim),
        n_head,
        head_dim,
    );
    let per_chunk_len = n_head * head_dim * CHUNK_SIZE;
    let chunk_refs: Vec<&[f32]> = values.chunks_exact(per_chunk_len).collect();

    let (_backing, gpu_inputs) = PagedSelectionGpuInputs::from_f32_chunks(
        &chunk_refs,
        &chunk_refs,
        n_head * head_dim,
        n_head,
        DEFAULT_REPORT_ARENA_CHUNKS,
        None,
        &cuda_dev,
    )
    .expect("stage paged GPU inputs");

    let candidates: Vec<SampleFormat> = candidate_formats()
        .into_iter()
        .filter(|fmt| !fmt.is_float())
        .collect();
    assert!(
        !candidates.is_empty(),
        "quant-only candidate ladder must not be empty"
    );

    let (
        k_palette_rows,
        v_palette_rows,
        _k_pal_scale,
        _v_pal_scale,
        _k_map,
        _v_map,
        _k_amax,
        _v_amax,
    ) = gpu_inputs
        .select_palette4_formats_fused(
            &candidates,
            &candidates,
            K_QREL_HIGH_THRESHOLDS[4],
            K_QREL_LOW_THRESHOLDS[4],
            PRODUCTION_V_QREL_HIGH_THRESHOLDS[4],
            PRODUCTION_V_QREL_LOW_THRESHOLDS[4],
            None,
            None,
        )
        .expect("GPU fused palette4 selection");

    assert!(
        k_palette_rows
            .iter()
            .flat_map(|row| row.iter())
            .all(|fmt| !fmt.is_float()),
        "K fused selection returned a float format from quant-only candidate list"
    );
    assert!(
        v_palette_rows
            .iter()
            .flat_map(|row| row.iter())
            .all(|fmt| !fmt.is_float()),
        "V fused selection returned a float format from quant-only candidate list"
    );
}
