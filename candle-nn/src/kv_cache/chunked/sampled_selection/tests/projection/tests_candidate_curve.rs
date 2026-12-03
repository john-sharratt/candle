//! the compression curve of the per-level candidate lists.
//!
//! The per-level candidate lists' compression curve over every dump, with the
//! worst-case and palette-4 reductions.

use super::*;

/// Proposed compression curve v2 — models the new per-level candidate lists.
///
/// Each C-level has independent K and V candidate lists.  The selection kernel
/// only evaluates quantized entries; float entries (F16 for K, BF16 for V) act
/// as fallback when no quantized candidate is within threshold.
///
/// Two compression levers:
///   - Add aggressive tail: lower levels add Q4_0, Q3_0, Q2_0
///   - Raise floor: higher levels remove F16/BF16 and Q8_0
///
/// Run with:
///   cargo test --release --lib --package candle-nn \
///     kv_selection_tests::test_candidate_list_compression_curve -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_candidate_list_compression_curve() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    let total_start = Instant::now();
    // Qwen3 primary + Llama secondary, whichever dumps are present.
    let qwen3_path =
        dump_path_for(QWEN3_KVQ_DUMP_REL_PATH).or_else(|| dump_path_for(QWEN3_DUMP_REL_PATH));
    let llama_path = dump_path_for(LLAMA_DUMP_REL_PATH);
    if qwen3_path.is_none() && llama_path.is_none() {
        println!("kv_selection_tests: no dump files found — run test_dump_kv_cache_data first.");
        return;
    }

    let load_start = Instant::now();
    // Load Qwen3 as primary; fall back to Llama if Qwen3 absent.
    // If the preferred path (R16 dump) exists but has 0 chunks, fall through
    // to the regular qwen3 dump so the tables still have data.
    let (header, mut chunks, primary_name) = 'load_primary: {
        if let Some(p) = qwen3_path.as_ref() {
            let (h, c) = load_dump(p).expect("failed to load Qwen3 dump");
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("qwen3-kv-data.bin")
                .to_string();
            if !c.is_empty() {
                break 'load_primary (h, c, name);
            }
            // Preferred dump is empty — try the regular Qwen3 dump as fallback.
            if let Some(fallback) = dump_path_for(QWEN3_DUMP_REL_PATH).filter(|fp| fp != p) {
                if let Some((fh, fc)) = load_dump(&fallback) {
                    if !fc.is_empty() {
                        let fname = fallback
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("qwen3-kv-data.bin")
                            .to_string();
                        break 'load_primary (fh, fc, fname);
                    }
                }
            }
            break 'load_primary (h, c, name);
        }
        let p = llama_path.as_ref().unwrap();
        let (h, c) = load_dump(p).expect("failed to load llama-kv-data.bin");
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("llama-kv-data.bin")
            .to_string();
        (h, c, name)
    };
    let mut data_sources = vec![primary_name];

    // Load Llama as a separate secondary dataset — different n_kv_head, so processed independently.
    let (llama_hdr, mut llama_chunks) = if qwen3_path.is_some() {
        if let Some(p) = llama_path.as_ref() {
            match load_dump(p) {
                Some((lh, lc)) => {
                    data_sources.push("llama-kv-data.bin".to_string());
                    (Some(lh), lc)
                }
                None => {
                    println!("llama-kv-data.bin failed to parse — skipping");
                    (None, vec![])
                }
            }
        } else {
            (None, vec![])
        }
    } else {
        (None, vec![])
    };
    let load_time = load_start.elapsed();

    // Pre-round both datasets through F16 to match GPU arena precision.
    let round_start = Instant::now();
    for chunk in chunks.iter_mut() {
        for x in chunk.k.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
        for x in chunk.v.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
    }
    for chunk in llama_chunks.iter_mut() {
        for x in chunk.k.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
        for x in chunk.v.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
    }
    let f16_round_time = round_start.elapsed();

    let candidates = level_candidates();

    let sep = "=".repeat(115);
    let sep80 = "-".repeat(115);

    // ── Combined per-level computation (format selection + stats + reductions + quality) ──
    // Uses the shared sampled_selection CPU parallel dispatch so the unit test
    // stays focused on scenario setup and report rendering.
    let blocks_per_head = (header.chunk_size * header.head_dim) / SELECT_BLOCK;
    let blocks_per_chunk = header.n_kv_head * blocks_per_head;

    let (llama_blocks_per_head, llama_blocks_per_chunk) = llama_hdr
        .as_ref()
        .map(|lh| {
            let bph = (lh.chunk_size * lh.head_dim) / SELECT_BLOCK;
            (bph, lh.n_kv_head * bph)
        })
        .unwrap_or((0, 0));
    let has_llama = !llama_chunks.is_empty();

    let _dump_tokens = chunks.len() * header.chunk_size;
    let has_q_relevance_capture = chunks.iter().any(|chunk| chunk.q.is_some());
    let qrel_split_start = Instant::now();
    let q_rel_stats = compute_q_relevance_stats(&chunks, blocks_per_chunk);
    let llama_q_rel_stats = if has_llama {
        compute_q_relevance_stats(&llama_chunks, llama_blocks_per_chunk)
    } else {
        None
    };
    let qrel_split_time = qrel_split_start.elapsed();

    let gpu_init_start = Instant::now();
    #[cfg(feature = "cuda")]
    let (
        _gpu_selection_generation,
        _gpu_backing,
        gpu_selector,
        _llama_gpu_generation,
        _llama_gpu_backing,
        llama_gpu_selector,
    ): (
        Option<candle::quantized::pinned_staging::Generation>,
        Option<crate::kv_cache::ChunkedKvBacking>,
        Option<GpuSelector>,
        Option<candle::quantized::pinned_staging::Generation>,
        Option<crate::kv_cache::ChunkedKvBacking>,
        Option<GpuSelector>,
    ) = match candle::Device::cuda_if_available(0) {
        Ok(candle::Device::Cuda(cuda_dev)) => {
            let stager = candle::quantized::pinned_staging::PinnedStager::new(&cuda_dev);
            let generation = stager.begin_generation();
            let k_chunks: Vec<&[f32]> = chunks.iter().map(|chunk| chunk.k.as_slice()).collect();
            let v_chunks: Vec<&[f32]> = chunks.iter().map(|chunk| chunk.v.as_slice()).collect();
            // Prefer the R16+Q path when every chunk has Q data — the GPU
            // selection kernel reads block_r16->q[] for per-block relevance
            // and threshold scaling, which is what production sees during
            // prefill/decode.  Falls back to the F32-only path otherwise.
            let q_chunks: Option<Vec<&[f32]>> =
                chunks.iter().map(|chunk| chunk.q.as_deref()).collect();
            let result = if let Some(q_chunks) = q_chunks.as_ref() {
                PagedSelectionGpuInputs::from_f32_chunks_with_q(
                    &k_chunks,
                    &v_chunks,
                    q_chunks,
                    blocks_per_chunk,
                    header.n_kv_head,
                    DEFAULT_REPORT_ARENA_CHUNKS,
                    Some(&generation),
                    &cuda_dev,
                )
                .ok()
            } else {
                PagedSelectionGpuInputs::from_f32_chunks(
                    &k_chunks,
                    &v_chunks,
                    blocks_per_chunk,
                    header.n_kv_head,
                    DEFAULT_REPORT_ARENA_CHUNKS,
                    Some(&generation),
                    &cuda_dev,
                )
                .ok()
            };
            let (backing, gpu) = match result {
                Some((b, g)) => (Some(b), Some(g)),
                None => (None, None),
            };
            // Build a separate GPU selector for the Llama secondary dataset so the
            // "(ll)" column uses the same CUDA kernel path as the Llama-only run.
            let (ll_gen, ll_back, ll_gpu) = if has_llama && !llama_chunks.is_empty() {
                let ll_stager = candle::quantized::pinned_staging::PinnedStager::new(&cuda_dev);
                let ll_gen = ll_stager.begin_generation();
                let ll_k: Vec<&[f32]> = llama_chunks.iter().map(|c| c.k.as_slice()).collect();
                let ll_v: Vec<&[f32]> = llama_chunks.iter().map(|c| c.v.as_slice()).collect();
                let ll_q: Option<Vec<&[f32]>> =
                    llama_chunks.iter().map(|c| c.q.as_deref()).collect();
                let ll_n_kv_head = llama_hdr.as_ref().map_or(0, |h| h.n_kv_head);
                let ll_result = if let Some(ll_q) = ll_q.as_ref() {
                    PagedSelectionGpuInputs::from_f32_chunks_with_q(
                        &ll_k,
                        &ll_v,
                        ll_q,
                        llama_blocks_per_chunk,
                        ll_n_kv_head,
                        DEFAULT_REPORT_ARENA_CHUNKS,
                        Some(&ll_gen),
                        &cuda_dev,
                    )
                    .ok()
                } else {
                    PagedSelectionGpuInputs::from_f32_chunks(
                        &ll_k,
                        &ll_v,
                        llama_blocks_per_chunk,
                        ll_n_kv_head,
                        DEFAULT_REPORT_ARENA_CHUNKS,
                        Some(&ll_gen),
                        &cuda_dev,
                    )
                    .ok()
                };
                match ll_result {
                    Some((b, g)) => (Some(ll_gen), Some(b), Some(g)),
                    None => (None, None, None),
                }
            } else {
                (None, None, None)
            };
            (Some(generation), backing, gpu, ll_gen, ll_back, ll_gpu)
        }
        _ => (None, None, None, None, None, None),
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_selector: Option<GpuSelector> = None;
    #[cfg(not(feature = "cuda"))]
    let llama_gpu_selector: Option<GpuSelector> = None;
    let gpu_selector_init_time = gpu_init_start.elapsed();

    #[allow(dead_code)]
    struct LevelResult {
        stats: [CurveStat; 2],
        _k_bpe: f64,
        _v_bpe: f64,
        cr_w1: f64,
        k_bpe_w1: f64,
        v_bpe_w1: f64,
        k_cr_p4: f64,
        v_cr_p4: f64,
        k_cr_p4_ll: Option<f64>,
        v_cr_p4_ll: Option<f64>,
        k_head_dist: [usize; 23],
        v_head_dist: [usize; 23],
        k_pal4_dist: [usize; 23],
        v_pal4_dist: [usize; 23],
        k_pal4_dist_ll: Option<[usize; 23]>,
        v_pal4_dist_ll: Option<[usize; 23]>,
        k_total_pal4_blocks_ll: usize,
        v_total_pal4_blocks_ll: usize,
        k_head_dist_hi: [usize; 23],
        k_head_dist_lo: [usize; 23],
        v_head_dist_hi: [usize; 23],
        v_head_dist_lo: [usize; 23],
        k_total_heads: usize,
        v_total_heads: usize,
        k_total_pal4_blocks: usize,
        v_total_pal4_blocks: usize,
        k_total_heads_hi: usize,
        k_total_heads_lo: usize,
        v_total_heads_hi: usize,
        v_total_heads_lo: usize,
        k_bpe_p4: f64,
        v_bpe_p4: f64,
        cr_p4: f64,
        k_q_blk: (f64, f64, f64),
        v_q_blk: (f64, f64, f64),
        k_q_w1: (f64, f64, f64),
        v_q_w1: (f64, f64, f64),
        k_q_p4: (f64, f64, f64),
        v_q_p4: (f64, f64, f64),
        k_snr_hi: f64,
        k_snr_lo: f64,
        v_snr_hi: f64,
        v_snr_lo: f64,
        selection_timing: SelectionPassTiming,
        timing_reduction: Duration,
        timing_palette4: Duration,
        timing_quality: Duration,
    }

    // Scale the shared production thresholds by the per-model factors so the
    // offline report matches what the live runtime sees.  Returns the 5-tuple
    // expected by `collect_formats_and_stats`:
    //   (k_threshold, v_high_threshold, v_low_threshold, k_high_threshold, k_low_threshold)
    let factored_thresholds = |i: usize, f: KvErrorThresholdFactors| -> (f32, f32, f32, f32, f32) {
        (
            K_QREL_HIGH_THRESHOLDS[i] * f.k_hi,
            PRODUCTION_V_QREL_HIGH_THRESHOLDS[i] * f.v_hi,
            PRODUCTION_V_QREL_LOW_THRESHOLDS[i] * f.v_low,
            K_QREL_HIGH_THRESHOLDS[i] * f.k_hi,
            K_QREL_LOW_THRESHOLDS[i] * f.k_low,
        )
    };

    let levels_compute_start = Instant::now();
    let levels: Vec<LevelResult> = cpu_parallel_kernel_range(11, |i| {
        // Single pass: format selection + block-level quality stats + format vectors.
        // Primary dataset (Qwen3) uses Qwen3-MoE per-model factors.
        let (k_thr, v_hi_thr, v_lo_thr, k_hi_thr, k_lo_thr) =
            factored_thresholds(i, QWEN3_MOE_KV_FACTORS);
        let (stats, stats_hi, stats_lo, k_fmts, v_fmts, qrel_hi_mask, selection_timing) =
            collect_formats_and_stats(
                &chunks,
                blocks_per_chunk,
                header.n_kv_head,
                k_thr,
                v_hi_thr,
                v_lo_thr,
                k_hi_thr,
                k_lo_thr,
                &candidates[i].0,
                &candidates[i].1,
                q_rel_stats,
                gpu_selector.as_ref(),
            );

        let reduction_start = Instant::now();
        let k_snr_hi = if stats_hi[0].n > 0 {
            stats_hi[0].snr_db()
        } else {
            f64::NAN
        };
        let k_snr_lo = if stats_lo[0].n > 0 {
            stats_lo[0].snr_db()
        } else {
            f64::NAN
        };
        let v_snr_hi = if stats_hi[1].n > 0 {
            stats_hi[1].snr_db()
        } else {
            f64::NAN
        };
        let v_snr_lo = if stats_lo[1].n > 0 {
            stats_lo[1].snr_db()
        } else {
            f64::NAN
        };

        // Block-level quality from CurveStat (already computed, no re-quant)
        let k_q_blk = (stats[0].snr_db(), stats[0].nrmse(), stats[0].p95());
        let v_q_blk = (stats[1].snr_db(), stats[1].nrmse(), stats[1].p95());

        let qrel_lo_mask: Vec<bool> = qrel_hi_mask.iter().map(|&is_high| !is_high).collect();
        let k_head_dist_hi = reduce_per_head_bucket_with_dist(
            &k_fmts,
            &qrel_hi_mask,
            blocks_per_chunk,
            blocks_per_head,
        );
        let k_head_dist_lo = reduce_per_head_bucket_with_dist(
            &k_fmts,
            &qrel_lo_mask,
            blocks_per_chunk,
            blocks_per_head,
        );
        let v_head_dist_hi = reduce_per_head_bucket_with_dist(
            &v_fmts,
            &qrel_hi_mask,
            blocks_per_chunk,
            blocks_per_head,
        );
        let v_head_dist_lo = reduce_per_head_bucket_with_dist(
            &v_fmts,
            &qrel_lo_mask,
            blocks_per_chunk,
            blocks_per_head,
        );

        #[cfg(feature = "cuda")]
        let gpu_quality_agg = if let Some(gpu) = gpu_selector.as_ref() {
            let k_sample: Vec<SampleFormat> = k_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let v_sample: Vec<SampleFormat> = v_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            Some(
                gpu.aggregate_quality_metric_formats_gpu(&k_sample, &v_sample, None)
                    .expect("GPU quality aggregation failed"),
            )
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        let (k_quant_bpe, v_quant_bpe, k_head_dist, v_head_dist, k_w1_fmts, v_w1_fmts) =
            if let Some(gpu_agg) = gpu_quality_agg.as_ref() {
                let k_head_tags: Vec<BlockFormat> = gpu_agg
                    .k_head_formats
                    .iter()
                    .copied()
                    .map(block_format_from_sample)
                    .collect();
                let v_head_tags: Vec<BlockFormat> = gpu_agg
                    .v_head_formats
                    .iter()
                    .copied()
                    .map(block_format_from_sample)
                    .collect();
                let k_w1_fmts: Vec<BlockFormat> = gpu_agg
                    .k_worst_case_formats
                    .iter()
                    .copied()
                    .map(block_format_from_sample)
                    .collect();
                let v_w1_fmts: Vec<BlockFormat> = gpu_agg
                    .v_worst_case_formats
                    .iter()
                    .copied()
                    .map(block_format_from_sample)
                    .collect();
                let (k_quant_bpe, k_head_dist) =
                    reduce_head_tags_with_dist(&k_head_tags, blocks_per_head);
                let (v_quant_bpe, v_head_dist) =
                    reduce_head_tags_with_dist(&v_head_tags, blocks_per_head);

                let (cpu_k_bpe, cpu_k_dist) =
                    reduce_per_head_with_dist(&k_fmts, blocks_per_chunk, blocks_per_head);
                let (cpu_v_bpe, cpu_v_dist) =
                    reduce_per_head_with_dist(&v_fmts, blocks_per_chunk, blocks_per_head);
                assert!(
                    (k_quant_bpe - cpu_k_bpe).abs() < 1e-6 && k_head_dist == cpu_k_dist,
                    "GPU K head reduction mismatch at level {i}"
                );
                assert!(
                    (v_quant_bpe - cpu_v_bpe).abs() < 1e-6 && v_head_dist == cpu_v_dist,
                    "GPU V head reduction mismatch at level {i}"
                );

                (
                    k_quant_bpe,
                    v_quant_bpe,
                    k_head_dist,
                    v_head_dist,
                    k_w1_fmts,
                    v_w1_fmts,
                )
            } else {
                let (k_quant_bpe, k_head_dist) =
                    reduce_per_head_with_dist(&k_fmts, blocks_per_chunk, blocks_per_head);
                let (v_quant_bpe, v_head_dist) =
                    reduce_per_head_with_dist(&v_fmts, blocks_per_chunk, blocks_per_head);
                let k_w1_fmts =
                    apply_worst_case_reduction(&k_fmts, blocks_per_chunk, blocks_per_head);
                let v_w1_fmts =
                    apply_worst_case_reduction(&v_fmts, blocks_per_chunk, blocks_per_head);
                (
                    k_quant_bpe,
                    v_quant_bpe,
                    k_head_dist,
                    v_head_dist,
                    k_w1_fmts,
                    v_w1_fmts,
                )
            };

        #[cfg(not(feature = "cuda"))]
        let (k_quant_bpe, v_quant_bpe, k_head_dist, v_head_dist, k_w1_fmts, v_w1_fmts) = {
            let (k_quant_bpe, k_head_dist) =
                reduce_per_head_with_dist(&k_fmts, blocks_per_chunk, blocks_per_head);
            let (v_quant_bpe, v_head_dist) =
                reduce_per_head_with_dist(&v_fmts, blocks_per_chunk, blocks_per_head);
            let k_w1_fmts = apply_worst_case_reduction(&k_fmts, blocks_per_chunk, blocks_per_head);
            let v_w1_fmts = apply_worst_case_reduction(&v_fmts, blocks_per_chunk, blocks_per_head);
            (
                k_quant_bpe,
                v_quant_bpe,
                k_head_dist,
                v_head_dist,
                k_w1_fmts,
                v_w1_fmts,
            )
        };

        let k_total_heads: usize = k_head_dist.iter().sum();
        let v_total_heads: usize = v_head_dist.iter().sum();
        let k_total_heads_hi: usize = k_head_dist_hi.iter().sum();
        let k_total_heads_lo: usize = k_head_dist_lo.iter().sum();
        let v_total_heads_hi: usize = v_head_dist_hi.iter().sum();
        let v_total_heads_lo: usize = v_head_dist_lo.iter().sum();
        let timing_reduction = reduction_start.elapsed();

        let palette4_start = Instant::now();
        #[cfg(feature = "cuda")]
        let (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts) =
            if let Some(gpu_agg) = gpu_quality_agg.as_ref() {
                let k_p4_fmts: Vec<BlockFormat> = gpu_agg
                    .k_palette4_formats
                    .iter()
                    .copied()
                    .map(block_format_from_sample)
                    .collect();
                let v_p4_fmts: Vec<BlockFormat> = gpu_agg
                    .v_palette4_formats
                    .iter()
                    .copied()
                    .map(block_format_from_sample)
                    .collect();
                let k_pal4_bpe = palette4_effective_bpe(&k_p4_fmts, blocks_per_head);
                let v_pal4_bpe = palette4_effective_bpe(&v_p4_fmts, blocks_per_head);
                (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts)
            } else {
                let (k_pal4_bpe, k_p4_fmts) = cpu_palette4_reduce(&k_fmts, blocks_per_head);
                let (v_pal4_bpe, v_p4_fmts) = cpu_palette4_reduce(&v_fmts, blocks_per_head);
                (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts)
            };

        #[cfg(not(feature = "cuda"))]
        let (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts) = {
            let (k_pal4_bpe, k_p4_fmts) = cpu_palette4_reduce(&k_fmts, blocks_per_head);
            let (v_pal4_bpe, v_p4_fmts) = cpu_palette4_reduce(&v_fmts, blocks_per_head);
            (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts)
        };
        let timing_palette4 = palette4_start.elapsed();

        let mut k_pal4_dist = [0usize; 23];
        let mut v_pal4_dist = [0usize; 23];
        for fmt in &k_p4_fmts {
            k_pal4_dist[fmt.table_index()] += 1;
        }
        for fmt in &v_p4_fmts {
            v_pal4_dist[fmt.table_index()] += 1;
        }
        let k_total_pal4_blocks = k_p4_fmts.len();
        let v_total_pal4_blocks = v_p4_fmts.len();

        // Per-dataset pal4 CRs (K and V separately)
        let k_cr_p4 = 16.0 / k_pal4_bpe;
        let v_cr_p4 = 16.0 / v_pal4_bpe;

        // Llama secondary pass — uses same GPU selector as standalone Llama run for consistency.
        // Llama-specific factors so the report tracks whatever the Llama trait override produces.
        let mut ll_k_pal4_dist: Option<[usize; 23]> = None;
        let mut ll_v_pal4_dist: Option<[usize; 23]> = None;
        let mut ll_k_total_pal4_blocks: usize = 0;
        let mut ll_v_total_pal4_blocks: usize = 0;
        let (k_cr_p4_ll, v_cr_p4_ll) = if has_llama {
            let ll_n_kv_head = llama_hdr.as_ref().map_or(0, |h| h.n_kv_head);
            let (ll_k_thr, ll_v_hi_thr, ll_v_lo_thr, ll_k_hi_thr, ll_k_lo_thr) =
                factored_thresholds(i, LLAMA_KV_FACTORS);
            let (_, _, _, ll_k_fmts, ll_v_fmts, _, _) = collect_formats_and_stats(
                &llama_chunks,
                llama_blocks_per_chunk,
                ll_n_kv_head,
                ll_k_thr,
                ll_v_hi_thr,
                ll_v_lo_thr,
                ll_k_hi_thr,
                ll_k_lo_thr,
                &candidates[i].0,
                &candidates[i].1,
                llama_q_rel_stats,
                llama_gpu_selector.as_ref(),
            );
            let (k_ll_pal4_bpe, k_ll_p4_fmts) =
                cpu_palette4_reduce(&ll_k_fmts, llama_blocks_per_head);
            let (v_ll_pal4_bpe, v_ll_p4_fmts) =
                cpu_palette4_reduce(&ll_v_fmts, llama_blocks_per_head);
            let mut kd = [0usize; 23];
            let mut vd = [0usize; 23];
            for fmt in &k_ll_p4_fmts {
                kd[fmt.table_index()] += 1;
            }
            for fmt in &v_ll_p4_fmts {
                vd[fmt.table_index()] += 1;
            }
            ll_k_pal4_dist = Some(kd);
            ll_v_pal4_dist = Some(vd);
            ll_k_total_pal4_blocks = k_ll_p4_fmts.len();
            ll_v_total_pal4_blocks = v_ll_p4_fmts.len();
            (Some(16.0 / k_ll_pal4_bpe), Some(16.0 / v_ll_pal4_bpe))
        } else {
            (None, None)
        };

        let quality_start = Instant::now();
        let (k_q_w1, k_q_p4) = compute_quality_w1_p4(
            &chunks,
            blocks_per_chunk,
            header.n_kv_head,
            &k_w1_fmts,
            &k_p4_fmts,
            true,
        );
        let (v_q_w1, v_q_p4) = compute_quality_w1_p4(
            &chunks,
            blocks_per_chunk,
            header.n_kv_head,
            &v_w1_fmts,
            &v_p4_fmts,
            false,
        );
        let timing_quality = quality_start.elapsed();

        let k_raw_bpe = if k_fmts.is_empty() {
            16.0
        } else {
            k_fmts.iter().map(|f| f.bits_per_elem() as f64).sum::<f64>() / k_fmts.len() as f64
        };
        let v_raw_bpe = if v_fmts.is_empty() {
            16.0
        } else {
            v_fmts.iter().map(|f| f.bits_per_elem() as f64).sum::<f64>() / v_fmts.len() as f64
        };
        let cr_w1 = 16.0 / ((k_quant_bpe + v_quant_bpe) / 2.0);
        let k_bpe_p4 = k_pal4_bpe;
        let v_bpe_p4 = v_pal4_bpe;
        let cr_p4 = 16.0 / ((k_bpe_p4 + v_bpe_p4) / 2.0);
        LevelResult {
            stats,
            _k_bpe: k_raw_bpe,
            _v_bpe: v_raw_bpe,
            cr_w1,
            k_bpe_w1: k_quant_bpe,
            v_bpe_w1: v_quant_bpe,
            k_cr_p4,
            v_cr_p4,
            k_cr_p4_ll,
            v_cr_p4_ll,
            k_head_dist,
            v_head_dist,
            k_pal4_dist,
            v_pal4_dist,
            k_pal4_dist_ll: ll_k_pal4_dist,
            v_pal4_dist_ll: ll_v_pal4_dist,
            k_total_pal4_blocks_ll: ll_k_total_pal4_blocks,
            v_total_pal4_blocks_ll: ll_v_total_pal4_blocks,
            k_head_dist_hi,
            k_head_dist_lo,
            v_head_dist_hi,
            v_head_dist_lo,
            k_total_heads,
            v_total_heads,
            k_total_pal4_blocks,
            v_total_pal4_blocks,
            k_total_heads_hi,
            k_total_heads_lo,
            v_total_heads_hi,
            v_total_heads_lo,
            k_bpe_p4,
            v_bpe_p4,
            cr_p4,
            k_q_blk,
            v_q_blk,
            k_q_w1,
            v_q_w1,
            k_q_p4,
            v_q_p4,
            k_snr_hi,
            k_snr_lo,
            v_snr_hi,
            v_snr_lo,
            selection_timing,
            timing_reduction,
            timing_palette4,
            timing_quality,
        }
    });
    let levels_compute_time = levels_compute_start.elapsed();

    // Convenience accessors
    let k = |i: usize| &levels[i].stats[0];
    let v = |i: usize| &levels[i].stats[1];
    let cr = |i: usize| 16.0 / ((k(i).bpe() + v(i).bpe()) / 2.0);
    let w1_cr = |i: usize| levels[i].cr_w1;
    let k_pal4_cr = |i: usize| levels[i].k_cr_p4;
    let v_pal4_cr = |i: usize| levels[i].v_cr_p4;
    let pal4_cr = |i: usize| levels[i].cr_p4;
    let fmt_ms = |d: Duration| format!("{:>8.1} ms", d.as_secs_f64() * 1_000.0);

    let render_start = Instant::now();
    println!("\n{sep}");
    println!("Candidate-List Compression Curve v2 (per-level K/V candidates, sink-aware)");
    println!("  Data sources: {}", data_sources.join(", "));
    println!(
        "  {} layers  {} chunks  {} K-blocks  {} V-blocks",
        header.num_layers,
        chunks.len(),
        levels[0].stats[0].n,
        levels[0].stats[1].n
    );
    match q_rel_stats {
        Some((median, spread, false)) if has_q_relevance_capture => println!(
            "  Q-relevance IQR stats: median={:.6}  spread={:.6}  (IQR-standardised exponential K threshold)",
            median, spread,
        ),
        Some((median, spread, _)) => println!(
            "  Q-relevance IQR stats (K-energy fallback, conservative — multiplier capped at 1.0): \
             median={:.6}  spread={:.6}",
            median, spread,
        ),
        None => println!("  Q-relevance stats: unavailable"),
    }
    println!(
        "  Selection engine for compression tables: {}",
        if gpu_selector.is_some() {
            "CUDA paged kernel via shared sampled_selection module"
        } else {
            "CPU reference fallback"
        }
    );

    let fmt_db = |x: f64| {
        if x.is_nan() {
            format!("{:>6}", "-")
        } else if x.is_infinite() {
            format!("{:>6}", "inf")
        } else {
            format!("{:>6.2}", x)
        }
    };
    let fmt_pct = |counts: &[usize; 23], total: usize, fmt: BlockFormat| {
        if total == 0 {
            format!("{:>4}", "-")
        } else {
            format!(
                "{:>4.1}",
                counts[fmt.table_index()] as f64 * 100.0 / total as f64
            )
        }
    };

    // ── Table 0: Candidate list summary ──
    println!("\n{sep80}");
    println!("Table 0 -- Current configuration of candidates per compression mode");
    println!("  These candidate lists are the allowed K/V formats used to produce the compression tables below.");
    println!();
    for i in 0..11 {
        let k_cands = candidates[i]
            .0
            .iter()
            .map(|f| format!("{f}"))
            .collect::<Vec<_>>()
            .join(", ");
        let v_cands = candidates[i]
            .1
            .iter()
            .map(|f| format!("{f}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  C{i}: K=[{k_cands}]  V=[{v_cands}]  blk={:.2}x  w1={:.2}x  K_p4={:.2}x  V_p4={:.2}x",
            cr(i),
            w1_cr(i),
            k_pal4_cr(i),
            v_pal4_cr(i),
        );
    }

    // Column lists are the union of K (resp. V) candidates across all 11
    // compression modes, ordered by descending table_index so the layout is
    // least-aggressive on the left → most-aggressive on the right.
    let union_grid = |get: &dyn Fn(&(Vec<BlockFormat>, Vec<BlockFormat>)) -> &Vec<BlockFormat>| {
        let mut seen = [false; 23];
        let mut out: Vec<BlockFormat> = Vec::new();
        for level in &candidates {
            for &fmt in get(level) {
                if !seen[fmt.table_index()] {
                    seen[fmt.table_index()] = true;
                    out.push(fmt);
                }
            }
        }
        out.sort_by_key(|f| std::cmp::Reverse(f.table_index()));
        out
    };
    let k_grid_formats = union_grid(&|c| &c.0);
    let v_grid_formats = union_grid(&|c| &c.1);

    // Helper: render one K distribution table for a given dataset label and dist accessor.
    let render_k_table = |label: &str, cr_col: &str, _cr_fn: &dyn Fn(usize) -> f64| {
        println!("\n{sep80}");
        println!("Table 1a ({label}) -- K palette-4 block format distribution (%)");
        println!("  p4_CR column shows the palette-4 compression ratio for this dataset.");
        println!();
        let mut hk = format!("  Mode | H_SNR | L_SNR  | {cr_col:<6} |");
        let mut hk2 = format!("       |       |        |        |");
        for fmt in &k_grid_formats {
            hk.push_str(&format!(" {:>4}", fmt.grid_label()));
            hk2.push_str(&format!(" {:>4}", ""));
        }
        println!("{hk}");
        println!("{hk2}");
        println!("  {}", "-".repeat(hk.len() - 2));
        (hk, hk2)
    };
    let render_v_table = |label: &str, cr_col: &str, _cr_fn: &dyn Fn(usize) -> f64| {
        println!("\n{sep80}");
        println!("Table 1b ({label}) -- V palette-4 block format distribution (%)");
        println!("  p4_CR column shows the palette-4 compression ratio for this dataset.");
        println!();
        let mut hv = format!("  Mode | H_SNR | L_SNR  | {cr_col:<6} |");
        let mut hv2 = format!("       |       |        |        |");
        for fmt in &v_grid_formats {
            hv.push_str(&format!(" {:>4}", fmt.grid_label()));
            hv2.push_str(&format!(" {:>4}", ""));
        }
        println!("{hv}");
        println!("{hv2}");
        println!("  {}", "-".repeat(hv.len() - 2));
        (hv, hv2)
    };

    // Table 1a Qwen3
    render_k_table("Qwen3", "p4_CR", &k_pal4_cr);
    for i in 0..11 {
        let mut line = format!(
            "  C{i:<2} | {} | {} | {:>5.2}x |",
            fmt_db(levels[i].k_snr_hi),
            fmt_db(levels[i].k_snr_lo),
            k_pal4_cr(i),
        );
        for fmt in &k_grid_formats {
            line.push_str(&format!(
                " {}",
                fmt_pct(&levels[i].k_pal4_dist, levels[i].k_total_pal4_blocks, *fmt)
            ));
        }
        println!("{line}");
    }

    // Table 1a Llama
    if has_llama {
        render_k_table("Llama", "p4_CR", &|i| levels[i].k_cr_p4_ll.unwrap_or(0.0));
        for i in 0..11 {
            let cr = levels[i].k_cr_p4_ll.unwrap_or(0.0);
            let mut line = format!(
                "  C{i:<2} | {} | {} | {:>5.2}x |",
                fmt_db(levels[i].k_snr_hi),
                fmt_db(levels[i].k_snr_lo),
                cr,
            );
            if let (Some(dist), total) =
                (&levels[i].k_pal4_dist_ll, levels[i].k_total_pal4_blocks_ll)
            {
                for fmt in &k_grid_formats {
                    line.push_str(&format!(" {}", fmt_pct(dist, total, *fmt)));
                }
            }
            println!("{line}");
        }
    }

    // Table 1b Qwen3
    render_v_table("Qwen3", "p4_CR", &v_pal4_cr);
    for i in 0..11 {
        let mut line = format!(
            "  C{i:<2} | {} | {} | {:>5.2}x |",
            fmt_db(levels[i].v_snr_hi),
            fmt_db(levels[i].v_snr_lo),
            v_pal4_cr(i),
        );
        for fmt in &v_grid_formats {
            line.push_str(&format!(
                " {}",
                fmt_pct(&levels[i].v_pal4_dist, levels[i].v_total_pal4_blocks, *fmt)
            ));
        }
        println!("{line}");
    }

    // Table 1b Llama
    if has_llama {
        render_v_table("Llama", "p4_CR", &|i| levels[i].v_cr_p4_ll.unwrap_or(0.0));
        for i in 0..11 {
            let cr = levels[i].v_cr_p4_ll.unwrap_or(0.0);
            let mut line = format!(
                "  C{i:<2} | {} | {} | {:>5.2}x |",
                fmt_db(levels[i].v_snr_hi),
                fmt_db(levels[i].v_snr_lo),
                cr,
            );
            if let (Some(dist), total) =
                (&levels[i].v_pal4_dist_ll, levels[i].v_total_pal4_blocks_ll)
            {
                for fmt in &v_grid_formats {
                    line.push_str(&format!(" {}", fmt_pct(dist, total, *fmt)));
                }
            }
            println!("{line}");
        }
    }

    // ── Table 2b: Palette-4 vs worst-case reduction comparison ──
    println!("\n{sep80}");
    println!("Table 2b -- Palette-4 vs worst-case per-head reduction");
    println!(
        "  Palette-4: best 4 formats per head + 2-bit/block offset table (36 bytes overhead/head)"
    );
    println!();
    println!("  Mode  Tier      blk_CR  worst1_CR  pal4_CR   K_bpe_w1  K_bpe_p4  V_bpe_w1  V_bpe_p4  gain");
    println!("  {}", "-".repeat(100));
    for i in 0..11 {
        let gain = levels[i].cr_p4 / levels[i].cr_w1;
        println!(
            "  C{i:<2} {:<9} {:>5.2}x   {:>5.2}x     {:>5.2}x   {:>8.3}  {:>8.3}  {:>8.3}  {:>8.3}  {:>5.1}%",
            LEVEL_TIER[i],
            cr(i),
            w1_cr(i),
            levels[i].cr_p4,
            levels[i].k_bpe_w1,
            levels[i].k_bpe_p4,
            levels[i].v_bpe_w1,
            levels[i].v_bpe_p4,
            (gain - 1.0) * 100.0,
        );
    }

    // ── Table 2c: Quality impact of reduction strategies ──
    println!("\n{sep80}");
    println!("Table 2c -- Quality impact: block-level vs worst-case vs palette-4");
    println!("  SNR (dB): higher = better quality.  cos_p95: 95th percentile cosine distance (lower = better)");
    println!();
    println!("  Mode  Tier      --- K SNR (dB) ---      --- V SNR (dB) ---      --- K cos_p95 ---        --- V cos_p95 ---");
    println!("                  blk    worst1  pal4     blk    worst1  pal4     blk      worst1   pal4    blk      worst1   pal4");
    println!("  {}", "-".repeat(130));
    for i in 0..11 {
        let lv = &levels[i];
        println!(
            "  C{i:<2} {:<9} {:>6.1}  {:>6.1}  {:>6.1}   {:>6.1}  {:>6.1}  {:>6.1}   {:>.2e}  {:>.2e}  {:>.2e}  {:>.2e}  {:>.2e}  {:>.2e}",
            LEVEL_TIER[i],
            lv.k_q_blk.0, lv.k_q_w1.0, lv.k_q_p4.0,
            lv.v_q_blk.0, lv.v_q_w1.0, lv.v_q_p4.0,
            lv.k_q_blk.2, lv.k_q_w1.2, lv.k_q_p4.2,
            lv.v_q_blk.2, lv.v_q_w1.2, lv.v_q_p4.2,
        );
    }
    println!();
    println!("  SNR delta (worst1 - pal4, dB): positive = quality LOST by switching to palette-4");
    println!("  Mode  Tier      K_delta  V_delta");
    println!("  {}", "-".repeat(40));
    for i in 0..11 {
        let lv = &levels[i];
        let k_delta = lv.k_q_w1.0 - lv.k_q_p4.0;
        let v_delta = lv.v_q_w1.0 - lv.v_q_p4.0;
        println!(
            "  C{i:<2} {:<9} {:>+6.2}   {:>+6.2}",
            LEVEL_TIER[i], k_delta, v_delta,
        );
    }

    // ── Monotonicity check (on palette-4 CR, which is what production uses) ──
    println!("\n{sep80}");
    println!("Monotonicity check (palette-4 CR):");
    let mut monotonic = true;
    for i in 1..11 {
        let c_prev = pal4_cr(i - 1);
        let c_curr = pal4_cr(i);
        let status = if c_curr > c_prev { "OK" } else { "BAND" };
        if c_curr <= c_prev {
            monotonic = false;
        }
        println!(
            "  C{} → C{}: {:.3}x → {:.3}x  step={:+.3}x  {status}",
            i - 1,
            i,
            c_prev,
            c_curr,
            c_curr - c_prev
        );
    }
    println!(
        "  Result: {}",
        if monotonic {
            "ALL DISTINCT ✓"
        } else {
            "BANDING DETECTED ✗"
        }
    );
    println!("{sep}");

    let report_render_time = render_start.elapsed();
    let qrel_mask_sum = levels.iter().fold(Duration::default(), |acc, lv| {
        acc + lv.selection_timing.qrel_mask
    });
    let block_select_sum = levels.iter().fold(Duration::default(), |acc, lv| {
        acc + lv.selection_timing.block_select
    });
    let stats_fold_sum = levels.iter().fold(Duration::default(), |acc, lv| {
        acc + lv.selection_timing.stats_fold
    });
    let head_reduce_sum = levels
        .iter()
        .fold(Duration::default(), |acc, lv| acc + lv.timing_reduction);
    let palette4_sum = levels
        .iter()
        .fold(Duration::default(), |acc, lv| acc + lv.timing_palette4);
    let quality_sum = levels
        .iter()
        .fold(Duration::default(), |acc, lv| acc + lv.timing_quality);

    println!("\n{sep80}");
    println!("Timing summary -- report build");
    println!("  load dump                       {}", fmt_ms(load_time));
    println!(
        "  F16 arena rounding              {}",
        fmt_ms(f16_round_time)
    );
    println!(
        "  q-relevance split               {}",
        fmt_ms(qrel_split_time)
    );
    println!(
        "  GPU selector init/upload        {}",
        fmt_ms(gpu_selector_init_time)
    );
    println!(
        "  per-level compute (wall)        {}",
        fmt_ms(levels_compute_time)
    );
    println!(
        "    qrel mask build (sum)         {}",
        fmt_ms(qrel_mask_sum)
    );
    println!(
        "    block selection (sum)         {}",
        fmt_ms(block_select_sum)
    );
    println!(
        "    stats fold (sum)              {}",
        fmt_ms(stats_fold_sum)
    );
    println!(
        "    per-head reductions (sum)     {}",
        fmt_ms(head_reduce_sum)
    );
    println!("    palette-4 reductions (sum)    {}", fmt_ms(palette4_sum));
    println!("    quality eval (sum)            {}", fmt_ms(quality_sum));
    println!(
        "  table rendering/output (wall)   {}",
        fmt_ms(report_render_time)
    );
    println!(
        "  report section total            {}",
        fmt_ms(total_start.elapsed())
    );
}
