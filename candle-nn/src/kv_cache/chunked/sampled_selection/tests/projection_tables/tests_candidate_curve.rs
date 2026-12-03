//! the compression curve of the per-level candidate lists.
//!
//! The per-level candidate lists' compression curve over the Qwen3 and Llama
//! dumps, with the worst-case and palette-4 reductions and a threshold
//! calibration sweep.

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
    let qwen3_path = dump_path_for(QWEN3_DUMP_REL_PATH);
    let llama_path = dump_path_for(LLAMA_DUMP_REL_PATH);
    if qwen3_path.is_none() && llama_path.is_none() {
        println!("kv_selection_tests: no dump files found — run test_dump_kv_cache_data first.");
        return;
    }

    let load_start = Instant::now();
    let (header, mut chunks) = if let Some(p) = qwen3_path.as_ref() {
        load_dump(p).expect("failed to load qwen3-kv-data.bin")
    } else {
        load_dump(llama_path.as_ref().unwrap()).expect("failed to load llama-kv-data.bin")
    };
    let primary_name = if qwen3_path.is_some() {
        "qwen3-kv-data.bin"
    } else {
        "llama-kv-data.bin"
    };
    let mut data_sources = vec![primary_name.to_string()];
    if qwen3_path.is_some() {
        if let Some(p) = llama_path.as_ref() {
            if let Some((llama_header, llama_chunks)) = load_dump(p) {
                if llama_header.n_kv_head == header.n_kv_head
                    && llama_header.head_dim == header.head_dim
                    && llama_header.chunk_size == header.chunk_size
                {
                    chunks.extend(llama_chunks);
                    data_sources.push("llama-kv-data.bin".to_string());
                } else {
                    println!("llama-kv-data.bin header mismatch — skipping");
                }
            } else {
                println!("llama-kv-data.bin failed to parse — skipping");
            }
        }
    }
    let load_time = load_start.elapsed();

    // Pre-round all data through F16 to match GPU arena precision.
    // Production stores KV in F16 arenas before the format selector runs,
    // so cosine distances are computed against F16-rounded data, not F32.
    let round_start = Instant::now();
    for chunk in chunks.iter_mut() {
        for x in chunk.k.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
        for x in chunk.v.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
    }
    let f16_round_time = round_start.elapsed();

    let candidates = level_candidates();

    let v_auto_thresholds = V_COSINE_THRESHOLDS_PROPOSED;

    let sep = "=".repeat(115);
    let sep80 = "-".repeat(115);

    // ── Combined per-level computation (format selection + stats + reductions + quality) ──
    // Uses the shared sampled_selection CPU parallel dispatch so the unit test
    // stays focused on scenario setup and report rendering.
    let blocks_per_head = (header.chunk_size * header.head_dim) / SELECT_BLOCK;
    let blocks_per_chunk = header.n_kv_head * blocks_per_head;

    let _dump_tokens = chunks.len() * header.chunk_size;
    let has_q_relevance_capture = chunks.iter().any(|chunk| chunk.q.is_some());
    let qrel_split_start = Instant::now();
    let q_relevance_split =
        compute_q_relevance_split(&chunks, blocks_per_chunk, QREL_HIGH_PERCENTILE);
    let qrel_split_time = qrel_split_start.elapsed();

    let gpu_init_start = Instant::now();
    #[cfg(feature = "cuda")]
    let (_gpu_selection_generation, gpu_selector): (
        Option<candle::quantized::pinned_staging::Generation>,
        Option<GpuSelector>,
    ) = match candle::Device::cuda_if_available(0) {
        Ok(candle::Device::Cuda(cuda_dev)) => {
            let stager = candle::quantized::pinned_staging::PinnedStager::new(&cuda_dev);
            let generation = stager.begin_generation();
            let k_chunks: Vec<&[f32]> = chunks.iter().map(|chunk| chunk.k.as_slice()).collect();
            let v_chunks: Vec<&[f32]> = chunks.iter().map(|chunk| chunk.v.as_slice()).collect();
            let gpu = PagedSelectionGpuInputs::from_f32_chunks(
                &k_chunks,
                &v_chunks,
                blocks_per_chunk,
                header.n_kv_head,
                DEFAULT_REPORT_ARENA_CHUNKS,
                Some(&generation),
                &cuda_dev,
            )
            .ok();
            (Some(generation), gpu)
        }
        _ => (None, None),
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_selector: Option<GpuSelector> = None;
    let gpu_selector_init_time = gpu_init_start.elapsed();

    #[allow(dead_code)]
    struct LevelResult {
        stats: [CurveStat; 2],
        _k_bpe: f64,
        _v_bpe: f64,
        cr: f64,
        k_head_dist: [usize; 16],
        v_head_dist: [usize; 16],
        k_pal4_dist: [usize; 21],
        v_pal4_dist: [usize; 21],
        k_head_dist_hi: [usize; 16],
        k_head_dist_lo: [usize; 16],
        v_head_dist_hi: [usize; 16],
        v_head_dist_lo: [usize; 16],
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

    let levels_compute_start = Instant::now();
    let levels: Vec<LevelResult> = cpu_parallel_kernel_range(11, |i| {
        // Single pass: format selection + block-level quality stats + format vectors
        let (stats, stats_hi, stats_lo, k_fmts, v_fmts, qrel_hi_mask, selection_timing) =
            collect_formats_and_stats(
                &chunks,
                blocks_per_chunk,
                K_MAGWEIGHT_THRESHOLDS[i],
                v_auto_thresholds[i],
                K_QREL_HIGH_THRESHOLDS[i],
                K_QREL_LOW_THRESHOLDS[i],
                V_QREL_HIGH_THRESHOLDS[i],
                V_QREL_LOW_THRESHOLDS[i],
                &candidates[i].0,
                &candidates[i].1,
                q_relevance_split,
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
                gpu.aggregate_quality_metric_formats_gpu(&k_sample, &v_sample)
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
        let (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts) = if let Some(gpu_agg) =
            gpu_quality_agg.as_ref()
        {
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

            // CPU mirror: same quota-slot algorithm on identical per-block inputs — must agree exactly (≤0.01 bpe).
            let k_pal4_sample: Vec<SampleFormat> = k_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let v_pal4_sample: Vec<SampleFormat> = v_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let (cpu_k_pal4_bpe, _) = cpu_palette4_reduce(&k_pal4_sample, blocks_per_head);
            let (cpu_v_pal4_bpe, _) = cpu_palette4_reduce(&v_pal4_sample, blocks_per_head);
            assert!(
                    (k_pal4_bpe - cpu_k_pal4_bpe).abs() < 0.01,
                    "GPU K palette4 reduction mismatch at level {i}: gpu={k_pal4_bpe:.4} cpu={cpu_k_pal4_bpe:.4}"
                );
            assert!(
                    (v_pal4_bpe - cpu_v_pal4_bpe).abs() < 0.01,
                    "GPU V palette4 reduction mismatch at level {i}: gpu={v_pal4_bpe:.4} cpu={cpu_v_pal4_bpe:.4}"
                );
            (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts)
        } else {
            let k_sample: Vec<SampleFormat> = k_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let (k_pal4_bpe, k_p4_sample) = cpu_palette4_reduce(&k_sample, blocks_per_head);
            let k_p4_fmts: Vec<BlockFormat> = k_p4_sample
                .iter()
                .copied()
                .map(block_format_from_sample)
                .collect();
            let v_sample: Vec<SampleFormat> = v_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let (v_pal4_bpe, v_p4_sample) = cpu_palette4_reduce(&v_sample, blocks_per_head);
            let v_p4_fmts: Vec<BlockFormat> = v_p4_sample
                .iter()
                .copied()
                .map(block_format_from_sample)
                .collect();
            (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts)
        };

        #[cfg(not(feature = "cuda"))]
        let (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts) = {
            let k_sample: Vec<SampleFormat> = k_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let (k_pal4_bpe, k_p4_sample) = cpu_palette4_reduce(&k_sample, blocks_per_head);
            let k_p4_fmts: Vec<BlockFormat> = k_p4_sample
                .iter()
                .copied()
                .map(block_format_from_sample)
                .collect();
            let v_sample: Vec<SampleFormat> = v_fmts
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let (v_pal4_bpe, v_p4_sample) = cpu_palette4_reduce(&v_sample, blocks_per_head);
            let v_p4_fmts: Vec<BlockFormat> = v_p4_sample
                .iter()
                .copied()
                .map(block_format_from_sample)
                .collect();
            (k_pal4_bpe, v_pal4_bpe, k_p4_fmts, v_p4_fmts)
        };
        let timing_palette4 = palette4_start.elapsed();

        let mut k_pal4_dist = [0usize; 21];
        let mut v_pal4_dist = [0usize; 21];
        for fmt in &k_p4_fmts {
            k_pal4_dist[fmt.table_index()] += 1;
        }
        for fmt in &v_p4_fmts {
            v_pal4_dist[fmt.table_index()] += 1;
        }
        let k_total_pal4_blocks = k_p4_fmts.len();
        let v_total_pal4_blocks = v_p4_fmts.len();

        let quality_start = Instant::now();
        let (k_q_w1, k_q_p4) =
            compute_quality_w1_p4(&chunks, blocks_per_chunk, &k_w1_fmts, &k_p4_fmts, true);
        let (v_q_w1, v_q_p4) =
            compute_quality_w1_p4(&chunks, blocks_per_chunk, &v_w1_fmts, &v_p4_fmts, false);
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
        let cr = 16.0 / ((k_raw_bpe + v_raw_bpe) / 2.0);
        let k_bpe_p4 = k_pal4_bpe;
        let v_bpe_p4 = v_pal4_bpe;
        let cr_p4 = 16.0 / ((k_bpe_p4 + v_bpe_p4) / 2.0);
        LevelResult {
            stats,
            _k_bpe: k_raw_bpe,
            _v_bpe: v_raw_bpe,
            cr,
            k_head_dist,
            v_head_dist,
            k_pal4_dist,
            v_pal4_dist,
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
    let ph_cr = |i: usize| levels[i].cr;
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
    match q_relevance_split {
        Some(split) if has_q_relevance_capture => println!(
            "  Q-relevance split: high >= {:.6} (top {:.0}%), using fixed per-mode H/L thresholds",
            split,
            (1.0 - QREL_HIGH_PERCENTILE) * 100.0,
        ),
        Some(split) => println!(
            "  Q-relevance proxy split (K-energy fallback): high >= {:.6} (top {:.0}%), using fixed per-mode H/L thresholds",
            split,
            (1.0 - QREL_HIGH_PERCENTILE) * 100.0,
        ),
        None => println!("  Q-relevance split: unavailable"),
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
    let fmt_pct = |counts: &[usize], total: usize, fmt: BlockFormat| {
        if total == 0 {
            format!("{:>5}", "-")
        } else {
            format!(
                "{:>5.1}",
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
            "  C{i}: K=[{k_cands}]  V=[{v_cands}]  blk={:.2}x  head={:.2}x",
            cr(i),
            ph_cr(i),
        );
    }

    println!("\n{sep80}");
    println!("Table 1a -- K full distribution grid");
    println!("  Palette-4 block K format distribution (%) for each compression mode, with fixed H/L thresholds and SNR.");
    println!();
    let k_grid_formats = [
        BlockFormat::F16,
        BlockFormat::Q8_KS,
        BlockFormat::Q8_0,
        BlockFormat::Q4_KS,
        BlockFormat::Q4_1,
        BlockFormat::Q4_0,
        BlockFormat::Q3_1,
        BlockFormat::Q3_0,
        BlockFormat::Q2_1,
        BlockFormat::Q2_A,
        BlockFormat::Q2_S,
        BlockFormat::Q2_0,
        BlockFormat::Q0_M4,
        BlockFormat::Q1_S,
        BlockFormat::Q0_M2,
        BlockFormat::Q0_V,
        BlockFormat::Q1_A,
        BlockFormat::Q0_X,
        BlockFormat::Q0,
    ];
    let mut hk = "  Mode | H_SNR | L_SNR |   CR  |".to_string();
    for fmt in &k_grid_formats {
        hk.push_str(&format!(" {:>5}", fmt.grid_label()));
    }
    println!("{hk}");
    println!("  {}", "-".repeat(hk.len() - 2));
    for i in 0..11 {
        let mut line = format!(
            "  C{i:<2} | {} | {} | {:>5.2}x |",
            fmt_db(levels[i].k_snr_hi),
            fmt_db(levels[i].k_snr_lo),
            ph_cr(i),
        );
        for fmt in &k_grid_formats {
            line.push_str(&format!(
                " {}",
                fmt_pct(&levels[i].k_pal4_dist, levels[i].k_total_pal4_blocks, *fmt)
            ));
        }
        println!("{line}");
    }

    println!("\n{sep80}");
    println!("Table 1b -- V full distribution grid");
    println!("  Palette-4 block V format distribution (%) for each compression mode, with fixed H/L thresholds and SNR.");
    println!();
    let v_grid_formats = [
        BlockFormat::F16,
        BlockFormat::Q8_0,
        BlockFormat::Q4_1,
        BlockFormat::Q4_0,
        BlockFormat::Q3_1,
        BlockFormat::Q3_0,
        BlockFormat::Q2_1,
        BlockFormat::Q2_A,
        BlockFormat::Q2_S,
        BlockFormat::Q2_0,
        BlockFormat::Q0_M4,
        BlockFormat::Q1_S,
        BlockFormat::Q0_M2,
        BlockFormat::Q0_V,
        BlockFormat::Q1_A,
        BlockFormat::Q0_X,
        BlockFormat::Q0,
    ];
    let mut hv = "  Mode | H_SNR | L_SNR |   CR  |".to_string();
    for fmt in &v_grid_formats {
        hv.push_str(&format!(" {:>5}", fmt.grid_label()));
    }
    println!("{hv}");
    println!("  {}", "-".repeat(hv.len() - 2));
    for i in 0..11 {
        let mut line = format!(
            "  C{i:<2} | {} | {} | {:>5.2}x |",
            fmt_db(levels[i].v_snr_hi),
            fmt_db(levels[i].v_snr_lo),
            ph_cr(i),
        );
        for fmt in &v_grid_formats {
            line.push_str(&format!(
                " {}",
                fmt_pct(&levels[i].v_pal4_dist, levels[i].v_total_pal4_blocks, *fmt)
            ));
        }
        println!("{line}");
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
        let gain = levels[i].cr_p4 / levels[i].cr;
        println!(
            "  C{i}  {:<9} {:>5.2}x   {:>5.2}x     {:>5.2}x   {:>8.3}  {:>8.3}  {:>8.3}  {:>8.3}  {:>5.1}%",
            LEVEL_TIER[i],
            cr(i),
            ph_cr(i),
            levels[i].cr_p4,
            levels[i]._k_bpe,
            levels[i].k_bpe_p4,
            levels[i]._v_bpe,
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
            "  C{i}  {:<9} {:>6.1}  {:>6.1}  {:>6.1}   {:>6.1}  {:>6.1}  {:>6.1}   {:>.2e}  {:>.2e}  {:>.2e}  {:>.2e}  {:>.2e}  {:>.2e}",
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
            "  C{i}  {:<9} {:>+6.2}   {:>+6.2}",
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

    // ── GPU-accelerated threshold calibration sweep ──
    // For each level, find the magnitude-weighted K threshold that produces the
    // same per-head K BPE as the old cosine-based K threshold.  This keeps overall
    // CR the same while shifting format selections to protect high-magnitude dims.
    //
    // Also find more aggressive V thresholds targeting 2× current V BPE reduction
    // (i.e. V contributes more compression).
    //
    // Uses the GPU selection kernel for the binary search trials instead of the
    // slow CPU collect_block_formats + reduce_per_head loop.
    println!("\n{sep}");
    #[cfg(feature = "cuda")]
    {
        let calibration_start = Instant::now();
        println!("Threshold calibration (GPU-accelerated)");
        println!("  K: find mag-weighted threshold → same per-head K BPE as cosine baseline");
        println!("  V: find cosine threshold → 1.25× current V BPE reduction (more aggressive)");
        let calibration_chunks = evenly_sampled_chunks(&chunks, CALIBRATION_SAMPLE_CHUNKS);
        println!(
            "  Calibration dataset: {} / {} chunks ({:.1}%) evenly sampled from the dump",
            calibration_chunks.len(),
            chunks.len(),
            calibration_chunks.len() as f64 * 100.0 / chunks.len() as f64,
        );
        println!();

        let (_calibration_generation, gpu) = if !calibration_chunks.is_empty() {
            let k_chunks: Vec<&[f32]> = calibration_chunks
                .iter()
                .map(|chunk| chunk.k.as_slice())
                .collect();
            let v_chunks: Vec<&[f32]> = calibration_chunks
                .iter()
                .map(|chunk| chunk.v.as_slice())
                .collect();
            match candle::Device::cuda_if_available(0) {
                Ok(candle::Device::Cuda(cuda_dev)) => {
                    let stager = candle::quantized::pinned_staging::PinnedStager::new(&cuda_dev);
                    let generation = stager.begin_generation();
                    let gpu = PagedSelectionGpuInputs::from_f32_chunks(
                        &k_chunks,
                        &v_chunks,
                        blocks_per_chunk,
                        header.n_kv_head,
                        DEFAULT_CALIBRATION_ARENA_CHUNKS,
                        Some(&generation),
                        &cuda_dev,
                    )
                    .ok();
                    (Some(generation), gpu)
                }
                _ => (None, None),
            }
        } else {
            (None, None)
        };

        let gpu = if let Some(gpu) = gpu.as_ref() {
            gpu
        } else {
            println!("  SKIP GPU calibration: no CUDA device — falling back to CPU");
            // CPU fallback for the calibration section
            struct Baseline {
                k_bpe: f64,
                v_bpe: f64,
            }
            let baselines: Vec<Baseline> = (0..11)
                .map(|i| {
                    let k_fmts_cosine: Vec<BlockFormat> = {
                        let mut fmts = Vec::new();
                        for chunk in &calibration_chunks {
                            let t = K_MAGWEIGHT_THRESHOLDS[i];
                            for b in 0..blocks_per_chunk {
                                let start = b * SELECT_BLOCK;
                                let end = start + SELECT_BLOCK;
                                if end <= chunk.k.len() {
                                    let blk: [f32; SELECT_BLOCK] =
                                        chunk.k[start..end].try_into().unwrap();
                                    fmts.push(select_format_from_candidates(
                                        &blk,
                                        &candidates[i].0,
                                        t,
                                    ));
                                }
                            }
                        }
                        fmts
                    };
                    let k_bpe = reduce_per_head(&k_fmts_cosine, blocks_per_chunk, blocks_per_head);
                    let v_fmts = collect_block_formats(
                        &calibration_chunks,
                        blocks_per_chunk,
                        v_auto_thresholds[i],
                        &candidates[i].1,
                        false,
                    );
                    let v_bpe = reduce_per_head(&v_fmts, blocks_per_chunk, blocks_per_head);
                    Baseline { k_bpe, v_bpe }
                })
                .collect();

            let find_k_threshold = |level: usize, target_k_bpe: f64| -> f32 {
                let mut lo = 1e-9_f32;
                let mut hi = 10.0_f32;
                for _ in 0..60 {
                    let mid = (lo + hi) / 2.0;
                    let k_fmts = collect_block_formats(
                        &calibration_chunks,
                        blocks_per_chunk,
                        mid,
                        &candidates[level].0,
                        true,
                    );
                    let k_bpe = reduce_per_head(&k_fmts, blocks_per_chunk, blocks_per_head);
                    if k_bpe > target_k_bpe {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (lo + hi) / 2.0
            };
            let find_v_threshold = |level: usize, target_v_bpe: f64| -> f32 {
                let mut lo = 1e-7_f32;
                let mut hi = 10.0_f32;
                for _ in 0..60 {
                    let mid = (lo + hi) / 2.0;
                    let v_fmts = collect_block_formats(
                        &calibration_chunks,
                        blocks_per_chunk,
                        mid,
                        &candidates[level].1,
                        false,
                    );
                    let v_bpe = reduce_per_head(&v_fmts, blocks_per_chunk, blocks_per_head);
                    if v_bpe > target_v_bpe {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (lo + hi) / 2.0
            };

            println!(
                "  {:>4}  {:>9}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}",
                "Mode",
                "Tier",
                "K_cos_thr",
                "K_cos_bpe",
                "K_mag_thr",
                "V_cos_thr",
                "V_cos_bpe",
                "V_aggr_thr"
            );
            println!("  {}", "-".repeat(90));
            let mut new_k_thresholds = [0.0f32; 11];
            let mut new_v_thresholds = [0.0f32; 11];
            for i in 0..11 {
                let k_target_bpe = baselines[i].k_bpe;
                let v_target_bpe = baselines[i].v_bpe * 0.80;
                let k_mag_thr = find_k_threshold(i, k_target_bpe);
                let v_aggr_thr = find_v_threshold(i, v_target_bpe);
                new_k_thresholds[i] = k_mag_thr;
                new_v_thresholds[i] = v_aggr_thr;
                println!(
                    "  C{i}    {:<9} {:>10.6}  {:>10.3}  {:>10.6}  {:>10.6}  {:>10.3}  {:>10.6}",
                    LEVEL_TIER[i],
                    K_MAGWEIGHT_THRESHOLDS[i],
                    k_target_bpe,
                    k_mag_thr,
                    v_auto_thresholds[i],
                    baselines[i].v_bpe,
                    v_aggr_thr,
                );
            }
            println!("\n  Proposed K thresholds (magnitude-weighted):");
            for i in 0..11 {
                println!(
                    "    {:.6}, // C{i} {}",
                    new_k_thresholds[i],
                    LEVEL_TIER[i].trim()
                );
            }
            println!("\n  Proposed V thresholds (cosine, 20% more aggressive):");
            for i in 0..11 {
                println!(
                    "    {:.6}, // C{i} {}",
                    new_v_thresholds[i],
                    LEVEL_TIER[i].trim()
                );
            }
            println!("{sep}");
            return;
        };

        let run_gpu_bpe = |level: usize, k_thr: f32, v_thr: f32| -> (f64, f64) {
            let k_sample_candidates: Vec<SampleFormat> = candidates[level]
                .0
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let v_sample_candidates: Vec<SampleFormat> = candidates[level]
                .1
                .iter()
                .copied()
                .map(sample_format_from_block)
                .collect();
            let (k_selected, v_selected) = gpu
                .select_block_formats(
                    &k_sample_candidates,
                    &v_sample_candidates,
                    k_thr,
                    k_thr,
                    v_thr,
                    v_thr,
                )
                .expect("GPU calibration select");
            let k_block_fmts: Vec<BlockFormat> = k_selected
                .into_iter()
                .map(block_format_from_sample)
                .collect();
            let v_block_fmts: Vec<BlockFormat> = v_selected
                .into_iter()
                .map(block_format_from_sample)
                .collect();
            (
                reduce_per_head(&k_block_fmts, blocks_per_chunk, blocks_per_head),
                reduce_per_head(&v_block_fmts, blocks_per_chunk, blocks_per_head),
            )
        };

        // Build a tiny 2-chunk GPU object for the diagnostic comparison only.
        let diag_chunks: Vec<ChunkData> = calibration_chunks.iter().take(2).cloned().collect();
        let (_diag_generation, diag_gpu) = if !diag_chunks.is_empty() {
            let k_slices: Vec<&[f32]> = diag_chunks.iter().map(|c| c.k.as_slice()).collect();
            let v_slices: Vec<&[f32]> = diag_chunks.iter().map(|c| c.v.as_slice()).collect();
            match candle::Device::cuda_if_available(0) {
                Ok(candle::Device::Cuda(cuda_dev)) => {
                    let stager = candle::quantized::pinned_staging::PinnedStager::new(&cuda_dev);
                    let generation = stager.begin_generation();
                    let g = PagedSelectionGpuInputs::from_f32_chunks(
                        &k_slices,
                        &v_slices,
                        blocks_per_chunk,
                        header.n_kv_head,
                        DEFAULT_CALIBRATION_ARENA_CHUNKS,
                        Some(&generation),
                        &cuda_dev,
                    )
                    .ok();
                    (Some(generation), g)
                }
                _ => (None, None),
            }
        } else {
            (None, None)
        };

        let diag_start = Instant::now();
        println!(
            "  GPU diagnostic check (3 levels, {} chunks)...",
            diag_chunks.len()
        );
        let diag_levels = [0, 5, 9];
        for &level in &diag_levels {
            let (ref k_cands, ref v_cands) = candidates[level];
            let k_fmts = collect_block_formats(
                &diag_chunks,
                blocks_per_chunk,
                K_MAGWEIGHT_THRESHOLDS[level],
                k_cands,
                true,
            );
            let v_fmts = collect_block_formats(
                &diag_chunks,
                blocks_per_chunk,
                v_auto_thresholds[level],
                v_cands,
                false,
            );
            let cpu_k_bpe = reduce_per_head(&k_fmts, blocks_per_chunk, blocks_per_head);
            let cpu_v_bpe = reduce_per_head(&v_fmts, blocks_per_chunk, blocks_per_head);
            let (gpu_k_bpe, gpu_v_bpe) = if let Some(dg) = diag_gpu.as_ref() {
                let k_sc: Vec<SampleFormat> = k_cands
                    .iter()
                    .copied()
                    .map(sample_format_from_block)
                    .collect();
                let v_sc: Vec<SampleFormat> = v_cands
                    .iter()
                    .copied()
                    .map(sample_format_from_block)
                    .collect();
                let (ks, vs) = dg
                    .select_block_formats(
                        &k_sc,
                        &v_sc,
                        K_MAGWEIGHT_THRESHOLDS[level],
                        K_MAGWEIGHT_THRESHOLDS[level],
                        v_auto_thresholds[level],
                        v_auto_thresholds[level],
                    )
                    .expect("diag GPU select");
                let kbf: Vec<BlockFormat> = ks.into_iter().map(block_format_from_sample).collect();
                let vbf: Vec<BlockFormat> = vs.into_iter().map(block_format_from_sample).collect();
                (
                    reduce_per_head(&kbf, blocks_per_chunk, blocks_per_head),
                    reduce_per_head(&vbf, blocks_per_chunk, blocks_per_head),
                )
            } else {
                (cpu_k_bpe, cpu_v_bpe)
            };

            let k_bpe_err = (gpu_k_bpe - cpu_k_bpe).abs();
            let v_bpe_err = (gpu_v_bpe - cpu_v_bpe).abs();
            let k_ok = k_bpe_err < 0.1;
            let v_ok = v_bpe_err < 0.1;
            println!(
                "    C{level}: K_bpe cpu={cpu_k_bpe:.3} gpu={gpu_k_bpe:.3} err={k_bpe_err:.4} {}  V_bpe cpu={cpu_v_bpe:.3} gpu={gpu_v_bpe:.3} err={v_bpe_err:.4} {}",
                if k_ok { "OK" } else { "FAIL" },
                if v_ok { "OK" } else { "FAIL" },
            );
            assert!(
                k_ok && v_ok,
                "Shared CUDA diagnostic FAILED at C{level}: K_err={k_bpe_err:.4} V_err={v_bpe_err:.4}. \
             CUDA report path does not match CPU reference."
            );
        }
        let diag_time = diag_start.elapsed();
        println!("  GPU diagnostic: PASS ✓");
        println!();

        // First, compute baseline K and V per-head BPE using OLD cosine thresholds
        struct Baseline {
            k_bpe: f64,
            v_bpe: f64,
        }
        let baselines_start = Instant::now();
        let baselines: Vec<Baseline> = (0..11)
            .map(|i| {
                // K baseline: use cosine distance (temporarily swap metric) — must use CPU
                // since GPU always uses magnitude-weighted for K
                let k_fmts_cosine: Vec<BlockFormat> = {
                    let mut fmts = Vec::new();
                    for chunk in &calibration_chunks {
                        let t = K_MAGWEIGHT_THRESHOLDS[i];
                        for b in 0..blocks_per_chunk {
                            let start = b * SELECT_BLOCK;
                            let end = start + SELECT_BLOCK;
                            if end <= chunk.k.len() {
                                let blk: [f32; SELECT_BLOCK] =
                                    chunk.k[start..end].try_into().unwrap();
                                fmts.push(select_format_from_candidates(&blk, &candidates[i].0, t));
                            }
                        }
                    }
                    fmts
                };
                let k_bpe = reduce_per_head(&k_fmts_cosine, blocks_per_chunk, blocks_per_head);

                // V baseline via the shared CUDA report path
                let v_bpe = run_gpu_bpe(i, K_MAGWEIGHT_THRESHOLDS[i], v_auto_thresholds[i]).1;
                Baseline { k_bpe, v_bpe }
            })
            .collect();
        let baselines_time = baselines_start.elapsed();

        // GPU-accelerated binary search for K threshold (magnitude-weighted)
        let find_k_threshold_gpu = |level: usize, target_k_bpe: f64| -> f32 {
            let mut lo = 1e-9_f32;
            let mut hi = 10.0_f32;
            for _ in 0..60 {
                let mid = (lo + hi) / 2.0;
                let k_bpe = run_gpu_bpe(level, mid, v_auto_thresholds[level]).0;
                if k_bpe > target_k_bpe {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo + hi) / 2.0
        };

        // GPU-accelerated binary search for V threshold (cosine)
        let find_v_threshold_gpu = |level: usize, target_v_bpe: f64| -> f32 {
            let mut lo = 1e-7_f32;
            let mut hi = 10.0_f32;
            for _ in 0..60 {
                let mid = (lo + hi) / 2.0;
                let v_bpe = run_gpu_bpe(level, K_MAGWEIGHT_THRESHOLDS[level], mid).1;
                if v_bpe > target_v_bpe {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo + hi) / 2.0
        };

        println!(
            "  {:>4}  {:>9}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}",
            "Mode",
            "Tier",
            "K_cos_thr",
            "K_cos_bpe",
            "K_mag_thr",
            "V_cos_thr",
            "V_cos_bpe",
            "V_aggr_thr"
        );
        println!("  {}", "-".repeat(90));
        let mut new_k_thresholds = [0.0f32; 11];
        let mut new_v_thresholds = [0.0f32; 11];
        let mut k_search_time = Duration::default();
        let mut v_search_time = Duration::default();
        for i in 0..11 {
            let k_target_bpe = baselines[i].k_bpe;
            let v_target_bpe = baselines[i].v_bpe * 0.80; // 20% lower BPE = more aggressive
            let k_search_start = Instant::now();
            let k_mag_thr = find_k_threshold_gpu(i, k_target_bpe);
            k_search_time += k_search_start.elapsed();
            let v_search_start = Instant::now();
            let v_aggr_thr = find_v_threshold_gpu(i, v_target_bpe);
            v_search_time += v_search_start.elapsed();
            new_k_thresholds[i] = k_mag_thr;
            new_v_thresholds[i] = v_aggr_thr;
            println!(
                "  C{i}    {:<9} {:>10.6}  {:>10.3}  {:>10.6}  {:>10.6}  {:>10.3}  {:>10.6}",
                LEVEL_TIER[i],
                K_MAGWEIGHT_THRESHOLDS[i],
                k_target_bpe,
                k_mag_thr,
                v_auto_thresholds[i],
                baselines[i].v_bpe,
                v_aggr_thr,
            );
        }

        // Print as Rust constants for copy-paste
        println!("\n  Proposed K thresholds (magnitude-weighted):");
        for i in 0..11 {
            println!(
                "    {:.6}, // C{i} {}",
                new_k_thresholds[i],
                LEVEL_TIER[i].trim()
            );
        }
        println!("\n  Proposed V thresholds (cosine, 20% more aggressive):");
        for i in 0..11 {
            println!(
                "    {:.6}, // C{i} {}",
                new_v_thresholds[i],
                LEVEL_TIER[i].trim()
            );
        }

        let calibration_time = calibration_start.elapsed();
        println!();
        println!("  Calibration timing:");
        println!("    diagnostic check             {}", fmt_ms(diag_time));
        println!(
            "    baseline BPE pass            {}",
            fmt_ms(baselines_time)
        );
        println!("    K threshold search (sum)     {}", fmt_ms(k_search_time));
        println!("    V threshold search (sum)     {}", fmt_ms(v_search_time));
        println!(
            "    calibration wall             {}",
            fmt_ms(calibration_time)
        );
        println!(
            "    total test runtime           {}",
            fmt_ms(total_start.elapsed())
        );
        println!("{sep}");
    } // end #[cfg(feature = "cuda")]

    #[cfg(not(feature = "cuda"))]
    {
        println!("Threshold calibration SKIPPED (requires --features cuda)");
        println!("{sep}");
    }
}
