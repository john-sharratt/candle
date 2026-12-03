//! the GPU-accelerated threshold calibration.
//!
//! Proposes each level's thresholds from the dump with the GPU selector.

use super::*;

/// GPU-accelerated threshold calibration.
///
/// For each compression level, finds the magnitude-weighted K threshold that
/// produces the same per-head K BPE as the cosine baseline, and a more
/// aggressive V threshold targeting 20% lower BPE.  Run this separately from
/// `test_candidate_list_compression_curve` — it takes ~60 s on its own.
///
/// Run with:
///   cargo test --release --features cuda --lib \
///     sampled_selection::tests::projection::test_threshold_calibration \
///     -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_threshold_calibration() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    #[cfg(feature = "cuda")]
    let total_start = Instant::now();
    let sep = "=".repeat(115);
    #[cfg(feature = "cuda")]
    let fmt_ms = |d: std::time::Duration| format!("{:>8.1} ms", d.as_secs_f64() * 1_000.0);

    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!(
                "SKIP: no Qwen3 dump found (tried kv_cache_r16_dump.bin and qwen3-kv-data.bin)"
            );
            return;
        }
    };
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let (header, mut chunks) = match load_dump(&path) {
        Some(v) => v,
        None => {
            println!("SKIP: failed to parse dump at {:?}", path);
            return;
        }
    };
    for chunk in chunks.iter_mut() {
        for x in chunk.k.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
        for x in chunk.v.iter_mut() {
            *x = f16::from_f32(*x).to_f32();
        }
    }

    #[cfg(feature = "cuda")]
    let blocks_per_head = (header.chunk_size * header.head_dim) / SELECT_BLOCK;
    #[cfg(feature = "cuda")]
    let blocks_per_chunk = header.n_kv_head * blocks_per_head;
    #[cfg(feature = "cuda")]
    let v_auto_thresholds = V_COSINE_THRESHOLDS_PROPOSED;
    #[cfg(feature = "cuda")]
    let candidates = level_candidates();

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

        let (_calibration_generation, _calibration_backing, gpu) = if !calibration_chunks.is_empty()
        {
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
                    let result = PagedSelectionGpuInputs::from_f32_chunks(
                        &k_chunks,
                        &v_chunks,
                        blocks_per_chunk,
                        header.n_kv_head,
                        DEFAULT_CALIBRATION_ARENA_CHUNKS,
                        Some(&generation),
                        &cuda_dev,
                    )
                    .ok();
                    let (backing, gpu) = match result {
                        Some((b, g)) => (Some(b), Some(g)),
                        None => (None, None),
                    };
                    (Some(generation), backing, gpu)
                }
                _ => (None, None, None),
            }
        } else {
            (None, None, None)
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
            let (k_selected, v_selected, _k_sidx_cal, _v_sidx_cal, _k_amax_cal, _v_amax_cal) = gpu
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
        let (_diag_generation, _diag_backing, diag_gpu) = if !diag_chunks.is_empty() {
            let k_slices: Vec<&[f32]> = diag_chunks.iter().map(|c| c.k.as_slice()).collect();
            let v_slices: Vec<&[f32]> = diag_chunks.iter().map(|c| c.v.as_slice()).collect();
            match candle::Device::cuda_if_available(0) {
                Ok(candle::Device::Cuda(cuda_dev)) => {
                    let stager = candle::quantized::pinned_staging::PinnedStager::new(&cuda_dev);
                    let generation = stager.begin_generation();
                    let result = PagedSelectionGpuInputs::from_f32_chunks(
                        &k_slices,
                        &v_slices,
                        blocks_per_chunk,
                        header.n_kv_head,
                        DEFAULT_CALIBRATION_ARENA_CHUNKS,
                        Some(&generation),
                        &cuda_dev,
                    )
                    .ok();
                    let (backing, g) = match result {
                        Some((b, g)) => (Some(b), Some(g)),
                        None => (None, None),
                    };
                    (Some(generation), backing, g)
                }
                _ => (None, None, None),
            }
        } else {
            (None, None, None)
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
                let (ks, vs, ..) = dg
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
            // GPU now uses real quant/dequant + normalised max_abs_error; the CPU
            // reference still uses the old cosine/magnitude metric with thresholds
            // calibrated for that metric.  Until PRODUCTION_* thresholds are
            // re-derived for the new metric, the CPU/GPU comparison is informational
            // only — do not assert.
            println!(
                "    C{level}: K_bpe cpu={cpu_k_bpe:.3} gpu={gpu_k_bpe:.3} err={k_bpe_err:.4} (info)  V_bpe cpu={cpu_v_bpe:.3} gpu={gpu_v_bpe:.3} err={v_bpe_err:.4} (info)",
            );
        }
        let diag_time = diag_start.elapsed();
        println!("  GPU diagnostic: printed (thresholds pending re-calibration)");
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
