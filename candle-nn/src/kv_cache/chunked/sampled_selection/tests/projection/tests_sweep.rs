//! the threshold sweep and the reduction granularity comparison.
//!
//! `test_threshold_sweep` writes the compression curve's CSV over a grid of
//! thresholds; `test_reduction_granularity_comparison` compares per-chunk and
//! per-head reduction.

use super::*;

/// Threshold sweep test — produces CSV data for graphing the compression
/// ratio landscape as a function of K and V error margins.
///
/// Outputs CSV sections for K-sweep, V-sweep, combined CR grid, and
/// per-level candidate-aware sweeps.
///
/// The CSV is written to `tests/kv_threshold_sweep.csv`.
///
/// Run with:
///   cargo test --release --lib --package candle-nn \
///     kv_selection_tests::test_threshold_sweep -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_threshold_sweep() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!("kv_selection_tests: dump absent — run test_dump_kv_cache_data first.");
            return;
        }
    };

    let (header, loaded_chunks) = load_dump(&path).expect("failed to load dump");
    let total_chunks = loaded_chunks.len();
    let chunks = evenly_sampled_chunks(&loaded_chunks, THRESHOLD_SWEEP_CHUNKS);
    let elems = header.n_kv_head * header.chunk_size * header.head_dim;
    let num_blocks = elems / SELECT_BLOCK;
    let candidates = level_candidates();

    // Use C9's candidate lists (most inclusive quantized formats)
    // to isolate the threshold effect from candidate-list differences.
    let (ref k_cands, ref v_cands) = candidates[9];

    // Threshold sweep points — log-spaced from 1e-6 to 0.3
    let sweep_thresholds: Vec<f32> = {
        let mut v = Vec::new();
        let log_min = -6.0f64;
        let log_max = -0.5f64; // 10^(-0.5) ≈ 0.316
        let n_steps = THRESHOLD_SWEEP_STEPS;
        for i in 0..=n_steps {
            let log_val = log_min + (log_max - log_min) * i as f64 / n_steps as f64;
            v.push(10.0f64.powf(log_val) as f32);
        }
        v
    };

    println!(
        "Sweeping {} threshold points across {} sampled / {} total chunks ({} blocks/chunk)...",
        sweep_thresholds.len(),
        chunks.len(),
        total_chunks,
        num_blocks
    );

    // ── Section 1: K-sweep ──
    let k_results: Vec<(f32, f64, f64, f64, f64)> =
        cpu_parallel_kernel_map(&sweep_thresholds, |t| {
            let (bpe, snr, nrmse, p95) = sweep_single_side(&chunks, num_blocks, t, k_cands, true);
            (t, bpe, snr, nrmse, p95)
        });

    // ── Section 2: V-sweep ──
    let v_results: Vec<(f32, f64, f64, f64, f64)> =
        cpu_parallel_kernel_map(&sweep_thresholds, |t| {
            let (bpe, snr, nrmse, p95) = sweep_single_side(&chunks, num_blocks, t, v_cands, false);
            (t, bpe, snr, nrmse, p95)
        });

    // ── Section 3: Combined CR grid (coarse) ──
    let coarse_thresholds: Vec<f32> = {
        let mut v = Vec::new();
        let log_min = -6.0f64;
        let log_max = -0.5f64; // 10^(-0.5) ≈ 0.316
        let n_steps = THRESHOLD_GRID_STEPS;
        for i in 0..=n_steps {
            let log_val = log_min + (log_max - log_min) * i as f64 / n_steps as f64;
            v.push(10.0f64.powf(log_val) as f32);
        }
        v
    };

    println!(
        "Computing {}×{} combined CR grid...",
        coarse_thresholds.len(),
        coarse_thresholds.len()
    );

    let k_bpe_at: Vec<f64> = cpu_parallel_kernel_map(&coarse_thresholds, |t| {
        sweep_single_side(&chunks, num_blocks, t, k_cands, true).0
    });
    let v_bpe_at: Vec<f64> = cpu_parallel_kernel_map(&coarse_thresholds, |t| {
        sweep_single_side(&chunks, num_blocks, t, v_cands, false).0
    });

    // ── Write CSV ──
    let csv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("kv_threshold_sweep.csv");
    let mut csv = String::new();

    csv += "# KV Threshold Sweep Data\n";
    csv += &format!(
        "# {} layers, {} chunks, {} blocks/chunk\n",
        header.num_layers,
        chunks.len(),
        num_blocks,
    );
    csv += &format!(
        "# K candidates (C9): {}\n",
        k_cands
            .iter()
            .map(|f| format!("{f}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    csv += &format!(
        "# V candidates (C9): {}\n",
        v_cands
            .iter()
            .map(|f| format!("{f}"))
            .collect::<Vec<_>>()
            .join(",")
    );

    csv += "\n# SECTION: K_SWEEP\n";
    csv += "k_threshold,k_bpe,k_snr_db,k_nrmse,k_cos_p95,k_cr\n";
    for &(t, bpe, snr, nrmse, p95) in &k_results {
        let cr = 16.0 / bpe;
        csv += &format!("{t:.8},{bpe:.4},{snr:.2},{nrmse:.6},{p95:.8},{cr:.4}\n");
    }

    csv += "\n# SECTION: V_SWEEP\n";
    csv += "v_threshold,v_bpe,v_snr_db,v_nrmse,v_cos_p95,v_cr\n";
    for &(t, bpe, snr, nrmse, p95) in &v_results {
        let cr = 16.0 / bpe;
        csv += &format!("{t:.8},{bpe:.4},{snr:.2},{nrmse:.6},{p95:.8},{cr:.4}\n");
    }

    csv += "\n# SECTION: COMBINED_CR_GRID\n";
    csv += "# Rows = K thresholds, Columns = V thresholds\n";
    csv += "# Values = combined CR = 16 / ((k_bpe + v_bpe) / 2)\n";
    csv += "k_thr\\v_thr";
    for &vt in &coarse_thresholds {
        csv += &format!(",{vt:.8}");
    }
    csv += "\n";
    for (ki, &kt) in coarse_thresholds.iter().enumerate() {
        csv += &format!("{kt:.8}");
        for vi in 0..coarse_thresholds.len() {
            let combined_bpe = (k_bpe_at[ki] + v_bpe_at[vi]) / 2.0;
            let cr = 16.0 / combined_bpe;
            csv += &format!(",{cr:.4}");
        }
        csv += "\n";
    }

    let representative_levels = [0usize, 3, 6, 9];

    csv += "\n# SECTION: PER_LEVEL_K_SWEEP\n";
    csv += "level,k_threshold,k_bpe,k_snr_db,k_cos_p95\n";
    for &level in &representative_levels {
        let (ref kc, _) = candidates[level];
        for &t in &sweep_thresholds {
            let (bpe, snr, _, p95) = sweep_single_side(&chunks, num_blocks, t, kc, true);
            csv += &format!("{level},{t:.8},{bpe:.4},{snr:.2},{p95:.8}\n");
        }
    }

    csv += "\n# SECTION: PER_LEVEL_V_SWEEP\n";
    csv += "level,v_threshold,v_bpe,v_snr_db,v_cos_p95\n";
    for &level in &representative_levels {
        let (_, ref vc) = candidates[level];
        for &t in &sweep_thresholds {
            let (bpe, snr, _, p95) = sweep_single_side(&chunks, num_blocks, t, vc, false);
            csv += &format!("{level},{t:.8},{bpe:.4},{snr:.2},{p95:.8}\n");
        }
    }

    std::fs::write(&csv_path, &csv).expect("write CSV");
    println!("\nCSV written to: {}", csv_path.display());

    // ── Print summary table ──
    let sep = "═".repeat(100);
    println!("\n{sep}");
    println!("  K Threshold → BPE/CR step-change points  (>0.1 BPE drop from previous)");
    println!("{sep}");
    println!(
        "  {:>12}  {:>7}  {:>7}  {:>9}  {:>11}",
        "K_Threshold", "K_BPE", "K_CR", "K_SNR_dB", "K_cos_p95"
    );
    let mut prev_bpe = 16.0f64;
    for &(t, bpe, snr, _nrmse, p95) in &k_results {
        if prev_bpe - bpe > 0.1
            || (t - 1e-6).abs() < 1e-7
            || (t - sweep_thresholds.last().unwrap()).abs() < 1e-7
        {
            let cr = 16.0 / bpe;
            println!(
                "  {:>12.8}  {:>7.3}  {:>6.2}x  {:>9.2}  {:>11.8}",
                t, bpe, cr, snr, p95
            );
        }
        prev_bpe = bpe;
    }

    println!("\n{sep}");
    println!("  V Threshold → BPE/CR step-change points  (>0.1 BPE drop from previous)");
    println!("{sep}");
    println!(
        "  {:>12}  {:>7}  {:>7}  {:>9}  {:>11}",
        "V_Threshold", "V_BPE", "V_CR", "V_SNR_dB", "V_cos_p95"
    );
    prev_bpe = 16.0;
    for &(t, bpe, snr, _nrmse, p95) in &v_results {
        if prev_bpe - bpe > 0.1
            || (t - 1e-6).abs() < 1e-7
            || (t - sweep_thresholds.last().unwrap()).abs() < 1e-7
        {
            let cr = 16.0 / bpe;
            println!(
                "  {:>12.8}  {:>7.3}  {:>6.2}x  {:>9.2}  {:>11.8}",
                t, bpe, cr, snr, p95
            );
        }
        prev_bpe = bpe;
    }

    // ── Print combined CR at key (K_thr, V_thr) pairs ──
    println!("\n{sep}");
    println!("  Combined CR heatmap (selected slices)");
    println!("  CR = 16 / ((K_BPE + V_BPE) / 2)");
    println!("{sep}");
    let v_display_step = (coarse_thresholds.len() / 8).max(1);
    let v_display_indices: Vec<usize> = (0..coarse_thresholds.len())
        .step_by(v_display_step)
        .collect();
    print!("  {:>12}", "K_thr \\ V_thr");
    for &vi in &v_display_indices {
        print!("  {:>10.6}", coarse_thresholds[vi]);
    }
    println!();
    let k_display_step = (coarse_thresholds.len() / 12).max(1);
    for (ki, &kt) in coarse_thresholds.iter().enumerate().step_by(k_display_step) {
        print!("  {:>12.8}", kt);
        for &vi in &v_display_indices {
            let combined_bpe = (k_bpe_at[ki] + v_bpe_at[vi]) / 2.0;
            let cr = 16.0 / combined_bpe;
            print!("  {:>10.3}x", cr);
        }
        println!();
    }
    println!("{sep}");
}

#[test]
#[ignore]
pub(super) fn test_reduction_granularity_comparison() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!("kv_selection_tests: dump absent — run test_dump_kv_cache_data first.");
            return;
        }
    };

    let (header, chunks) = load_dump(&path).expect("failed to load dump");
    let elems_per_chunk = header.n_kv_head * header.chunk_size * header.head_dim;
    let blocks_per_chunk = elems_per_chunk / SELECT_BLOCK;
    let blocks_per_head = (header.chunk_size * header.head_dim) / SELECT_BLOCK;

    println!(
        "\nDump: {} layers, {} chunks, {} heads, chunk_size={}, head_dim={}",
        header.num_layers,
        chunks.len(),
        header.n_kv_head,
        header.chunk_size,
        header.head_dim,
    );
    println!(
        "  blocks_per_chunk={blocks_per_chunk}  blocks_per_head={blocks_per_head}  heads={}",
        header.n_kv_head,
    );

    let candidates = level_candidates();

    let sep = "=".repeat(130);
    let sep2 = "-".repeat(130);

    println!("\n{sep}");
    println!(
        "Reduction Granularity Comparison: per-chunk (512 blk) vs per-head (128 blk) worst-case"
    );
    println!("{sep2}");
    println!(
        "  {:>4}  {:>9}  {:>8}   {:>8} {:>8} {:>8}   {:>8} {:>8} {:>8}   {:>8} {:>8} {:>8}",
        "Mode",
        "Tier",
        "Thr",
        "K_ideal",
        "K_chunk",
        "K_head",
        "V_ideal",
        "V_chunk",
        "V_head",
        "CR_ideal",
        "CR_chunk",
        "CR_head",
    );
    println!(
        "  {:>4}  {:>9}  {:>8}   {:>8} {:>8} {:>8}   {:>8} {:>8} {:>8}   {:>8} {:>8} {:>8}",
        "", "", "", "BPE", "BPE", "BPE", "BPE", "BPE", "BPE", "", "", "",
    );
    println!("  {}", "-".repeat(126));

    // Pre-compute all levels to reuse in summary
    #[allow(dead_code)]
    struct LevelResult {
        cr_ideal: f64,
        cr_chunk: f64,
        cr_head: f64,
        k_ideal: f64,
        k_chunk: f64,
        k_head: f64,
        v_ideal: f64,
        v_chunk: f64,
        v_head: f64,
    }
    let mut results = Vec::new();

    for i in 0..10 {
        let k_fmts = collect_block_formats(
            &chunks,
            blocks_per_chunk,
            K_MAGWEIGHT_THRESHOLDS[i],
            &candidates[i].0,
            true,
        );
        let v_fmts = collect_block_formats(
            &chunks,
            blocks_per_chunk,
            V_COSINE_THRESHOLDS_PROPOSED[i],
            &candidates[i].1,
            false,
        );

        let k_ideal: f64 =
            k_fmts.iter().map(|f| f.bits_per_elem() as f64).sum::<f64>() / k_fmts.len() as f64;
        let v_ideal: f64 =
            v_fmts.iter().map(|f| f.bits_per_elem() as f64).sum::<f64>() / v_fmts.len() as f64;

        let k_chunk = reduce_per_chunk(&k_fmts, blocks_per_chunk);
        let v_chunk = reduce_per_chunk(&v_fmts, blocks_per_chunk);
        let k_head = reduce_per_head(&k_fmts, blocks_per_chunk, blocks_per_head);
        let v_head = reduce_per_head(&v_fmts, blocks_per_chunk, blocks_per_head);

        let cr_ideal = 16.0 / ((k_ideal + v_ideal) / 2.0);
        let cr_chunk = 16.0 / ((k_chunk + v_chunk) / 2.0);
        let cr_head = 16.0 / ((k_head + v_head) / 2.0);

        println!(
            "  C{i:<3} {:<9} {:<8.5}   {:>8.3} {:>8.3} {:>8.3}   {:>8.3} {:>8.3} {:>8.3}   {:>7.2}x {:>7.2}x {:>7.2}x",
            LEVEL_TIER[i],
            K_MAGWEIGHT_THRESHOLDS[i],
            k_ideal, k_chunk, k_head,
            v_ideal, v_chunk, v_head,
            cr_ideal, cr_chunk, cr_head,
        );

        results.push(LevelResult {
            cr_ideal,
            cr_chunk,
            cr_head,
            k_ideal,
            k_chunk,
            k_head,
            v_ideal,
            v_chunk,
            v_head,
        });
    }

    // Summary table
    println!("\n{sep2}");
    println!("Summary: CR loss from worst-case reduction vs per-block ideal");
    println!(
        "  {:>4}  {:>9}  {:>10}  {:>10}  {:>10}  {:>12}  {:>12}",
        "Mode", "Tier", "CR_ideal", "CR_chunk", "CR_head", "chunk_loss", "head_loss",
    );
    println!("  {}", "-".repeat(80));

    for i in 0..10 {
        let r = &results[i];
        let chunk_loss_pct = (1.0 - r.cr_chunk / r.cr_ideal) * 100.0;
        let head_loss_pct = (1.0 - r.cr_head / r.cr_ideal) * 100.0;

        println!(
            "  C{i:<3} {:<9}  {:>9.3}x  {:>9.3}x  {:>9.3}x  {:>+10.1}%  {:>+10.1}%",
            LEVEL_TIER[i], r.cr_ideal, r.cr_chunk, r.cr_head, chunk_loss_pct, head_loss_pct,
        );
    }

    // Head recovery = how much of the chunk loss is recovered by going per-head
    println!("\n{sep2}");
    println!("Recovery: how much compression per-head recovers vs per-chunk");
    println!(
        "  {:>4}  {:>9}  {:>10}  {:>10}  {:>12}",
        "Mode", "Tier", "CR_chunk", "CR_head", "recovery",
    );
    println!("  {}", "-".repeat(55));

    for i in 0..10 {
        let r = &results[i];
        let lost = r.cr_ideal - r.cr_chunk;
        let recovered = r.cr_head - r.cr_chunk;
        let recovery_pct = if lost.abs() > 1e-6 {
            (recovered / lost) * 100.0
        } else {
            0.0
        };

        println!(
            "  C{i:<3} {:<9}  {:>9.3}x  {:>9.3}x  {:>+10.1}%",
            LEVEL_TIER[i], r.cr_chunk, r.cr_head, recovery_pct,
        );
    }
    println!("{sep}");
}
