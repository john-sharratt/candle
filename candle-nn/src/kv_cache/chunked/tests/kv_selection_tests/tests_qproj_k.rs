//! the Q-subspace-projected K selection over the dump.
//!
//! Selects K formats by Q-subspace-projected error and compares them with
//! plain selection at each level.

use super::*;

/// Q-subspace-projected K format selection.
///
/// This test:
/// 1. Builds the Q subspace (top-k PCA) per layer per head from the R16 dump
/// 2. Uses Q-projected K error for format selection
/// 3. Sweeps threshold levels and generates format distribution tables
/// 4. Outputs K and compression ratio tables
///
/// Run with:
///   cargo test --release --lib --package candle-nn \
///     kv_selection_tests::test_qproj_k_format_selection -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_qproj_k_format_selection() {
    let path = match r16_dump_path() {
        Some(p) => p,
        None => {
            println!("test_qproj_k_format_selection: R16 dump absent — run test_dump_r16_kvq_data first.");
            return;
        }
    };

    let (header, chunks) = load_dump(&path).expect("failed to load R16 dump");
    println!(
        "Loaded R16 dump: {} layers, {} kv_heads, head_dim={}, chunk_size={}, {} chunks",
        header.num_layers,
        header.n_kv_head,
        header.head_dim,
        header.chunk_size,
        chunks.len()
    );

    let head_dim = header.head_dim; // 128
    let chunk_size = header.chunk_size; // 32
    let n_kv_head = header.n_kv_head; // 4
    let num_layers = header.num_layers; // 48
    let subspace_k: usize = 30; // number of principal components

    // ── Step 1: Build Q subspace per (layer, head) ──────────────────────────
    println!("\nBuilding Q subspace ({subspace_k} PCs per layer×head)...");

    // Collect Q vectors: for each (layer, head), collect all Q row vectors (head_dim floats each).
    // In the dump, Q is [n_kv_head, chunk_size, head_dim] per chunk.
    // Each token in a chunk contributes one Q vector per head.
    let mut q_vecs_by_lh: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_layers * n_kv_head];

    for chunk in &chunks {
        let q = match &chunk.q {
            Some(q) => q,
            None => continue,
        };
        let layer = chunk.layer_idx;
        for h in 0..n_kv_head {
            for t in 0..chunk_size {
                let offset = h * chunk_size * head_dim + t * head_dim;
                if offset + head_dim > q.len() {
                    break;
                }
                let qv: Vec<f32> = q[offset..offset + head_dim].to_vec();
                // Skip zero vectors (padding)
                if qv.iter().all(|&x| x == 0.0) {
                    continue;
                }
                q_vecs_by_lh[layer * n_kv_head + h].push(qv);
            }
        }
    }

    // Compute subspace for each (layer, head).
    let mut subspaces: Vec<Vec<f32>> = Vec::with_capacity(num_layers * n_kv_head);
    for lh in 0..num_layers * n_kv_head {
        let sub = compute_q_subspace(&q_vecs_by_lh[lh], head_dim, subspace_k);
        subspaces.push(sub);
    }
    // Free Q vectors
    drop(q_vecs_by_lh);

    // Report subspace energy
    println!(
        "Q subspaces built for {} layer×head pairs.",
        subspaces.len()
    );

    // ── Step 2: Profile Q-projected error for every K block × every format ──
    //
    // For each K sub-block, compute the Q-projected error at each quantisation
    // format.  This gives us the empirical error CDF per format, from which we
    // derive thresholds that produce the desired compression curve.

    println!("\nProfiling Q-projected errors across all K blocks and formats...");

    // Formats in ladder order (most aggressive → least).
    let profile_fmts = [
        BlockFormat::Q2_0,
        BlockFormat::Q3_0,
        BlockFormat::Q4_0,
        BlockFormat::Q4_1,
        BlockFormat::Q4_KS,
        BlockFormat::Q8_0,
        BlockFormat::Q8_1,
        BlockFormat::Q8_KS,
        BlockFormat::BF16,
    ];
    let n_fmts = profile_fmts.len();
    let num_sub_blocks = head_dim / SELECT_BLOCK; // 128/32 = 4

    // Collect per-format error for every K sub-block.
    let mut errors_by_fmt: Vec<Vec<f32>> = vec![Vec::new(); n_fmts];

    for chunk in &chunks {
        let layer = chunk.layer_idx;
        for h in 0..n_kv_head {
            let lh = layer * n_kv_head + h;
            let q_hat = &subspaces[lh];

            for t in 0..chunk_size {
                let k_offset = h * chunk_size * head_dim + t * head_dim;
                if k_offset + head_dim > chunk.k.len() {
                    break;
                }
                let k_full = &chunk.k[k_offset..k_offset + head_dim];

                for b in 0..num_sub_blocks {
                    let start = b * SELECT_BLOCK;
                    let blk: [f32; SELECT_BLOCK] =
                        k_full[start..start + SELECT_BLOCK].try_into().unwrap();

                    for (fi, &fmt) in profile_fmts.iter().enumerate() {
                        let recon = fmt.apply_quant(&blk);
                        let err = q_projected_block_error(
                            q_hat, subspace_k, head_dim, &blk, &recon, start,
                        );
                        errors_by_fmt[fi].push(err);
                    }
                }
            }
        }
    }

    let n_blocks = errors_by_fmt[0].len();
    println!(
        "Profiled {} K sub-blocks × {} formats = {} measurements.",
        n_blocks,
        n_fmts,
        n_blocks * n_fmts
    );

    // ── Relevance profiling: ‖Q̂·K_block‖² / ‖K_block‖² per sub-block ──────
    let mut block_relevances: Vec<f32> = Vec::with_capacity(n_blocks);
    for chunk in &chunks {
        let layer = chunk.layer_idx;
        for h in 0..n_kv_head {
            let lh = layer * n_kv_head + h;
            let q_hat = &subspaces[lh];

            for t in 0..chunk_size {
                let k_offset = h * chunk_size * head_dim + t * head_dim;
                if k_offset + head_dim > chunk.k.len() {
                    break;
                }
                let k_full = &chunk.k[k_offset..k_offset + head_dim];

                for b in 0..num_sub_blocks {
                    let start = b * SELECT_BLOCK;
                    let blk = &k_full[start..start + SELECT_BLOCK];
                    let k_energy: f64 = blk.iter().map(|&x| (x as f64) * (x as f64)).sum();
                    let mut qk_energy = 0.0f64;
                    for pc in 0..subspace_k {
                        let row =
                            &q_hat[pc * head_dim + start..pc * head_dim + start + SELECT_BLOCK];
                        let dot: f64 = row
                            .iter()
                            .zip(blk.iter())
                            .map(|(&q, &k)| q as f64 * k as f64)
                            .sum();
                        qk_energy += dot * dot;
                    }
                    let rel = if k_energy > 0.0 {
                        (qk_energy / k_energy) as f32
                    } else {
                        0.0
                    };
                    block_relevances.push(rel);
                }
            }
        }
    }
    block_relevances.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let pctile_f32 = |v: &[f32], p: f64| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() as f64 * p) as usize).min(v.len() - 1);
        v[idx]
    };
    let rel_pcts = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99];

    println!(
        "\nBlock-level relevance (‖Q̂·K_block‖²/‖K_block‖²) across {} blocks:",
        block_relevances.len()
    );
    print!("  ");
    for &p in &rel_pcts {
        print!(
            "p{:02}={:.4}  ",
            (p * 100.0) as u32,
            pctile_f32(&block_relevances, p)
        );
    }
    println!();

    // ── Relevance histogram ────────────────────────────────────────────────
    // 20 bins from 0.0–1.0, each 0.05 wide.
    let n_bins = 20usize;
    let bin_width = 1.0f32 / n_bins as f32;
    let mut hist = vec![0usize; n_bins];
    for &r in &block_relevances {
        let bin = ((r / bin_width) as usize).min(n_bins - 1);
        hist[bin] += 1;
    }
    let total = block_relevances.len() as f64;
    let max_count = *hist.iter().max().unwrap_or(&1) as f64;

    println!(
        "\n--- Relevance histogram ({} blocks, {} bins of {:.2}) ---",
        block_relevances.len(),
        n_bins,
        bin_width
    );
    println!(
        "  {:>10}  {:>8}  {:>6}  {:>6}  {}",
        "Bin", "Count", "%", "Cum%", "Bar"
    );
    println!("  {}", "-".repeat(70));
    let mut cumulative = 0usize;
    for i in 0..n_bins {
        cumulative += hist[i];
        let pct = hist[i] as f64 / total * 100.0;
        let cum_pct = cumulative as f64 / total * 100.0;
        let bar_len = (hist[i] as f64 / max_count * 40.0).round() as usize;
        let bar: String = "█".repeat(bar_len);
        println!(
            "  [{:>4.2},{:>4.2})  {:>8}  {:>5.1}%  {:>5.1}%  {}",
            i as f32 * bin_width,
            (i + 1) as f32 * bin_width,
            hist[i],
            pct,
            cum_pct,
            bar
        );
    }

    // Relevance thresholds from histogram:
    // Low  = 0.20 — left tail, blocks where < 20% of energy is in Q subspace (3.3% of blocks)
    // High = 0.95 — right tail, attention sinks with > 95% Q-projected energy (5.1% of blocks)
    let rel_lo = 0.20f32;
    let rel_hi = 0.95f32;
    let cnt_lo = block_relevances.iter().filter(|&&r| r < rel_lo).count();
    let cnt_hi = block_relevances.iter().filter(|&&r| r > rel_hi).count();
    println!("\nRelevance thresholds (from histogram):");
    println!(
        "  LOW  = {rel_lo:.2}  — blocks below: {cnt_lo} ({:.1}%)",
        cnt_lo as f64 / total * 100.0
    );
    println!(
        "  HIGH = {rel_hi:.2}  — blocks above: {cnt_hi} ({:.1}%)",
        cnt_hi as f64 / total * 100.0
    );

    // ── V cosine distance profiling per format ──────────────────────────────
    // Profile V sub-blocks across all formats to get empirical error CDFs,
    // then auto-derive V thresholds the same way we do for K.
    println!("\nProfiling V cosine distance across all V blocks and formats...");

    // V candidate formats (subset — skip F16 since V uses BF16 as max)
    let v_profile_fmts = [
        BlockFormat::Q2_0,
        BlockFormat::Q3_0,
        BlockFormat::Q4_0,
        BlockFormat::Q4_1,
        BlockFormat::Q4_KS,
        BlockFormat::Q8_0,
        BlockFormat::Q8_1,
        BlockFormat::Q8_KS,
        BlockFormat::BF16,
    ];
    let v_n_fmts = v_profile_fmts.len();
    let mut v_errors_by_fmt: Vec<Vec<f32>> = vec![Vec::new(); v_n_fmts];

    for chunk in &chunks {
        for h in 0..n_kv_head {
            for t in 0..chunk_size {
                let v_offset = h * chunk_size * head_dim + t * head_dim;
                if v_offset + head_dim > chunk.v.len() {
                    break;
                }
                for b in 0..num_sub_blocks {
                    let start = v_offset + b * SELECT_BLOCK;
                    let end = start + SELECT_BLOCK;
                    if end > chunk.v.len() {
                        break;
                    }
                    let blk: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();

                    for (fi, &fmt) in v_profile_fmts.iter().enumerate() {
                        let recon = fmt.apply_quant(&blk);
                        let dist = cosine_distance(&blk, &recon);
                        v_errors_by_fmt[fi].push(dist);
                    }
                }
            }
        }
    }
    let v_n_blocks = v_errors_by_fmt[0].len();
    println!(
        "Profiled {} V sub-blocks × {} formats = {} measurements.",
        v_n_blocks,
        v_n_fmts,
        v_n_blocks * v_n_fmts
    );

    // Sort V errors for percentile computation.
    for errs in v_errors_by_fmt.iter_mut() {
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }

    // ── Table A-V: V cosine distance percentiles per format ─────────────────
    let pctile_v = |v: &[f32], p: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() as f64 * p) as usize).min(v.len() - 1);
        v[idx] as f64
    };
    println!(
        "\n--- V cosine distance percentiles per format ({} blocks) ---",
        v_n_blocks
    );
    println!(
        "  {:<6}  {:>5}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}",
        "Format", "BPE", "p25", "p50", "p75", "p90", "p95", "p99", "max"
    );
    println!("  {}", "-".repeat(100));
    for (fi, &fmt) in v_profile_fmts.iter().enumerate() {
        let e = &v_errors_by_fmt[fi];
        println!("  {:<6}  {:>5.1}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}",
            fmt, fmt.bits_per_elem(),
            pctile_v(e, 0.25), pctile_v(e, 0.50), pctile_v(e, 0.75),
            pctile_v(e, 0.90), pctile_v(e, 0.95), pctile_v(e, 0.99),
            *e.last().unwrap_or(&0.0) as f64);
    }

    // Auto-derive V cosine distance thresholds from CDFs.
    // Strategy: match K's CDF approach — anchor to format error percentiles.
    let v_fmt_idx =
        |f: BlockFormat| -> usize { v_profile_fmts.iter().position(|&x| x == f).unwrap() };
    let v_auto_thresholds: [f32; 10] = [
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q8_0)], 0.05) as f32, // C0 — Q8 p05
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q8_0)], 0.50) as f32, // C1 — Q8 p50
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q4_1)], 0.25) as f32, // C2 — Q4_1 p25
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q4_0)], 0.25) as f32, // C3 — Q4_0 p25
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q4_0)], 0.50) as f32, // C4 — Q4_0 p50
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q3_0)], 0.25) as f32, // C5 — Q3_0 p25
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q3_0)], 0.50) as f32, // C6 — Q3_0 p50
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q3_0)], 0.50) as f32, // C7 — Q3_0 p50 (same primary, Q2 promo)
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q3_0)], 0.75) as f32, // C8 — Q3_0 p75 (Q2 promo active)
        pctile_v(&v_errors_by_fmt[v_fmt_idx(BlockFormat::Q3_0)], 0.90) as f32, // C9 — Q3_0 p90 (Q2 promo active)
    ];
    let v_derivation = [
        "Q8_0 p05", "Q8_0 p50", "Q4_1 p25", "Q4_0 p25", "Q4_0 p50", "Q3_0 p25", "Q3_0 p50",
        "Q3_0 p50", "Q3_0 p75", "Q3_0 p90",
    ];
    println!("\nAuto-derived V cosine distance thresholds:");
    println!("  {:<5}  {:>12}  {}", "Level", "Primary", "Derivation");
    println!("  {}", "-".repeat(60));
    for i in 0..10 {
        println!(
            "  C{i}     {:>12.6}  {}",
            v_auto_thresholds[i], v_derivation[i]
        );
    }

    // Sort each format's errors for percentile computation.
    for errs in errors_by_fmt.iter_mut() {
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }

    // ── Table A: Error percentiles per format ───────────────────────────────
    let sep = "=".repeat(110);
    println!("\n{sep}");
    println!("Table A — Q-projected error percentiles per format ({n_blocks} blocks)");
    println!("  Format   BPE     p25         p50         p75         p90         p95         p99         max");
    println!("  {}", "-".repeat(100));
    let pctile = |v: &[f32], p: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() as f64 * p) as usize).min(v.len() - 1);
        v[idx] as f64
    };
    for (fi, &fmt) in profile_fmts.iter().enumerate() {
        let e = &errors_by_fmt[fi];
        println!("  {:<6}  {:>5.1}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}",
            fmt, fmt.bits_per_elem(),
            pctile(e, 0.25), pctile(e, 0.50), pctile(e, 0.75),
            pctile(e, 0.90), pctile(e, 0.95), pctile(e, 0.99),
            *e.last().unwrap_or(&0.0) as f64);
    }

    // ── Table B: "What % of blocks pass at threshold T" per format ──────────
    // Pick a set of probe thresholds spanning the observed error range.
    let probes: Vec<f32> = vec![
        0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50,
    ];
    println!("\n{sep}");
    println!("Table B — Fraction of blocks passing threshold (%) per format");
    let mut hdr = format!("  {:>8}", "Thr");
    for &fmt in &profile_fmts {
        hdr += &format!(" {:>6}", format!("{}", fmt));
    }
    println!("{hdr}");
    println!("  {}", "-".repeat(8 + 7 * n_fmts));

    for &thr in &probes {
        let mut line = format!("  {:>8.5}", thr);
        for fi in 0..n_fmts {
            let e = &errors_by_fmt[fi];
            // Binary search for the threshold position.
            let pos = e.partition_point(|&x| x <= thr);
            let pct = pos as f64 / e.len() as f64 * 100.0;
            line += &format!(" {:>6.1}", pct);
        }
        println!("{line}");
    }

    // ── Step 3: Auto-derive thresholds from the error profile ───────────────
    //
    // Strategy: define 10 compression levels by target composition.
    // For each level, pick the threshold at which the cheapest acceptable
    // format passes enough blocks.  The "border" format at each level is
    // the one that should be *dominant* — the threshold is set to its
    // median error (p50), so ~50% of blocks use it and the rest spill to
    // neighbours.
    //
    // Level → border format → threshold = p_target of that format's error CDF
    //
    //   C0: Q8_0 p05  — nearly everything passes Q8_0
    //   C1: Q8_0 p50  — most blocks Q8_0
    //   C2: Q4_1 p25  — Q8_0→Q4_1 transition
    //   C3: Q4_0 p50  — Q4_0 dominant
    //   C4: Q4_0 p90  — nearly all blocks pass Q4_0
    //   C5: Q3_0 p50  — Q3_0 dominant
    //   C6: Q3_0 p75  — Q3_0 heavy
    //   C7: Q3_0 p90  — most blocks pass Q3_0
    //   C8: Q2_0 p50  — Q2_0 dominant
    //   C9: Q2_0 p75  — Q2_0 heavy, but still bounded

    let fmt_idx = |f: BlockFormat| -> usize { profile_fmts.iter().position(|&x| x == f).unwrap() };

    let k_qproj_thresholds: [f32; 10] = [
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q8_0)], 0.05) as f32, // C0
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q8_0)], 0.50) as f32, // C1
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q4_1)], 0.25) as f32, // C2
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q4_0)], 0.50) as f32, // C3
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q4_0)], 0.90) as f32, // C4
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q3_0)], 0.50) as f32, // C5
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q3_0)], 0.75) as f32, // C6
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q3_0)], 0.90) as f32, // C7
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q2_0)], 0.50) as f32, // C8
        pctile(&errors_by_fmt[fmt_idx(BlockFormat::Q2_0)], 0.75) as f32, // C9
    ];

    println!("\n{sep}");
    println!("Auto-derived K Q-projected thresholds (from error CDFs):");
    let derivation = [
        "Q8_0 p05", "Q8_0 p50", "Q4_1 p25", "Q4_0 p50", "Q4_0 p90", "Q3_0 p50", "Q3_0 p75",
        "Q3_0 p90", "Q2_0 p50", "Q2_0 p75",
    ];
    println!("  {:<5}  {:>12}  {}", "Level", "Threshold", "Derivation");
    println!("  {}", "-".repeat(40));
    for i in 0..10 {
        println!(
            "  C{i}     {:>12.6}  {}",
            k_qproj_thresholds[i], derivation[i]
        );
    }

    // ── Step 4: Sweep levels and collect stats ──────────────────────────────
    // Two-sided relevance thresholds derived from data above
    println!(
        "\nSweeping {} auto-derived threshold levels (rel_lo={rel_lo:.4}, rel_hi={rel_hi:.4})...",
        k_qproj_thresholds.len()
    );

    struct LevelStats {
        k_counts: [usize; 16],
        v_counts: [usize; 16],
        k_total: usize,
        v_total: usize,
        k_bpe_sum: f64,
        v_bpe_sum: f64,
        k_snr_sum: f64,     // sum of -10·log10(err) for K blocks with err > 0
        k_snr_count: usize, // number of K blocks with err > 0
        k_zero_err: usize,  // K blocks with err == 0 (infinite SNR)
        v_snr_sum: f64,
        v_snr_count: usize,
        v_zero_err: usize,
        k_skip_lo: usize, // blocks fast-tracked to Q2_0 (Q-invisible)
        k_skip_hi: usize, // blocks fast-tracked to best format (attention sinks)
    }

    let mut all_levels: Vec<LevelStats> = Vec::new();

    for (level_idx, &k_thr) in k_qproj_thresholds.iter().enumerate() {
        let v_thr = v_auto_thresholds[level_idx];

        // Sink format: F16 for C0–C5, Q8_0 for C6–C9
        let sink_fmt = if level_idx >= 6 {
            BlockFormat::Q8_0
        } else {
            BlockFormat::F16
        };

        // V max format cap: BF16 for C0–C2, Q8_0 for C3–C6, Q4_0 for C7–C9
        let v_max_bpe: f64 = if level_idx >= 7 {
            BlockFormat::Q4_0.bits_per_elem() as f64
        } else if level_idx >= 3 {
            BlockFormat::Q8_0.bits_per_elem() as f64
        } else {
            BlockFormat::BF16.bits_per_elem() as f64
        };

        let mut ls = LevelStats {
            k_counts: [0; 16],
            v_counts: [0; 16],
            k_total: 0,
            v_total: 0,
            k_bpe_sum: 0.0,
            v_bpe_sum: 0.0,
            k_snr_sum: 0.0,
            k_snr_count: 0,
            k_zero_err: 0,
            v_snr_sum: 0.0,
            v_snr_count: 0,
            v_zero_err: 0,
            k_skip_lo: 0,
            k_skip_hi: 0,
        };

        for chunk in &chunks {
            let layer = chunk.layer_idx;

            for h in 0..n_kv_head {
                let lh = layer * n_kv_head + h;
                let q_hat = &subspaces[lh];

                for t in 0..chunk_size {
                    let k_offset = h * chunk_size * head_dim + t * head_dim;
                    if k_offset + head_dim > chunk.k.len() {
                        break;
                    }
                    let k_full = &chunk.k[k_offset..k_offset + head_dim];

                    // K format selection: Q-projected metric across all sub-blocks
                    let (k_formats, k_errors, slo, shi) = select_formats_k_qproj_with_errors(
                        k_full, q_hat, subspace_k, k_thr, rel_lo, rel_hi, sink_fmt,
                    );
                    ls.k_skip_lo += slo;
                    ls.k_skip_hi += shi;
                    for (idx, &fmt) in k_formats.iter().enumerate() {
                        ls.k_counts[fmt.table_index()] += 1;
                        ls.k_bpe_sum += fmt.bits_per_elem() as f64;
                        ls.k_total += 1;
                        let err = k_errors[idx] as f64;
                        if err > 0.0 {
                            ls.k_snr_sum += -10.0 * err.log10();
                            ls.k_snr_count += 1;
                        } else {
                            ls.k_zero_err += 1;
                        }
                    }

                    // V format selection: cosine distance (unchanged from existing)
                    let v_offset = h * chunk_size * head_dim + t * head_dim;
                    if v_offset + head_dim > chunk.v.len() {
                        continue;
                    }
                    for b in 0..num_sub_blocks {
                        let start = v_offset + b * SELECT_BLOCK;
                        let end = start + SELECT_BLOCK;
                        if end > chunk.v.len() {
                            break;
                        }
                        let blk: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                        let (mut fmt, v_err) = select_format_with_error(&blk, v_thr);
                        // Cap V format to level-dependent maximum
                        if fmt.bits_per_elem() as f64 > v_max_bpe {
                            // Find the most expensive format within the cap
                            let mut best_capped = BlockFormat::Q2_0;
                            for &(cf, _) in CANDIDATES {
                                if cf.bits_per_elem() as f64 <= v_max_bpe
                                    && cf.bits_per_elem() >= best_capped.bits_per_elem()
                                {
                                    best_capped = cf;
                                }
                            }
                            fmt = best_capped;
                        }
                        ls.v_counts[fmt.table_index()] += 1;
                        ls.v_bpe_sum += fmt.bits_per_elem() as f64;
                        ls.v_total += 1;
                        let ve = v_err as f64;
                        if ve > 0.0 {
                            ls.v_snr_sum += -10.0 * ve.log10();
                            ls.v_snr_count += 1;
                        } else {
                            ls.v_zero_err += 1;
                        }
                    }
                }
            }
        }

        let k_bpe = if ls.k_total > 0 {
            ls.k_bpe_sum / ls.k_total as f64
        } else {
            16.0
        };
        let v_bpe = if ls.v_total > 0 {
            ls.v_bpe_sum / ls.v_total as f64
        } else {
            16.0
        };
        let cr = 16.0 / ((k_bpe + v_bpe) / 2.0);
        let lo_pct = ls.k_skip_lo as f64 / ls.k_total.max(1) as f64 * 100.0;
        let hi_pct = ls.k_skip_hi as f64 / ls.k_total.max(1) as f64 * 100.0;
        println!("  C{level_idx}: K_bpe={k_bpe:.3}, V_bpe={v_bpe:.3}, CR={cr:.2}x  (skip_lo={:.1}%, skip_hi={:.1}%)",
            lo_pct, hi_pct);

        all_levels.push(ls);
    }

    // ── Table 1: K cache format distribution ────────────────────────────────
    println!("\n{sep}");
    println!("Q-Subspace-Projected K Format Selection  (subspace_k={subspace_k}, auto-derived thresholds)");
    println!(
        "  {} layers, {} kv_heads, head_dim={}, chunk_size={}",
        num_layers, n_kv_head, head_dim, chunk_size
    );
    println!("  K metric: ||Q̂·(K-K̂)||² / ||Q̂·K||²   V metric: cosine distance (unchanged)");

    println!("\n--- K cache format distribution (%) ---");
    println!("  {:<5} {:>10}  {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  {:>6} {:>6}",
        "Level", "Thr", "Q0", "Q1S", "Q2S", "Q20", "Q2A", "Q21", "Q30", "Q31", "Q40", "Q41", "Q4K", "Q80", "Q81", "Q8K", "BF", "F16", "BPE", "CR_K");
    println!("  {}", "-".repeat(120));

    for (i, ls) in all_levels.iter().enumerate() {
        let pct = |idx: usize| -> f64 {
            if ls.k_total > 0 {
                ls.k_counts[idx] as f64 / ls.k_total as f64 * 100.0
            } else {
                0.0
            }
        };
        let k_bpe = if ls.k_total > 0 {
            ls.k_bpe_sum / ls.k_total as f64
        } else {
            16.0
        };
        let k_cr = 16.0 / k_bpe;
        let mut line = format!("  C{i:<3} {:>10.6} ", k_qproj_thresholds[i]);
        for j in 0..16 {
            let p = pct(j);
            if p < 0.5 {
                line += &format!(" {:>4}", "—");
            } else {
                line += &format!(" {:>4.0}", p);
            }
        }
        line += &format!("  {:>6.3} {:>5.2}x", k_bpe, k_cr);
        println!("{line}");
    }

    // ── Table 2: V cache format distribution ────────────────────────────────
    println!("\n--- V cache format distribution (%) ---");
    println!("  {:<5} {:>10}  {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  {:>6} {:>6}",
        "Level", "Thr", "Q0", "Q1S", "Q2S", "Q20", "Q2A", "Q21", "Q30", "Q31", "Q40", "Q41", "Q4K", "Q80", "Q81", "Q8K", "BF", "F16", "BPE", "CR_V");
    println!("  {}", "-".repeat(120));

    for (i, ls) in all_levels.iter().enumerate() {
        let pct = |idx: usize| -> f64 {
            if ls.v_total > 0 {
                ls.v_counts[idx] as f64 / ls.v_total as f64 * 100.0
            } else {
                0.0
            }
        };
        let v_bpe = if ls.v_total > 0 {
            ls.v_bpe_sum / ls.v_total as f64
        } else {
            16.0
        };
        let v_cr = 16.0 / v_bpe;
        let mut line = format!("  C{i:<3} {:>10.6} ", v_auto_thresholds[i]);
        for j in 0..16 {
            let p = pct(j);
            if p < 0.5 {
                line += &format!(" {:>4}", "—");
            } else {
                line += &format!(" {:>4.0}", p);
            }
        }
        line += &format!("  {:>6.3} {:>5.2}x", v_bpe, v_cr);
        println!("{line}");
    }

    // ── Table 3: Combined compression ratios with SNR ─────────────────────
    println!("\n--- Compression ratio and SNR summary ---");
    println!(
        "  {:<5}  {:>10}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}  {:>8}  {:>8}  {:>8}",
        "Level", "K_Thr", "K_BPE", "V_BPE", "Avg_BPE", "CR", "vs_F16", "K_SNR", "V_SNR", "Avg_SNR"
    );
    println!("  {}", "-".repeat(96));

    for (i, ls) in all_levels.iter().enumerate() {
        let k_bpe = if ls.k_total > 0 {
            ls.k_bpe_sum / ls.k_total as f64
        } else {
            16.0
        };
        let v_bpe = if ls.v_total > 0 {
            ls.v_bpe_sum / ls.v_total as f64
        } else {
            16.0
        };
        let avg_bpe = (k_bpe + v_bpe) / 2.0;
        let cr = 16.0 / avg_bpe;
        let savings = (1.0 - avg_bpe / 16.0) * 100.0;
        // K SNR: average over blocks with measurable error; zero-error blocks are ∞ dB
        let k_snr_str = if ls.k_snr_count > 0 {
            format!("{:.1} dB", ls.k_snr_sum / ls.k_snr_count as f64)
        } else {
            "∞ dB".to_string()
        };
        let v_snr_str = if ls.v_snr_count > 0 {
            format!("{:.1} dB", ls.v_snr_sum / ls.v_snr_count as f64)
        } else {
            "∞ dB".to_string()
        };
        // Combined average SNR (weighted by block count)
        let total_snr_count = ls.k_snr_count + ls.v_snr_count;
        let avg_snr_str = if total_snr_count > 0 {
            let avg_snr = (ls.k_snr_sum + ls.v_snr_sum) / total_snr_count as f64;
            format!("{:.1} dB", avg_snr)
        } else {
            "∞ dB".to_string()
        };
        println!("  C{i:<3}  {:>10.6}  {:>7.3}  {:>7.3}  {:>7.3}  {:>6.2}x  {:>5.1}%  {:>8}  {:>8}  {:>8}",
            k_qproj_thresholds[i], k_bpe, v_bpe, avg_bpe, cr, savings, k_snr_str, v_snr_str, avg_snr_str);
    }

    // Print SNR detail: how many blocks had zero error (infinite SNR)
    println!("\n--- SNR and relevance-skip detail ---");
    println!(
        "  {:<5}  {:>10}  {:>10}  {:>10}  {:>10}  {:>8}  {:>8}",
        "Level", "K_inf_SNR", "K_finite", "V_inf_SNR", "V_finite", "K_lo_%", "K_hi_%"
    );
    println!("  {}", "-".repeat(72));
    for (i, ls) in all_levels.iter().enumerate() {
        let lo_pct = ls.k_skip_lo as f64 / ls.k_total.max(1) as f64 * 100.0;
        let hi_pct = ls.k_skip_hi as f64 / ls.k_total.max(1) as f64 * 100.0;
        println!(
            "  C{i:<3}  {:>10}  {:>10}  {:>10}  {:>10}  {:>7.1}%  {:>7.1}%",
            ls.k_zero_err, ls.k_snr_count, ls.v_zero_err, ls.v_snr_count, lo_pct, hi_pct
        );
    }

    // ── Table 4: Compression ratios per format ──────────────────────────────
    println!("\n--- Bits per element and compression ratio per format ---");
    let fmts = [
        BlockFormat::Q2_0,
        BlockFormat::Q3_0,
        BlockFormat::Q4_0,
        BlockFormat::Q4_1,
        BlockFormat::Q4_KS,
        BlockFormat::Q8_0,
        BlockFormat::Q8_1,
        BlockFormat::Q8_KS,
        BlockFormat::BF16,
        BlockFormat::F16,
    ];
    println!("  {:<6}  {:>5}  {:>6}", "Format", "BPE", "CR");
    println!("  {}", "-".repeat(20));
    for fmt in &fmts {
        let bpe = fmt.bits_per_elem();
        let cr = 16.0 / bpe;
        println!("  {:<6}  {:>5.1}  {:>5.2}x", fmt, bpe, cr);
    }

    // ── Pasteable threshold constants ───────────────────────────────────────
    println!("\n{sep}");
    println!("// Auto-derived from Q-projected error CDFs:");
    println!("const K_QPROJ_THRESHOLDS: [f32; 10] = [");
    for i in 0..10 {
        println!(
            "    {:.6}, // C{i} — {}",
            k_qproj_thresholds[i], derivation[i]
        );
    }
    println!("];");

    println!("\n{sep}");
    println!("=== Q-Subspace K Format Selection Complete ===");
}
