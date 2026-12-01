//! per-level format statistics and the compression mode table.
//!
//! Format-selection statistics over the dump, per-layer cosine distance, and
//! the per-compression-level table (`ComponentStats`, `process_blocks`).

use super::*;

#[test]
#[ignore]
pub(super) fn test_kv_format_selection_statistics() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!(
                "kv_selection_tests: dump file absent, skipping. \
                 Run test_dump_kv_cache_data to generate it."
            );
            return;
        }
    };

    let (header, loaded_chunks) = load_dump(&path).expect("failed to load dump");
    let total_chunks = loaded_chunks.len();
    let chunks = evenly_sampled_chunks(&loaded_chunks, TABLE_SAMPLE_CHUNKS);
    println!(
        "Loaded dump: {} layers, {} kv-heads, chunk_size={}, head_dim={}",
        header.num_layers, header.n_kv_head, header.chunk_size, header.head_dim
    );
    println!(
        "Using representative subset: {} / {} float chunks",
        chunks.len(),
        total_chunks
    );

    let elems = header.n_kv_head * header.chunk_size * header.head_dim;
    let num_blocks_per_chunk = elems / SELECT_BLOCK;

    // For each compression level, count how many K blocks and V blocks would
    // be assigned to each format.
    println!("\n=== Per-compression-level format distribution ===\n");
    println!(
        "{:>4}  {:>32}  {:>32}",
        "C", "K-cache format counts", "V-cache format counts"
    );

    for (level, &threshold) in COSINE_THRESHOLDS.iter().enumerate() {
        let mut k_counts = std::collections::HashMap::<BlockFormat, usize>::new();
        let mut v_counts = std::collections::HashMap::<BlockFormat, usize>::new();
        let mut total_k_blocks = 0usize;
        let mut total_v_blocks = 0usize;

        for chunk in &chunks {
            for b in 0..num_blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;

                if end <= chunk.k.len() {
                    let blk_k: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                    let fmt = select_format(&blk_k, threshold);
                    *k_counts.entry(fmt).or_insert(0) += 1;
                    total_k_blocks += 1;
                }

                if end <= chunk.v.len() {
                    let blk_v: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                    let fmt = select_format(&blk_v, threshold);
                    *v_counts.entry(fmt).or_insert(0) += 1;
                    total_v_blocks += 1;
                }
            }
        }

        let fmt_summary =
            |counts: &std::collections::HashMap<BlockFormat, usize>, total: usize| -> String {
                let formats = [
                    BlockFormat::Q2_0,
                    BlockFormat::Q3_0,
                    BlockFormat::Q4_0,
                    BlockFormat::Q8_0,
                    BlockFormat::F16,
                ];
                formats
                    .iter()
                    .filter_map(|&f| {
                        counts
                            .get(&f)
                            .map(|&n| format!("{}:{:.0}%", f, n as f64 / total as f64 * 100.0))
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };

        println!(
            "C{:1} (thr={:.4})  K[{}]  V[{}]",
            level,
            threshold,
            fmt_summary(&k_counts, total_k_blocks),
            fmt_summary(&v_counts, total_v_blocks),
        );
    }
}

#[test]
#[ignore]
pub(super) fn test_kv_cosine_distance_by_layer() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!(
                "kv_selection_tests: dump file absent, skipping. \
                 Run test_dump_kv_cache_data to generate it."
            );
            return;
        }
    };

    let (header, chunks) = load_dump(&path).expect("failed to load dump");
    let elems = header.n_kv_head * header.chunk_size * header.head_dim;
    let num_blocks_per_chunk = elems / SELECT_BLOCK;

    // Report mean Q8_0 cosine distance per layer to help identify outlier layers.
    println!("\n=== Mean Q8_0 cosine distance per layer ===");
    println!(
        "{:>6}  {:>12}  {:>12}  {:>8}",
        "Layer", "K mean dist", "V mean dist", "Chunks"
    );

    for layer_idx in 0..header.num_layers {
        let layer_chunks: Vec<&ChunkData> =
            chunks.iter().filter(|c| c.layer_idx == layer_idx).collect();

        if layer_chunks.is_empty() {
            continue;
        }

        let mut k_dist_sum = 0.0f64;
        let mut v_dist_sum = 0.0f64;
        let mut count = 0usize;

        for chunk in &layer_chunks {
            for b in 0..num_blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;
                if end > chunk.k.len() || end > chunk.v.len() {
                    break;
                }

                let blk_k: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                let recon_k = round_trip_q8_0(&blk_k);
                k_dist_sum += cosine_distance(&blk_k, &recon_k) as f64;

                let blk_v: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                let recon_v = round_trip_q8_0(&blk_v);
                v_dist_sum += cosine_distance(&blk_v, &recon_v) as f64;

                count += 1;
            }
        }

        if count > 0 {
            println!(
                "{:>6}  {:>12.6}  {:>12.6}  {:>8}",
                layer_idx,
                k_dist_sum / count as f64,
                v_dist_sum / count as f64,
                layer_chunks.len(),
            );
        }
    }
}

// Comprehensive compression-mode analysis table

/// Accumulated statistics for one component (K or V) at one compression level.
pub(super) struct ComponentStats {
    /// Block counts by format, indexed by `BlockFormat::table_index()`.
    pub(super) fmt_counts: [usize; 23],
    /// Sum of bits-per-element over all blocks.
    pub(super) bpe_sum: f64,
    /// Sum of cosine distances.
    pub(super) cos_sum: f64,
    /// All per-block cosine distances (used for percentile reporting).
    pub(super) cos_dists: Vec<f32>,
    /// Aggregate signal energy: Σ x².
    pub(super) sig: f64,
    /// Aggregate noise energy: Σ (x − x̂)².
    pub(super) noise: f64,
    /// Maximum cosine distance seen across all blocks.
    pub(super) max_cos: f32,
    /// Total number of blocks processed.
    pub(super) n_blocks: usize,
}

impl ComponentStats {
    pub(super) fn new() -> Self {
        Self {
            fmt_counts: [0; 23],
            bpe_sum: 0.0,
            cos_sum: 0.0,
            cos_dists: Vec::new(),
            sig: 0.0,
            noise: 0.0,
            max_cos: 0.0,
            n_blocks: 0,
        }
    }

    /// 95th-percentile cosine distance across all processed blocks.
    pub(super) fn p95_cos(&self) -> f64 {
        if self.cos_dists.is_empty() {
            return 0.0;
        }
        let mut s = self.cos_dists.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((s.len() as f64 * 0.95) as usize).min(s.len() - 1);
        s[idx] as f64
    }
}

pub(super) fn process_blocks(blocks: &[[f32; SELECT_BLOCK]], threshold: f32) -> ComponentStats {
    let mut s = ComponentStats::new();
    for blk in blocks {
        let fmt = select_format(blk, threshold);
        s.fmt_counts[fmt.table_index()] += 1;
        s.bpe_sum += fmt.bits_per_elem() as f64;
        let recon = fmt.apply_quant(blk, false);
        let cd = cosine_distance(blk, &recon);
        s.cos_sum += cd as f64;
        s.cos_dists.push(cd);
        s.max_cos = s.max_cos.max(cd);
        for (&x, &xh) in blk.iter().zip(recon.iter()) {
            s.sig += (x as f64) * (x as f64);
            s.noise += ((x - xh) as f64) * ((x - xh) as f64);
        }
        s.n_blocks += 1;
    }
    s
}

/// Comprehensive per-compression-level analysis table.
///
/// Produces two tables suitable for academic publication:
///   Table 1 — Format selection distribution and effective compression ratio
///   Table 2 — Quality metrics: mean cosine distance, aggregate SNR (dB), NRMSE
///
/// Run with:
///   cargo test --release --lib --package candle-nn \
///     kv_selection_tests::test_compression_mode_table -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_compression_mode_table() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!(
                "kv_selection_tests: dump file absent, skipping. \
                 Run test_dump_kv_cache_data to generate it."
            );
            return;
        }
    };

    let (header, loaded_chunks) = load_dump(&path).expect("failed to load dump");
    let total_chunks = loaded_chunks.len();
    let chunks = evenly_sampled_chunks(&loaded_chunks, TABLE_SAMPLE_CHUNKS);
    println!(
        "Using representative subset: {} / {} float chunks",
        chunks.len(),
        total_chunks
    );
    let elems_per_chunk = header.n_kv_head * header.chunk_size * header.head_dim;
    let num_blocks_per_chunk = elems_per_chunk / SELECT_BLOCK;

    // Collect all K and V 32-element sub-blocks once.
    let mut k_blocks: Vec<[f32; SELECT_BLOCK]> = Vec::new();
    let mut v_blocks: Vec<[f32; SELECT_BLOCK]> = Vec::new();
    for chunk in &chunks {
        for b in 0..num_blocks_per_chunk {
            let s = b * SELECT_BLOCK;
            let e = s + SELECT_BLOCK;
            if e <= chunk.k.len() {
                k_blocks.push(chunk.k[s..e].try_into().unwrap());
            }
            if e <= chunk.v.len() {
                v_blocks.push(chunk.v[s..e].try_into().unwrap());
            }
        }
    }

    let n_k = k_blocks.len() as f64;
    let n_v = v_blocks.len() as f64;

    // Compute stats for every level.
    let level_stats: Vec<(ComponentStats, ComponentStats)> =
        cpu_parallel_kernel_map(&COSINE_THRESHOLDS, |threshold| {
            (
                process_blocks(&k_blocks, threshold),
                process_blocks(&v_blocks, threshold),
            )
        });

    // ─── Header ───────────────────────────────────────────────────────────────
    let sep = "=".repeat(115);
    println!("\n{sep}");
    println!("Adaptive KV-Cache Compression: Selection Analysis");
    println!(
        "  {layers} layers × {chunks} chunks × {blocks} 32-elem sub-blocks/chunk  \
         |  {nk} K-blocks  {nv} V-blocks",
        layers = header.num_layers,
        chunks = chunks.len() / header.num_layers,
        blocks = num_blocks_per_chunk,
        nk = k_blocks.len(),
        nv = v_blocks.len(),
    );
    println!(
        "  Selection: cosine-distance threshold scan Q2→Q3→Q4→Q8→BF16→F16 (mirrors CUDA kernel)"
    );
    println!("{sep}");

    // ─── Table 1: Format Distribution ─────────────────────────────────────────
    println!("\nTable 1 — Format selection distribution and effective compression ratio");
    println!("  BPE = mean bits/element (K+V combined)  |  CR = compression ratio vs F16 (16 bpe)");
    println!("  Format columns indexed by table_index: Q0 Q1S Q2S Q2_0 Q2A Q2_1 Q3_0 Q3_1 Q4_0 Q4_1 Q4K Q8_0 Q8_1 Q8K BF16 F16");
    println!();
    // Column labels for the 16 formats
    let fmt_labels = [
        "Q0", "Q1S", "Q2S", "Q20", "Q2A", "Q21", "Q30", "Q31", "Q40", "Q41", "Q4K", "Q80", "Q81",
        "Q8K", "BF", "F16",
    ];
    let mut hdr1 = format!("  {:<5} {:<8} ", "Mode", "Thr");
    for l in &fmt_labels {
        hdr1 += &format!(" K{:<3}", l);
    }
    hdr1 += " ";
    for l in &fmt_labels {
        hdr1 += &format!(" V{:<3}", l);
    }
    hdr1 += &format!("  {:>6}  {:>5}", "BPE", "CR");
    println!("{hdr1}");
    println!("  {}", "-".repeat(hdr1.len() - 2));

    for (level, (k, v)) in level_stats.iter().enumerate() {
        let eff_bpe = (k.bpe_sum + v.bpe_sum) / (n_k + n_v);
        let cr = 16.0 / eff_bpe;
        let kp: Vec<f64> = k
            .fmt_counts
            .iter()
            .map(|&c| c as f64 / n_k * 100.0)
            .collect();
        let vp: Vec<f64> = v
            .fmt_counts
            .iter()
            .map(|&c| c as f64 / n_v * 100.0)
            .collect();
        let mut line = format!("  C{level:<4} {:<8.4} ", COSINE_THRESHOLDS[level]);
        for p in &kp {
            line += &format!(" {:>4.1}", p);
        }
        line += " ";
        for p in &vp {
            line += &format!(" {:>4.1}", p);
        }
        line += &format!("  {:>6.2}  {:>4.2}×", eff_bpe, cr);
        println!("{line}");
    }

    // ─── Table 2: Quality Metrics ─────────────────────────────────────────────
    println!();
    println!("Table 2 — Quality metrics (aggregate over all blocks at each compression level)");
    println!("  SNR  = 10·log₁₀(Σx²/Σ(x−x̂)²)  |  NRMSE = √(Σ(x−x̂)²/Σx²) = 1/√SNR_linear");
    println!("  cos_μ = mean cosine distance  |  p95 = 95th-percentile cosine distance per block");
    println!("  p95 is preferred over mean (zero-pad floor skews mean) and max (max = threshold).");
    println!();
    let hdr2 = format!(
        "  {:<5} {:<8}  {:>10}  {:>8}  {:>8}  {:>8}    {:>10}  {:>8}  {:>8}  {:>8}  {:>10}",
        "Mode",
        "Thr",
        "K_cos_μ",
        "K_p95",
        "K_SNR_dB",
        "K_NRMSE",
        "V_cos_μ",
        "V_p95",
        "V_SNR_dB",
        "V_NRMSE",
        "MaxCosDist",
    );
    println!("{hdr2}");
    println!("  {}", "-".repeat(hdr2.len() - 2));

    for (level, (k, v)) in level_stats.iter().enumerate() {
        let k_cos_mean = k.cos_sum / n_k;
        let v_cos_mean = v.cos_sum / n_v;

        let snr_db = |sig: f64, noise: f64| -> f64 {
            if noise > 1e-30 {
                10.0 * (sig / noise).log10()
            } else {
                f64::INFINITY
            }
        };
        let nrmse = |sig: f64, noise: f64| -> f64 {
            if sig > 1e-30 {
                (noise / sig).sqrt()
            } else {
                0.0
            }
        };

        let k_snr = snr_db(k.sig, k.noise);
        let v_snr = snr_db(v.sig, v.noise);
        let k_nr = nrmse(k.sig, k.noise);
        let v_nr = nrmse(v.sig, v.noise);
        let max_cd = k.max_cos.max(v.max_cos);

        let fmt_snr = |x: f64| -> String {
            if x.is_infinite() {
                "    ∞".to_string()
            } else {
                format!("{x:>8.2}")
            }
        };
        println!(
            "  C{level:<4} {thr:<8.4}  {kcos:>10.6}  {kp95:>8.6}  {ksnr}  {knr:>8.5}    {vcos:>10.6}  {vp95:>8.6}  {vsnr}  {vnr:>8.5}  {mc:>10.6}",
            level=level, thr=COSINE_THRESHOLDS[level],
            kcos=k_cos_mean, kp95=k.p95_cos(), ksnr=fmt_snr(k_snr), knr=k_nr,
            vcos=v_cos_mean, vp95=v.p95_cos(), vsnr=fmt_snr(v_snr), vnr=v_nr,
            mc=max_cd,
        );
    }

    // ─── F16 baseline row for reference ────────────────────────────────────────
    println!();
    println!("  F16 baseline:  BPE=16.0  CR=1.00×  SNR=∞ dB  NRMSE=0  cos_μ=0  (reference)");
    println!("{sep}");
}
