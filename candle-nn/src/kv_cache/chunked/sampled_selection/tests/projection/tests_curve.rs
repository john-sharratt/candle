//! the proposed compression curve and its per-level statistics.
//!
//! The proposed curve as a test-driven specification for the kernel:
//! `CurveStat` accumulates bits per element, cosine and SNR per level, and
//! `curve_level_stats` compares naive and sink-aware selection;
//! `compute_q_relevance_stats` gives the relevance signal's spread.

use super::*;

/// Returns `(median, spread, is_fallback)` for the relevance signal used during
/// threshold scaling.  `is_fallback = true` when no chunk has Q data and the
/// K-energy proxy is used instead of the real Q·K relevance.  Callers should
/// honour the flag by clamping the IQR multiplier to ≤ 1.0 so that the
/// proxy can only *tighten* the threshold for clearly high-magnitude blocks
/// — never relax it for blocks that look low-magnitude but might still be
/// strongly attended to.
pub(super) fn compute_q_relevance_stats(
    chunks: &[ChunkData],
    blocks_per_chunk: usize,
) -> Option<(f32, f32, bool)> {
    let mut rels = Vec::new();
    let mut is_fallback = false;
    for chunk in chunks {
        if let Some(q) = chunk.q.as_ref() {
            for b in 0..blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;
                if end <= chunk.k.len() && end <= q.len() {
                    let k_blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                    let q_blk: [f32; SELECT_BLOCK] = q[start..end].try_into().unwrap();
                    rels.push(cpu_block_relevance(&k_blk, &q_blk));
                }
            }
        }
    }
    if rels.is_empty() {
        is_fallback = true;
        for chunk in chunks {
            for b in 0..blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;
                if end <= chunk.k.len() {
                    let k_blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                    let energy = k_blk.iter().map(|&x| x * x).sum::<f32>() / SELECT_BLOCK as f32;
                    rels.push(energy);
                }
            }
        }
    }
    if rels.is_empty() {
        return None;
    }
    rels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = rels.len();
    let q1 = rels[(n as f64 * 0.25) as usize];
    let median = rels[(n as f64 * 0.50) as usize];
    let q3 = rels[((n as f64 * 0.75) as usize).min(n - 1)];
    let spread = (q3 - q1) * 2.0 / std::f32::consts::LN_2;
    Some((median, spread, is_fallback))
}

/// Accumulated statistics for the proposed-curve test.
#[derive(Default, Clone)]
pub(super) struct CurveStat {
    pub(super) counts: [usize; 23], // indexed by BlockFormat::table_index()
    pub(super) bpe_sum: f64,
    pub(super) cos_sum: f64,
    pub(super) cos_dists: Vec<f32>, // all per-block cosine distances for percentile reporting
    pub(super) sig: f64,
    pub(super) noise: f64,
    pub(super) max_cos: f32,
    pub(super) n: usize,
}

impl CurveStat {
    pub(super) fn push(&mut self, block: &[f32; SELECT_BLOCK], fmt: BlockFormat) {
        self.counts[fmt.table_index()] += 1;
        self.bpe_sum += fmt.bits_per_elem() as f64;
        let recon = fmt.apply_quant(block, false);
        let cd = cosine_distance(block, &recon);
        self.cos_sum += cd as f64;
        self.cos_dists.push(cd);
        self.max_cos = self.max_cos.max(cd);
        for (&x, &xh) in block.iter().zip(recon.iter()) {
            self.sig += (x as f64) * (x as f64);
            self.noise += ((x - xh) as f64) * ((x - xh) as f64);
        }
        self.n += 1;
    }
    pub(super) fn bpe(&self) -> f64 {
        if self.n > 0 {
            self.bpe_sum / self.n as f64
        } else {
            0.0
        }
    }
    pub(super) fn cos_mu(&self) -> f64 {
        if self.n > 0 {
            self.cos_sum / self.n as f64
        } else {
            0.0
        }
    }
    pub(super) fn snr_db(&self) -> f64 {
        if self.noise > 1e-30 {
            10.0 * (self.sig / self.noise).log10()
        } else {
            f64::INFINITY
        }
    }
    pub(super) fn nrmse(&self) -> f64 {
        if self.sig > 1e-30 {
            (self.noise / self.sig).sqrt()
        } else {
            0.0
        }
    }
    pub(super) fn pct(&self, i: usize) -> f64 {
        if self.n > 0 {
            self.counts[i] as f64 / self.n as f64 * 100.0
        } else {
            0.0
        }
    }
    /// 95th-percentile cosine distance across all processed blocks.
    /// More informative than mean (zero-pad floor skews mean) and max
    /// (max is just the threshold; it carries no distributional information).
    pub(super) fn p95(&self) -> f64 {
        if self.cos_dists.is_empty() {
            return 0.0;
        }
        let mut s = self.cos_dists.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((s.len() as f64 * 0.95) as usize).min(s.len() - 1);
        s[idx] as f64
    }
}

/// Collect naive + sink-aware stats for one threshold level from KV chunk data.
/// Returns [k_naive, v_naive, k_sink, v_sink].
pub(super) fn curve_level_stats(
    chunks: &[ChunkData],
    num_blocks_per_chunk: usize,
    k_threshold: f32,
    v_threshold: f32,
) -> [CurveStat; 4] {
    let mut s: [CurveStat; 4] = Default::default();
    for chunk in chunks {
        for b in 0..num_blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            if end <= chunk.k.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                s[0].push(&blk, select_format(&blk, k_threshold));
                s[2].push(
                    &blk,
                    select_format_sink_aware(&blk, k_threshold, chunk.token_start),
                );
            }
            if end <= chunk.v.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                s[1].push(&blk, select_format(&blk, v_threshold));
                s[3].push(
                    &blk,
                    select_format_sink_aware(&blk, v_threshold, chunk.token_start),
                );
            }
        }
    }
    s
}

/// Proposed compression curve — test-driven specification for the revised CUDA kernel.
///
/// Shows three tables:
///   Table 1 — Naive: format distribution (%) + BPE + CR
///   Table 2 — Sink-aware: same columns + CR penalty for protection
///   Table 3 — Quality: K/V SNR, NRMSE, cos_μ, delta SNR from sink-aware protection
///
/// Prints proposed threshold constants ready to paste into the CUDA kernel.
///
/// Run with:
///   cargo test --release --lib --package candle-nn \
///     kv_selection_tests::test_proposed_compression_curve -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_proposed_compression_curve() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!("kv_selection_tests: dump absent — run test_dump_kv_cache_data first.");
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
    let elems = header.n_kv_head * header.chunk_size * header.head_dim;
    let num_blocks = elems / SELECT_BLOCK;

    let all: Vec<[CurveStat; 4]> = cpu_parallel_kernel_range(11, |i| {
        curve_level_stats(
            &chunks,
            num_blocks,
            K_MAGWEIGHT_THRESHOLDS[i],
            V_COSINE_THRESHOLDS_PROPOSED[i],
        )
    });

    let k_n = |i: usize| &all[i][0];
    let v_n = |i: usize| &all[i][1];
    let k_s = |i: usize| &all[i][2];
    let v_s = |i: usize| &all[i][3];

    let cr_naive = |i: usize| 16.0 / ((k_n(i).bpe() + v_n(i).bpe()) / 2.0);
    let cr_sink = |i: usize| 16.0 / ((k_s(i).bpe() + v_s(i).bpe()) / 2.0);

    let sep = "=".repeat(105);
    let sep80 = "-".repeat(105);

    println!("\n{sep}");
    println!("Proposed KV-Cache Compression Curve  (test-driven — CUDA kernel target)");
    println!(
        "  {} layers  {} chunks total  {} K-blocks  {} V-blocks",
        header.num_layers,
        chunks.len(),
        all[0][0].n,
        all[0][1].n,
    );

    // ── Table 1: Naive selection ──────────────────────────────────────────────
    println!("\n{sep80}");
    println!("Table 1 -- Naive selection: format distribution and compression ratio");
    println!(
        "  NOTE: ~18.8% Q2_0 at every level = zero-pad blocks (tokens 104-127 are\n\
              \x20        genuinely zero; they contribute 0 error and are not attention sinks)."
    );
    println!();
    let h1 = "  Mode  Tier       Thr      KQ0 KQ1S KQ2S KQ20 KQ2A KQ21 KQ30 KQ31 KQ40 KQ41 KQ4K KQ80 KQ81 KQ8K KBFL KF16    VQ0 VQ1S VQ2S VQ20 VQ2A VQ21 VQ30 VQ31 VQ40 VQ41 VQ4K VQ80 VQ81 VQ8K VBFL VF16   BPE      CR";
    println!("{h1}");
    println!("  {}", "-".repeat(h1.len() - 2));
    for i in 0..10 {
        let bpe = (k_n(i).bpe() + v_n(i).bpe()) / 2.0;
        let mut line = format!(
            "  C{i}  {:<9} {:<7.5} ",
            LEVEL_TIER[i], K_MAGWEIGHT_THRESHOLDS[i]
        );
        for j in 0..16 {
            line += &format!(" {:>4.1}", k_n(i).pct(j));
        }
        line += " ";
        for j in 0..16 {
            line += &format!(" {:>4.1}", v_n(i).pct(j));
        }
        line += &format!("  {:>6.3}  {:>5.2}x", bpe, cr_naive(i));
        println!("{line}");
    }

    // ── Table 2: Sink-aware selection ─────────────────────────────────────────
    println!("\n{sep80}");
    println!("Table 2 -- Sink-aware");
    println!("  CR_cost = cr_sink - cr_naive  (negative = slightly lower CR due to protection).");
    println!();
    let h2 = "  Mode  Tier       Thr      KQ0 KQ1S KQ2S KQ20 KQ2A KQ21 KQ30 KQ31 KQ40 KQ41 KQ4K KQ80 KQ81 KQ8K KBFL KF16    VQ0 VQ1S VQ2S VQ20 VQ2A VQ21 VQ30 VQ31 VQ40 VQ41 VQ4K VQ80 VQ81 VQ8K VBFL VF16   BPE      CR   CR_cost";
    println!("{h2}");
    println!("  {}", "-".repeat(h2.len() - 2));
    for i in 0..10 {
        let bpe = (k_s(i).bpe() + v_s(i).bpe()) / 2.0;
        let cost = cr_sink(i) - cr_naive(i);
        let mut line = format!(
            "  C{i}  {:<9} {:<7.5} ",
            LEVEL_TIER[i], K_MAGWEIGHT_THRESHOLDS[i]
        );
        for j in 0..16 {
            line += &format!(" {:>4.1}", k_s(i).pct(j));
        }
        line += " ";
        for j in 0..16 {
            line += &format!(" {:>4.1}", v_s(i).pct(j));
        }
        line += &format!("  {:>6.3}  {:>5.2}x  {:>+6.3}x", bpe, cr_sink(i), cost);
        println!("{line}");
    }

    // ── Table 3: Quality metrics ───────────────────────────────────────────────
    println!("\n{sep80}");
    println!("Table 3 -- Quality metrics (naive selection, all blocks including zero-pad)");
    println!("  SNR     = 10*log10(sum x^2 / sum err^2)  [dB]");
    println!("  NRMSE   = sqrt(sum err^2 / sum x^2 )     [ ]");
    println!(
        "  cos_mu  = mean cosine distance  (reported for reference; skewed by 18.8% zero-pad)"
    );
    println!("  cos_p95 = 95th-percentile cosine distance  (skew-resistant; preferred metric)");
    println!("  dSNR    = SNR(sink-aware) - SNR(naive)  [dB]  gain from sink protection");
    println!();
    let h3 = "  Mode  Tier        K_SNR_dB   K_NRMSE  K_cos_mu   K_cos_p95    V_SNR_dB   V_NRMSE  V_cos_mu   V_cos_p95    dSNR_K";
    println!("{h3}");
    println!("  {}", "-".repeat(h3.len() - 2));
    for i in 0..11 {
        let dk = k_s(i).snr_db() - k_n(i).snr_db();
        let dks = if dk.is_finite() && dk.abs() > 0.001 {
            format!("{:>+8.2}", dk)
        } else {
            "      --".to_string()
        };
        let snr_fmt = |x: f64| {
            if x.is_infinite() {
                "      inf".to_string()
            } else {
                format!("{x:>9.2}")
            }
        };
        println!(
            "  C{i}  {:<9}  {} {:>9.5} {:>9.6} {:>11.6}   {} {:>9.5} {:>9.6} {:>11.6}  {}",
            LEVEL_TIER[i],
            snr_fmt(k_n(i).snr_db()),
            k_n(i).nrmse(),
            k_n(i).cos_mu(),
            k_n(i).p95(),
            snr_fmt(v_n(i).snr_db()),
            v_n(i).nrmse(),
            v_n(i).cos_mu(),
            v_n(i).p95(),
            dks,
        );
    }

    // ── Threshold migration table ──────────────────────────────────────────────
    println!("\n{sep80}");
    let old = [
        0.0001f32, 0.0002, 0.0005, 0.0010, 0.0020, 0.0050, 0.0100, 0.0200, 0.0500, 0.1000,
    ];
    let note = [
        "0.0001->0.000014: below V_mean; most real blocks → BF16 reference",
        "0.0002->0.000035: K_mean<thr<K_p95; ~30% BF16 near-lossless blend",
        "0.0005->0.000065: K_p95<thr<K_max; ~5% BF16 tuned Q8_0",
        "0.0010->0.0025: bridge dead zone, sweet entry",
        "0.0020->0.0050: align with validated sweet core",
        "0.0050->0.0090: even sweet-spot spacing",
        "0.0100->0.0160: sweet ceiling, Q3_0 entering",
        "0.0200->0.0360: raised from 0.033; K_p95=0.030 → p95+0.006 headroom",
        "0.0500->0.0750: Q3_0 heavy compression (unchanged)",
        "0.1000->0.1500: Q2_0 enters non-zero, max CR (unchanged)",
    ];
    println!("Threshold migration:  old COSINE_THRESHOLDS  ->  K_MAGWEIGHT_THRESHOLDS");
    println!("  {:<5}  {:<9}  {:<9}  Note", "Mode", "Old", "Proposed");
    println!("  {}", "-".repeat(70));
    for (i, (&o, &p)) in old.iter().zip(K_MAGWEIGHT_THRESHOLDS.iter()).enumerate() {
        println!("  C{i}     {o:<9.5}  {p:<9.5}  {}", note[i]);
    }

    // ── Copy-paste constants ───────────────────────────────────────────────────
    println!("\n{sep80}");
    println!("// Paste into CUDA kernel / mod kv_cache:");
    println!("const COSINE_THRESHOLDS: [f32; 10] = [");
    for (i, &t) in K_MAGWEIGHT_THRESHOLDS.iter().enumerate() {
        println!("    {:.5}, // C{i} {}", t, LEVEL_TIER[i].trim());
    }
    println!("];");
    println!("{sep}");
}
