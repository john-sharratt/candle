//! how asymmetric K/V precision carries through attention.
//!
//! `attention_output` simulates one head's scaled dot-product attention so
//! the K and V errors are measured where they land, in the attention output.

use super::*;

// Asymmetric K/V attention-output error model

/// Simulate scaled dot-product attention for one head of one chunk and measure
/// output error when K and/or V are quantized.
///
/// Given float K [chunk_size, head_dim] and V [chunk_size, head_dim], a query
/// vector q [head_dim], and format selections for K and V:
///
///   scores = q · K^T / √head_dim        → [chunk_size]
///   attn   = softmax(scores)             → [chunk_size]
///   output = attn · V                    → [head_dim]
///
/// Returns (ref_output, quant_output) where ref is computed with float K/V
/// and quant is computed with the specified K/V formats applied per-block.
pub(super) fn attention_output(
    k_flat: &[f32], // [chunk_size * head_dim]
    v_flat: &[f32], // [chunk_size * head_dim]
    query: &[f32],  // [head_dim]
    head_dim: usize,
    chunk_size: usize,
    k_fmt: BlockFormat,
    v_fmt: BlockFormat,
) -> (Vec<f32>, Vec<f32>) {
    let sqrt_d = (head_dim as f32).sqrt();

    // Quantize K and V per 32-element block
    let quantize_flat = |data: &[f32], fmt: BlockFormat, is_k: bool| -> Vec<f32> {
        let mut out = vec![0.0f32; data.len()];
        for b in (0..data.len()).step_by(SELECT_BLOCK) {
            let end = (b + SELECT_BLOCK).min(data.len());
            if end - b == SELECT_BLOCK {
                let blk: [f32; SELECT_BLOCK] = data[b..end].try_into().unwrap();
                let recon = fmt.apply_quant(&blk, is_k);
                out[b..end].copy_from_slice(&recon);
            } else {
                out[b..end].copy_from_slice(&data[b..end]);
            }
        }
        out
    };

    let compute = |k_data: &[f32], v_data: &[f32]| -> Vec<f32> {
        // scores[t] = q · k[t] / √d
        let mut scores = vec![0.0f32; chunk_size];
        for t in 0..chunk_size {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += query[d] * k_data[t * head_dim + d];
            }
            scores[t] = dot / sqrt_d;
        }
        // softmax
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exp_sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            exp_sum += *s;
        }
        for s in &mut scores {
            *s /= exp_sum;
        }
        // output = attn · V
        let mut output = vec![0.0f32; head_dim];
        for t in 0..chunk_size {
            for d in 0..head_dim {
                output[d] += scores[t] * v_data[t * head_dim + d];
            }
        }
        output
    };

    let ref_output = compute(k_flat, v_flat);

    let k_q = quantize_flat(k_flat, k_fmt, true);
    let v_q = quantize_flat(v_flat, v_fmt, false);
    let quant_output = compute(&k_q, &v_q);

    (ref_output, quant_output)
}

/// Cosine distance between two f32 slices.
pub(super) fn vec_cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-30 {
        0.0
    } else {
        (1.0 - dot / denom).max(0.0)
    }
}

/// NRMSE between two f32 slices.
pub(super) fn vec_nrmse(reference: &[f32], test: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    for (&r, &t) in reference.iter().zip(test.iter()) {
        sig += r as f64 * r as f64;
        noise += (r - t) as f64 * (r - t) as f64;
    }
    if sig > 1e-30 {
        (noise / sig).sqrt()
    } else {
        0.0
    }
}

/// Model the asymmetric K/V precision amplification effect through attention.
///
/// For each compression level, simulates attention with different K/V format
/// combinations and measures the downstream output error:
///
///   - K=F16/V=F16      (reference)
///   - K=Q8_0/V=Q8_0    (symmetric high)
///   - K=Q4_0/V=Q4_0    (symmetric low — C4 style)
///   - K=Q8_0/V=Q4_0    (asymmetric — C3 style)
///
/// The key finding: K=Q8_0/V=Q4_0 produces WORSE output than K=Q4_0/V=Q4_0
/// because sharp K attention concentrates on fewer V tokens, amplifying their
/// Q4_0 errors instead of averaging them out.
///
/// Run with:
///   cargo test --release --lib --package candle-nn \
///     kv_selection_tests::test_asymmetric_kv_attention_error -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_asymmetric_kv_attention_error() {
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!("kv_selection_tests: dump absent — run test_dump_kv_cache_data first.");
            return;
        }
    };

    let (header, chunks) = load_dump(&path).expect("failed to load dump");
    let chunk_size = header.chunk_size;
    let head_dim = header.head_dim;
    let n_kv_head = header.n_kv_head;

    // K/V format combinations to test
    let combos: &[(BlockFormat, BlockFormat, &str)] = &[
        (BlockFormat::Q8_0, BlockFormat::Q8_0, "K=Q8_0 V=Q8_0"),
        (BlockFormat::Q4_0, BlockFormat::Q4_0, "K=Q4_0 V=Q4_0"),
        (BlockFormat::Q8_0, BlockFormat::Q4_0, "K=Q8_0 V=Q4_0"),
        (BlockFormat::Q4_0, BlockFormat::Q8_0, "K=Q4_0 V=Q8_0"),
    ];

    let sep = "=".repeat(100);
    let thin = "-".repeat(100);
    println!("\n{sep}");
    println!("Asymmetric K/V Attention-Output Error Model");
    println!("  Simulates scaled dot-product attention with quantized K/V per head per chunk.");
    println!("  Query = last K token (realistic: model attending to recent context).");
    println!(
        "  {} chunks × {} heads = {} attention simulations per combo.",
        chunks.len(),
        n_kv_head,
        chunks.len() * n_kv_head
    );
    println!("{sep}");

    // Accumulate per-combo stats
    struct ComboStats {
        cos_dists: Vec<f64>,
        nrmses: Vec<f64>,
    }
    impl ComboStats {
        fn new() -> Self {
            Self {
                cos_dists: Vec::new(),
                nrmses: Vec::new(),
            }
        }
        fn mean_cos(&self) -> f64 {
            if self.cos_dists.is_empty() {
                0.0
            } else {
                self.cos_dists.iter().sum::<f64>() / self.cos_dists.len() as f64
            }
        }
        fn p95_cos(&self) -> f64 {
            if self.cos_dists.is_empty() {
                return 0.0;
            }
            let mut s = self.cos_dists.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[((s.len() as f64 * 0.95) as usize).min(s.len() - 1)]
        }
        fn max_cos(&self) -> f64 {
            self.cos_dists.iter().copied().fold(0.0f64, f64::max)
        }
        fn mean_nrmse(&self) -> f64 {
            if self.nrmses.is_empty() {
                0.0
            } else {
                self.nrmses.iter().sum::<f64>() / self.nrmses.len() as f64
            }
        }
        fn p95_nrmse(&self) -> f64 {
            if self.nrmses.is_empty() {
                return 0.0;
            }
            let mut s = self.nrmses.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[((s.len() as f64 * 0.95) as usize).min(s.len() - 1)]
        }
    }

    let mut all_stats: Vec<ComboStats> = combos.iter().map(|_| ComboStats::new()).collect();

    for chunk in &chunks {
        for h in 0..n_kv_head {
            let head_offset = h * chunk_size * head_dim;
            let k_head = &chunk.k[head_offset..head_offset + chunk_size * head_dim];
            let v_head = &chunk.v[head_offset..head_offset + chunk_size * head_dim];

            // Use last token's K as query (realistic: attending to recent context)
            let q_start = (chunk_size - 1) * head_dim;
            let query = &k_head[q_start..q_start + head_dim];

            // Skip all-zero heads (padding)
            let k_energy: f64 = k_head.iter().map(|&x| x as f64 * x as f64).sum();
            if k_energy < 1e-10 {
                continue;
            }

            for (ci, &(k_fmt, v_fmt, _)) in combos.iter().enumerate() {
                let (ref_out, quant_out) =
                    attention_output(k_head, v_head, query, head_dim, chunk_size, k_fmt, v_fmt);
                let cd = vec_cosine_distance(&ref_out, &quant_out);
                let nr = vec_nrmse(&ref_out, &quant_out);
                all_stats[ci].cos_dists.push(cd);
                all_stats[ci].nrmses.push(nr);
            }
        }
    }

    // ── Table 1: Overall attention-output error by K/V combo ──
    println!("\nTable 1 — Attention-output error by K/V format combination (all chunks)");
    println!("  Measures error in the attention output vector, NOT per-block quantization error.");
    println!("  This captures the amplification effect of sharp K scores on V errors.");
    println!();
    println!(
        "  {:<20} {:>10} {:>10} {:>10} {:>12} {:>12} {:>8}",
        "Combo", "cos_μ", "cos_p95", "cos_max", "nrmse_μ", "nrmse_p95", "N"
    );
    println!("  {thin}");

    for (ci, &(_, _, label)) in combos.iter().enumerate() {
        let s = &all_stats[ci];
        println!(
            "  {:<20} {:>10.7} {:>10.7} {:>10.7} {:>12.7} {:>12.7} {:>8}",
            label,
            s.mean_cos(),
            s.p95_cos(),
            s.max_cos(),
            s.mean_nrmse(),
            s.p95_nrmse(),
            s.cos_dists.len()
        );
    }

    // ── Amplification ratio ──
    println!();
    println!("  Amplification ratio (asymmetric / symmetric-low):");
    let sym_low = &all_stats[1]; // K=Q4_0/V=Q4_0
    let asym = &all_stats[2]; // K=Q8_0/V=Q4_0
    if sym_low.mean_cos() > 1e-15 {
        println!(
            "    cos_μ  amplification: {:.2}x  (K=Q8_0/V=Q4_0 vs K=Q4_0/V=Q4_0)",
            asym.mean_cos() / sym_low.mean_cos()
        );
        println!(
            "    cos_p95 amplification: {:.2}x",
            asym.p95_cos() / sym_low.p95_cos().max(1e-15)
        );
        println!(
            "    nrmse_μ amplification: {:.2}x",
            asym.mean_nrmse() / sym_low.mean_nrmse().max(1e-15)
        );
    }

    // ── Table 2: What V threshold compensates for K=Q8_0? ──
    // Scan V thresholds to find where K=Q8_0/V=adaptive matches C4 quality.
    println!();
    println!("{thin}");
    println!("Table 2 — V threshold scan for K=Q8_0 (finding C3 fix)");
    println!("  Target: match K=Q4_0/V=Q4_0 output quality with K=Q8_0/V=adaptive.");
    println!(
        "  For each V threshold, select V format per-block adaptively while K=Q8_0 is locked."
    );
    println!();

    let c4_p95 = sym_low.p95_cos();
    println!("  C4 reference (K=Q4_0/V=Q4_0): cos_p95 = {:.7}", c4_p95);
    println!();

    // Test V thresholds from very tight to the current C3/C4 value
    let v_thresholds: &[f32] = &[
        0.0005, 0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040, 0.0050,
    ];

    println!(
        "  {:<10} {:>10} {:>10} {:>10} {:>12} {:>6} {:>8}",
        "V_thr", "cos_μ", "cos_p95", "cos_max", "nrmse_μ", "V_BPE", "Status"
    );
    println!("  {}", "-".repeat(76));

    for &v_thr in v_thresholds {
        let mut stats = ComboStats::new();
        let mut v_bpe_sum = 0.0f64;
        let mut v_blocks = 0usize;

        for chunk in &chunks {
            for h in 0..n_kv_head {
                let head_offset = h * chunk_size * head_dim;
                let k_head = &chunk.k[head_offset..head_offset + chunk_size * head_dim];
                let v_head = &chunk.v[head_offset..head_offset + chunk_size * head_dim];

                let q_start = (chunk_size - 1) * head_dim;
                let query = &k_head[q_start..q_start + head_dim];

                let k_energy: f64 = k_head.iter().map(|&x| x as f64 * x as f64).sum();
                if k_energy < 1e-10 {
                    continue;
                }

                // K is locked at Q8_0, V is selected per-block by v_thr
                // Quantize K as Q8_0
                let sqrt_d = (head_dim as f32).sqrt();
                let mut k_q = vec![0.0f32; k_head.len()];
                for b in (0..k_head.len()).step_by(SELECT_BLOCK) {
                    let end = (b + SELECT_BLOCK).min(k_head.len());
                    if end - b == SELECT_BLOCK {
                        let blk: [f32; SELECT_BLOCK] = k_head[b..end].try_into().unwrap();
                        let recon = BlockFormat::Q8_0.apply_quant(&blk, true);
                        k_q[b..end].copy_from_slice(&recon);
                    } else {
                        k_q[b..end].copy_from_slice(&k_head[b..end]);
                    }
                }

                // Quantize V per-block using v_thr selection
                let eff_thr = v_thr;
                let mut v_q = vec![0.0f32; v_head.len()];
                for b in (0..v_head.len()).step_by(SELECT_BLOCK) {
                    let end = (b + SELECT_BLOCK).min(v_head.len());
                    if end - b == SELECT_BLOCK {
                        let blk: [f32; SELECT_BLOCK] = v_head[b..end].try_into().unwrap();
                        let v_fmt = select_format(&blk, eff_thr);
                        let recon = v_fmt.apply_quant(&blk, false);
                        v_q[b..end].copy_from_slice(&recon);
                        v_bpe_sum += v_fmt.bits_per_elem() as f64;
                        v_blocks += 1;
                    } else {
                        v_q[b..end].copy_from_slice(&v_head[b..end]);
                    }
                }

                // Compute attention with quantized K/V
                let mut scores = vec![0.0f32; chunk_size];
                for t in 0..chunk_size {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += query[d] * k_q[t * head_dim + d];
                    }
                    scores[t] = dot / sqrt_d;
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut exp_sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    exp_sum += *s;
                }
                for s in &mut scores {
                    *s /= exp_sum;
                }
                let mut quant_out = vec![0.0f32; head_dim];
                for t in 0..chunk_size {
                    for d in 0..head_dim {
                        quant_out[d] += scores[t] * v_q[t * head_dim + d];
                    }
                }

                // Reference output (float K/V)
                let mut ref_scores = vec![0.0f32; chunk_size];
                for t in 0..chunk_size {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += query[d] * k_head[t * head_dim + d];
                    }
                    ref_scores[t] = dot / sqrt_d;
                }
                let ref_max_s = ref_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut ref_exp_sum = 0.0f32;
                for s in &mut ref_scores {
                    *s = (*s - ref_max_s).exp();
                    ref_exp_sum += *s;
                }
                for s in &mut ref_scores {
                    *s /= ref_exp_sum;
                }
                let mut ref_out = vec![0.0f32; head_dim];
                for t in 0..chunk_size {
                    for d in 0..head_dim {
                        ref_out[d] += ref_scores[t] * v_head[t * head_dim + d];
                    }
                }

                let cd = vec_cosine_distance(&ref_out, &quant_out);
                let nr = vec_nrmse(&ref_out, &quant_out);
                stats.cos_dists.push(cd);
                stats.nrmses.push(nr);
            }
        }

        let v_bpe = if v_blocks > 0 {
            v_bpe_sum / v_blocks as f64
        } else {
            0.0
        };
        let status = if stats.p95_cos() <= c4_p95 {
            "OK"
        } else {
            "WORSE"
        };
        println!(
            "  {:<10.4} {:>10.7} {:>10.7} {:>10.7} {:>12.7} {:>6.2} {:>8}",
            v_thr,
            stats.mean_cos(),
            stats.p95_cos(),
            stats.max_cos(),
            stats.mean_nrmse(),
            v_bpe,
            status
        );
    }

    println!();
    println!("  Status: OK = cos_p95 ≤ C4 reference, WORSE = exceeds C4 quality");
    println!("  V_BPE: mean bits/element for V (lower = more compression)");
    println!("  Fix: use the tightest V_thr that shows OK to get C3 quality with distinct CR.");
    println!("{sep}");
}
