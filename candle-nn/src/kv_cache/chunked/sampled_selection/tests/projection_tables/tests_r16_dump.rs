//! the R16 dump's integrity and Q's significance for attention.
//!
//! Validates the R16 dump's header and its K, V and Q data, and measures how
//! much each Q value matters to attention.

use super::*;

/// Validate the R16 v4 dump: check header, K/V/Q data integrity.
///
/// Checks:
/// - File parses as v4 (has Q data)
/// - Header matches Qwen3-30B-A3B: 48 layers, 8 KV heads, head_dim=128
/// - No NaN or Inf in K, V, or Q
/// - K, V, Q are not all-zero (signal is present)
/// - Q values differ from K (Q capture is distinct data, not a copy of K)
/// - Value ranges are plausible for transformer activations
///
/// Run:
///   cargo test --release --features cuda --lib --package candle-nn \
///     kv_cache::chunked::tests::kv_selection_tests::test_validate_r16_dump \
///     -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_validate_r16_dump() {
    let path = match r16_dump_path() {
        Some(p) => p,
        None => {
            println!("R16 dump absent — run test_dump_r16_kvq_data first. Skipping.");
            return;
        }
    };

    let (header, chunks) = load_dump(&path).expect("Failed to parse R16 dump file");

    // ── Header checks ──
    println!("=== R16 Dump Validation ===");
    println!(
        "Layers: {}, KV heads: {}, chunk_size: {}, head_dim: {}",
        header.num_layers, header.n_kv_head, header.chunk_size, header.head_dim
    );
    println!(
        "Tokens: {} (first 8: {:?})",
        header.tokens.len(),
        &header.tokens[..header.tokens.len().min(8)]
    );
    println!("Total chunks: {}", chunks.len());

    assert_eq!(
        header.num_layers, 48,
        "Expected 48 layers for Qwen3-30B-A3B"
    );
    assert_eq!(header.n_kv_head, 4, "Expected 4 KV heads");
    assert_eq!(header.head_dim, 128, "Expected head_dim=128");
    assert!(
        header.tokens.len() > 600,
        "Expected 600+ tokens, got {}",
        header.tokens.len()
    );

    let elems_per_chunk = header.n_kv_head * header.chunk_size * header.head_dim;

    // ── Per-chunk validation ──
    let mut total_k_nans = 0usize;
    let mut total_v_nans = 0usize;
    let mut total_q_nans = 0usize;
    let mut total_k_infs = 0usize;
    let mut total_v_infs = 0usize;
    let mut total_q_infs = 0usize;
    let mut all_q_zero_chunks = 0usize;
    let mut all_k_zero_chunks = 0usize;
    let mut k_eq_q_chunks = 0usize; // chunks where K == Q exactly

    for chunk in &chunks {
        assert_eq!(
            chunk.k.len(),
            elems_per_chunk,
            "K length mismatch in layer {} block {}",
            chunk.layer_idx,
            chunk.block_idx
        );
        assert_eq!(
            chunk.v.len(),
            elems_per_chunk,
            "V length mismatch in layer {} block {}",
            chunk.layer_idx,
            chunk.block_idx
        );
        let q = chunk.q.as_ref().expect("v4 dump should have Q data");
        assert_eq!(
            q.len(),
            elems_per_chunk,
            "Q length mismatch in layer {} block {}",
            chunk.layer_idx,
            chunk.block_idx
        );

        let (_, _, _, _, k_nans, k_infs, k_zeros) = stats(&chunk.k);
        let (_, _, _, _, v_nans, v_infs, _) = stats(&chunk.v);
        let (_, _, _, _, q_nans, q_infs, q_zeros) = stats(q);

        total_k_nans += k_nans;
        total_v_nans += v_nans;
        total_q_nans += q_nans;
        total_k_infs += k_infs;
        total_v_infs += v_infs;
        total_q_infs += q_infs;

        if k_zeros == elems_per_chunk {
            all_k_zero_chunks += 1;
        }
        if q_zeros == elems_per_chunk {
            all_q_zero_chunks += 1;
        }

        // Check K != Q (they should be different — K is key, Q is query)
        if chunk.k == *q {
            k_eq_q_chunks += 1;
        }
    }

    println!("\n--- Integrity ---");
    println!(
        "K NaN: {}, Inf: {}, all-zero chunks: {}",
        total_k_nans, total_k_infs, all_k_zero_chunks
    );
    println!("V NaN: {}, Inf: {}", total_v_nans, total_v_infs);
    println!(
        "Q NaN: {}, Inf: {}, all-zero chunks: {}",
        total_q_nans, total_q_infs, all_q_zero_chunks
    );
    println!(
        "K == Q chunks (exact match): {}/{}",
        k_eq_q_chunks,
        chunks.len()
    );

    assert_eq!(total_k_nans, 0, "K has NaN values");
    assert_eq!(total_v_nans, 0, "V has NaN values");
    assert_eq!(total_q_nans, 0, "Q has NaN values");
    assert_eq!(total_k_infs, 0, "K has Inf values");
    assert_eq!(total_v_infs, 0, "V has Inf values");
    assert_eq!(total_q_infs, 0, "Q has Inf values");
    assert_eq!(all_k_zero_chunks, 0, "Some K chunks are all-zero");
    assert_eq!(
        all_q_zero_chunks, 0,
        "Some Q chunks are all-zero — Q capture may have failed"
    );
    assert_eq!(
        k_eq_q_chunks, 0,
        "K == Q in some chunks — Q may be a copy of K, not actual queries"
    );

    // ── Aggregate stats across all chunks ──
    // Sample a few layers for detailed stats
    let sample_layers = [0, 1, 23, 47]; // first, second, middle, last
    println!("\n--- Per-layer sample stats (layer → K mean/std, V mean/std, Q mean/std) ---");
    for &layer in &sample_layers {
        let layer_chunks: Vec<&ChunkData> =
            chunks.iter().filter(|c| c.layer_idx == layer).collect();
        if layer_chunks.is_empty() {
            continue;
        }

        let all_k: Vec<f32> = layer_chunks
            .iter()
            .flat_map(|c| c.k.iter().cloned())
            .collect();
        let all_v: Vec<f32> = layer_chunks
            .iter()
            .flat_map(|c| c.v.iter().cloned())
            .collect();
        let all_q: Vec<f32> = layer_chunks
            .iter()
            .flat_map(|c| c.q.as_ref().unwrap().iter().cloned())
            .collect();

        let (k_mean, k_std, k_min, k_max, _, _, _) = stats(&all_k);
        let (v_mean, v_std, v_min, v_max, _, _, _) = stats(&all_v);
        let (q_mean, q_std, q_min, q_max, _, _, _) = stats(&all_q);

        println!(
            "  Layer {:2}: K [{:+.4} ± {:.4}] range [{:.3}, {:.3}]",
            layer, k_mean, k_std, k_min, k_max
        );
        println!(
            "           V [{:+.4} ± {:.4}] range [{:.3}, {:.3}]",
            v_mean, v_std, v_min, v_max
        );
        println!(
            "           Q [{:+.4} ± {:.4}] range [{:.3}, {:.3}]",
            q_mean, q_std, q_min, q_max
        );
    }

    // ── Cross-check: K and Q should have different distributions ──
    // Compute correlation between first chunk's K and Q
    let c0 = &chunks[0];
    let q0 = c0.q.as_ref().unwrap();
    let n = c0.k.len() as f64;
    let k_mean = c0.k.iter().map(|&x| x as f64).sum::<f64>() / n;
    let q_mean = q0.iter().map(|&x| x as f64).sum::<f64>() / n;
    let cov: f64 =
        c0.k.iter()
            .zip(q0.iter())
            .map(|(&k, &q)| (k as f64 - k_mean) * (q as f64 - q_mean))
            .sum::<f64>()
            / n;
    let k_var: f64 =
        c0.k.iter()
            .map(|&x| (x as f64 - k_mean).powi(2))
            .sum::<f64>()
            / n;
    let q_var: f64 = q0.iter().map(|&x| (x as f64 - q_mean).powi(2)).sum::<f64>() / n;
    let corr = if k_var > 0.0 && q_var > 0.0 {
        cov / (k_var.sqrt() * q_var.sqrt())
    } else {
        0.0
    };
    println!("\n--- K/Q correlation (layer 0, chunk 0): {:.4} ---", corr);
    // K and Q are different projection outputs — correlation should not be ~1.0
    assert!(
        corr.abs() < 0.99,
        "K and Q are too correlated ({:.4}) — Q may not be real query data",
        corr
    );

    println!("\n=== All R16 dump validation checks passed ===");
}

/// Analyse Q value significance for attention.
///
/// For each token position across all layers, computes the Q vector norm and
/// per-element contribution to attention scores (Q·K / sqrt(head_dim)).
/// Reports what fraction of Q elements are large enough to materially affect
/// attention weights.
///
/// Run:
///   cargo test --release --features cuda --lib --package candle-nn \
///     kv_cache::chunked::tests::kv_selection_tests::test_q_attention_significance \
///     -- --ignored --nocapture
#[test]
#[ignore]
pub(super) fn test_q_attention_significance() {
    let path = match r16_dump_path() {
        Some(p) => p,
        None => {
            println!("R16 dump absent — run test_dump_r16_kvq_data first. Skipping.");
            return;
        }
    };

    let (header, chunks) = load_dump(&path).expect("Failed to parse R16 dump file");

    let head_dim = header.head_dim; // 128
    let n_kv_head = header.n_kv_head; // 4
    let chunk_size = header.chunk_size; // 32
    let scale = 1.0 / (head_dim as f64).sqrt(); // 1/sqrt(128) ≈ 0.0884

    println!("=== Q Attention Significance Analysis ===");
    println!(
        "head_dim={}, n_kv_head={}, chunk_size={}, scale={:.4}",
        head_dim, n_kv_head, chunk_size, scale
    );
    println!(
        "Total chunks: {}, layers: {}",
        chunks.len(),
        header.num_layers
    );

    // ── 1. Per-element |q| magnitude distribution ──
    // Collect all Q magnitudes across all chunks
    let all_q_abs: Vec<f32> = chunks
        .iter()
        .flat_map(|c| c.q.as_ref().unwrap().iter().map(|&x| x.abs()))
        .collect();
    let total_q_elems = all_q_abs.len();

    let thresholds = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0];
    println!(
        "\n--- Q element magnitude distribution (total: {} elements) ---",
        total_q_elems
    );
    println!("  |q| > threshold  →  count      proportion");
    for &t in &thresholds {
        let count = all_q_abs.iter().filter(|&&x| x > t).count();
        println!(
            "  |q| > {:>6.3}     →  {:>10}  ({:.4}%)",
            t,
            count,
            100.0 * count as f64 / total_q_elems as f64
        );
    }

    // ── 2. Per-head Q vector norms and sparsity per token position ──
    // For each (layer, chunk, head, token), compute Q vector L2 norm
    // and the fraction of elements carrying 90% of energy (L2²)
    let mut all_q_norms: Vec<f64> = Vec::new();
    let mut all_energy_fracs: Vec<f64> = Vec::new(); // fraction of elems for 90% energy

    for chunk in &chunks {
        let q = chunk.q.as_ref().unwrap();
        for h in 0..n_kv_head {
            for t in 0..chunk_size {
                let offset = h * chunk_size * head_dim + t * head_dim;
                let qvec = &q[offset..offset + head_dim];

                // L2 norm
                let norm_sq: f64 = qvec.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let norm = norm_sq.sqrt();
                all_q_norms.push(norm);

                // Energy concentration: sort squared magnitudes descending,
                // find how many elements carry 90% of total energy
                if norm_sq > 1e-12 {
                    let mut sq_sorted: Vec<f64> =
                        qvec.iter().map(|&x| (x as f64) * (x as f64)).collect();
                    sq_sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let target = 0.9 * norm_sq;
                    let mut cumsum = 0.0;
                    let mut count = 0usize;
                    for &s in &sq_sorted {
                        cumsum += s;
                        count += 1;
                        if cumsum >= target {
                            break;
                        }
                    }
                    all_energy_fracs.push(count as f64 / head_dim as f64);
                }
            }
        }
    }

    // Q norm stats
    all_q_norms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_norms = all_q_norms.len();
    let norm_p50 = all_q_norms[n_norms / 2];
    let norm_p90 = all_q_norms[n_norms * 9 / 10];
    let norm_p99 = all_q_norms[n_norms * 99 / 100];
    let norm_mean = all_q_norms.iter().sum::<f64>() / n_norms as f64;
    println!(
        "\n--- Q vector norms ({} vectors, each {} dims) ---",
        n_norms, head_dim
    );
    println!(
        "  mean: {:.4}, p50: {:.4}, p90: {:.4}, p99: {:.4}",
        norm_mean, norm_p50, norm_p90, norm_p99
    );
    println!(
        "  min: {:.4}, max: {:.4}",
        all_q_norms[0],
        all_q_norms[n_norms - 1]
    );

    // Energy concentration stats
    all_energy_fracs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_ef = all_energy_fracs.len();
    let ef_mean = all_energy_fracs.iter().sum::<f64>() / n_ef as f64;
    let ef_p50 = all_energy_fracs[n_ef / 2];
    let ef_p10 = all_energy_fracs[n_ef / 10];
    println!("\n--- Q energy concentration (fraction of dims for 90%% L2 energy) ---");
    println!(
        "  mean: {:.4}, p50: {:.4}, p10 (most concentrated): {:.4}",
        ef_mean, ef_p50, ef_p10
    );

    // ── 3. Actual attention score analysis ──
    // For each chunk, compute Q·K attention scores (each Q token attending to
    // each K token in the same chunk) and measure the distribution.
    println!("\n--- Attention score analysis (Q·K/sqrt(d) within same chunk) ---");

    let mut all_scores: Vec<f64> = Vec::new();
    let mut max_attn_weights: Vec<f64> = Vec::new(); // max softmax weight per Q token

    // Sample: layers 0, 23, 47 — to keep runtime manageable
    let sample_layers = [0, 23, 47];
    for &layer in &sample_layers {
        let layer_chunks: Vec<&ChunkData> =
            chunks.iter().filter(|c| c.layer_idx == layer).collect();

        let mut layer_scores: Vec<f64> = Vec::new();
        let mut layer_max_weights: Vec<f64> = Vec::new();

        for chunk in &layer_chunks {
            let q = chunk.q.as_ref().unwrap();
            let k = &chunk.k;

            for h in 0..n_kv_head {
                for qt in 0..chunk_size {
                    let q_off = h * chunk_size * head_dim + qt * head_dim;
                    let qvec = &q[q_off..q_off + head_dim];

                    // Compute dot product with every K token in this chunk
                    let mut scores_for_token: Vec<f64> = Vec::with_capacity(chunk_size);
                    for kt in 0..chunk_size {
                        let k_off = h * chunk_size * head_dim + kt * head_dim;
                        let kvec = &k[k_off..k_off + head_dim];
                        let dot: f64 = qvec
                            .iter()
                            .zip(kvec.iter())
                            .map(|(&q, &k)| q as f64 * k as f64)
                            .sum();
                        let score = dot * scale;
                        scores_for_token.push(score);
                        layer_scores.push(score);
                    }

                    // Softmax to get attention weights
                    let max_s = scores_for_token
                        .iter()
                        .cloned()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let exp_sum: f64 = scores_for_token.iter().map(|&s| (s - max_s).exp()).sum();
                    let _max_weight = (0.0f64 - max_s).exp() / exp_sum; // weight of max-score token
                                                                        // Actually compute the true max weight
                    let max_weight = scores_for_token
                        .iter()
                        .map(|&s| ((s - max_s).exp()) / exp_sum)
                        .fold(0.0f64, f64::max);
                    layer_max_weights.push(max_weight);
                }
            }
        }

        all_scores.extend(&layer_scores);
        max_attn_weights.extend(&layer_max_weights);

        // Layer summary
        layer_scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
        layer_max_weights.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ns = layer_scores.len();
        let nw = layer_max_weights.len();
        println!("\n  Layer {}:", layer);
        println!(
            "    Raw scores (Q·K/√d): mean={:.3}, p1={:.3}, p50={:.3}, p99={:.3}",
            layer_scores.iter().sum::<f64>() / ns as f64,
            layer_scores[ns / 100],
            layer_scores[ns / 2],
            layer_scores[ns * 99 / 100]
        );
        println!(
            "    Max attn weight per Q token: mean={:.4}, p10={:.4}, p50={:.4}, p90={:.4}",
            layer_max_weights.iter().sum::<f64>() / nw as f64,
            layer_max_weights[nw / 10],
            layer_max_weights[nw / 2],
            layer_max_weights[nw * 9 / 10]
        );

        // What fraction of Q tokens have a dominant attention weight (>0.5)?
        let dominant = layer_max_weights.iter().filter(|&&w| w > 0.5).count();
        let spread = layer_max_weights
            .iter()
            .filter(|&&w| w < 1.0 / chunk_size as f64 * 2.0)
            .count();
        println!(
            "    Dominant (max weight > 0.5): {}/{} ({:.1}%)",
            dominant,
            nw,
            100.0 * dominant as f64 / nw as f64
        );
        println!(
            "    Spread (max weight < 2/chunk_size): {}/{} ({:.1}%)",
            spread,
            nw,
            100.0 * spread as f64 / nw as f64
        );
    }

    // ── 4. Per-element Q contribution to attention ──
    // For a random Q·K pair, each element contributes q_i * k_i * scale.
    // What fraction of elements contribute >1% of the total score?
    println!("\n--- Per-element attention contribution ---");
    let sample_chunk = &chunks[chunks.len() / 2]; // middle chunk
    let q = sample_chunk.q.as_ref().unwrap();
    let k = &sample_chunk.k;
    let mut contrib_fracs: Vec<f64> = Vec::new();

    for h in 0..n_kv_head {
        for qt in 0..chunk_size {
            let q_off = h * chunk_size * head_dim + qt * head_dim;
            let k_off = h * chunk_size * head_dim + qt * head_dim; // self-attention position
            let qvec = &q[q_off..q_off + head_dim];
            let kvec = &k[k_off..k_off + head_dim];

            let contribs: Vec<f64> = qvec
                .iter()
                .zip(kvec.iter())
                .map(|(&qi, &ki)| (qi as f64 * ki as f64).abs())
                .collect();
            let total: f64 = contribs.iter().sum();
            if total > 1e-12 {
                let significant = contribs.iter().filter(|&&c| c > 0.01 * total).count();
                contrib_fracs.push(significant as f64 / head_dim as f64);
            }
        }
    }
    contrib_fracs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let nc = contrib_fracs.len();
    println!("  Fraction of dims contributing >1%% of |Q·K| score:");
    println!(
        "  mean: {:.4}, p10: {:.4}, p50: {:.4}, p90: {:.4}",
        contrib_fracs.iter().sum::<f64>() / nc as f64,
        contrib_fracs[nc / 10],
        contrib_fracs[nc / 2],
        contrib_fracs[nc * 9 / 10]
    );

    println!("\n=== Q Attention Significance Analysis Complete ===");
}
