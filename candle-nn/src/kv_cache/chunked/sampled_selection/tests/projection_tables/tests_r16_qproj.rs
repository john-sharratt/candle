//! the CUDA R16 Q-projected K selection against the CPU reference.
//!
//! The R16 kernel's Q-projected K selection matches `cpu_select_k_qproj` on
//! the same packed blocks.

use super::*;

/// Test: CUDA R16 Q-projected K selection matches CPU reference.
///
/// Uses v4 dump data (which includes Q values) to:
/// 1. Pack K+Q into R16 block format, V into F16
/// 2. Run CUDA kernel with k_is_r16=true (Q-attention-weighted K selection)
/// 3. Run CPU reference with same per-element Q²-weighted error metric
/// 4. Compare per-block format decisions
///
/// Run:
///     cargo test --release --lib --package candle-nn --features cuda \
///         kv_selection_tests::test_cuda_r16_qproj_matches_cpu -- --ignored --nocapture
#[test]
#[ignore]
#[cfg(feature = "cuda")]
pub(super) fn test_cuda_r16_qproj_matches_cpu() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    use candle::quantized::{cuda::select_kv_format_paged_batched_raw, GgmlDType};

    let bf_to_ggml = |bf: BlockFormat| -> GgmlDType {
        match bf {
            BlockFormat::F16 => GgmlDType::F16,
            BlockFormat::BF16 => GgmlDType::BF16,
            BlockFormat::Q8_KS => GgmlDType::Q8_KS,
            BlockFormat::Q8_1 => GgmlDType::Q8_1,
            BlockFormat::Q8_0 => GgmlDType::Q8_0,
            BlockFormat::Q4_KS => GgmlDType::Q4_KS,
            BlockFormat::Q4_1 => GgmlDType::Q4_1,
            BlockFormat::Q4_0 => GgmlDType::Q4_0,
            BlockFormat::Q3_1 => GgmlDType::Q3_1,
            BlockFormat::Q3_0 => GgmlDType::Q3_0,
            BlockFormat::Q2_1 => GgmlDType::Q2_1,
            BlockFormat::Q2_A => GgmlDType::Q2_A,
            BlockFormat::Q2_S => GgmlDType::Q2_S,
            BlockFormat::Q2_0 => GgmlDType::Q2_0,
            BlockFormat::Q1_S => GgmlDType::Q1_S,
            BlockFormat::Q0 => GgmlDType::Q0,
            BlockFormat::Q0_V => GgmlDType::Q0_V,
            BlockFormat::Q1_A => GgmlDType::Q1_A,
            BlockFormat::Q0_X => GgmlDType::Q0_X,
            BlockFormat::Q0_M2 => GgmlDType::Q0_M2,
            BlockFormat::Q0_M4 => GgmlDType::Q0_M4,
        }
    };

    let candidates = level_candidates();

    // ── Load dump (must be v4 with Q data) ─────────────────────────────────────
    // Try R16 dump first (v4 format with Q data), then fall back to main dump.
    let path = match r16_dump_path() {
        Some(p) => p,
        None => match dump_path() {
            Some(p) => p,
            None => {
                println!("SKIP: no dump files found");
                return;
            }
        },
    };
    let (header, chunks) = match load_dump(&path) {
        Some(v) => v,
        None => {
            println!("SKIP: failed to parse dump");
            return;
        }
    };

    // Check that Q data is available (v4 dump)
    let have_q = chunks.iter().all(|c| c.q.is_some());
    if !have_q {
        println!("SKIP: dump does not contain Q data (need v4 format)");
        return;
    }
    println!(
        "Loaded v4 dump: {} layers, n_kv_head={}, chunk_size={}, head_dim={}, {} chunks",
        header.num_layers,
        header.n_kv_head,
        header.chunk_size,
        header.head_dim,
        chunks.len()
    );

    // ── CUDA device ────────────────────────────────────────────────────────────
    let dev = candle::Device::cuda_if_available(0).expect("cuda_if_available");
    let cuda_dev = match &dev {
        candle::Device::Cuda(d) => d.clone(),
        _ => {
            println!("SKIP: no CUDA device available");
            return;
        }
    };

    let sep = "─".repeat(120);
    println!("\n{sep}");
    println!("  CUDA R16 Q-projected K selection vs CPU reference");
    println!("{sep}");

    // Relevance thresholds for two-sided gating
    let rel_lo = 0.20f32;
    let rel_hi = 0.95f32;

    // ── Upload R16 K arenas and F16 V arenas ───────────────────────────────────
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    let stream = cuda_dev.cuda_stream();

    struct ChunkGpu {
        k_r16_gpu: candle::cuda_backend::cudarc::driver::CudaSlice<u8>,
        v_f16_gpu: candle::cuda_backend::cudarc::driver::CudaSlice<u8>,
        num_blocks: usize,
        is_sink: bool,
    }
    let chunk_gpus: Vec<ChunkGpu> = chunks
        .iter()
        .map(|chunk| {
            let q = chunk.q.as_ref().unwrap();
            let r16_bytes = pack_r16_blocks(&chunk.k, q);
            let v_f16_bytes = pack_f16(&chunk.v);
            let k_r16_gpu = cuda_dev.memcpy_stod(&r16_bytes).expect("GPU upload K R16");
            let v_f16_gpu = cuda_dev
                .memcpy_stod(&v_f16_bytes)
                .expect("GPU upload V F16");
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let is_sink = chunk.token_start == 0;
            ChunkGpu {
                k_r16_gpu,
                v_f16_gpu,
                num_blocks,
                is_sink,
            }
        })
        .collect();

    // Per-head table: K ptr = R16 byte buffer, V ptr = F16 byte buffer
    // R16: 128 bytes per block (block_r16), chunk_byte_stride = blocks_per_chunk * 128
    // F16 V: chunk_byte_stride = blocks_per_chunk * 32 * 2 (F16: 2 bytes per elem)
    let blocks_per_chunk = chunk_gpus[0].num_blocks;
    assert!(
        chunk_gpus
            .iter()
            .all(|cg| cg.num_blocks == blocks_per_chunk),
        "All chunks must have the same number of blocks"
    );
    let k_chunk_byte_stride = (blocks_per_chunk * 128) as i64; // R16: 128 bytes per block
    let v_chunk_byte_stride = (blocks_per_chunk * 32 * 2) as i64; // F16: 2 bytes per elem

    // Unity outer scale, and one `Palette4PerHeadEntry` row per (chunk, head):
    // four 9-value sub-entries. Every band of this fixture shares one buffer,
    // so the four are identical — but each must be present, because the kernel
    // resolves a band through its own sub-entry, not through palette 0.
    let outer_one_bits = 1.0_f32.to_bits() as i64;
    let per_head_table_host: Vec<i64> = chunk_gpus
        .iter()
        .map(|cg| {
            let (k_ptr, _) = cg.k_r16_gpu.device_ptr(&stream);
            let (v_ptr, _) = cg.v_f16_gpu.device_ptr(&stream);
            // metadata: (k_format_tag << 16) | (v_format_tag << 8) | location
            // ArenaFormat::R16 = 39, ArenaFormat::F16 = 1
            let metadata = (39i64 << 16) | (1i64 << 8) | 0i64;
            let sub = [
                k_ptr as i64,
                v_ptr as i64,
                0i64,
                0i64,
                k_chunk_byte_stride,
                v_chunk_byte_stride,
                metadata,
                outer_one_bits,
                outer_one_bits,
            ];
            sub.repeat(N_PALETTE)
        })
        .flatten()
        .collect();
    let per_head_table_gpu = cuda_dev
        .memcpy_stod(&per_head_table_host)
        .expect("per-head table upload");

    // Chunk descriptors with head_gids
    const TEST_ARENA_CHUNKS_R16: i64 = 8192;
    let mut head_gids: Vec<i64> = Vec::with_capacity(chunk_gpus.len() * 2);
    for (i, _cg) in chunk_gpus.iter().enumerate() {
        head_gids.push(i as i64 * TEST_ARENA_CHUNKS_R16); // K GID
        head_gids.push(i as i64 * TEST_ARENA_CHUNKS_R16); // V GID (same arena)
    }

    // Tracking
    let mut grand_total = 0usize;
    let mut grand_mismatches = 0usize;
    let mut level_total = vec![0usize; 10];
    let mut level_mismatches = vec![0usize; 10];
    let mut level_bpe_ties = vec![0usize; 10];
    let mut level_max_margin = vec![0.0f64; 10];
    let mut level_margin_sum = vec![0.0f64; 10];
    let mut level_margin_count = vec![0usize; 10];
    let mut level_first_mismatches: Vec<Vec<String>> = vec![Vec::new(); 10];
    let mut level_relevance_skips = vec![[0usize; 2]; 10]; // [lo, hi] per level

    for level in 0..10 {
        let base_k_threshold = K_MAGWEIGHT_THRESHOLDS[level];
        let base_v_threshold = V_COSINE_THRESHOLDS_PROPOSED[level];
        let (ref k_cands, ref v_cands) = candidates[level];

        let k_ggml: Vec<GgmlDType> = k_cands
            .iter()
            .filter(|f| !matches!(f, BlockFormat::F16 | BlockFormat::BF16))
            .map(|f| bf_to_ggml(*f))
            .collect();
        let v_ggml: Vec<GgmlDType> = v_cands
            .iter()
            .filter(|f| !matches!(f, BlockFormat::F16 | BlockFormat::BF16))
            .map(|f| bf_to_ggml(*f))
            .collect();

        // Sort K candidates by BPE (low→high) to match kernel scan order
        let mut k_quant_sorted: Vec<BlockFormat> = k_cands
            .iter()
            .copied()
            .filter(|f| !matches!(f, BlockFormat::F16 | BlockFormat::BF16))
            .collect();
        k_quant_sorted.sort_by(|a, b| {
            a.bits_per_elem()
                .partial_cmp(&b.bits_per_elem())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // ── CPU reference (Q-projected, F16-truncated K and Q) ──
        let mut all_cpu_k_fmts: Vec<Vec<BlockFormat>> = Vec::with_capacity(chunks.len());
        let mut all_cpu_v_fmts: Vec<Vec<BlockFormat>> = Vec::with_capacity(chunks.len());

        for chunk in &chunks {
            let q_data = chunk.q.as_ref().unwrap();
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let eff_k_threshold = base_k_threshold;
            let eff_v_threshold = base_v_threshold;

            let mut cpu_k_fmts: Vec<BlockFormat> = Vec::with_capacity(num_blocks);
            let mut cpu_v_fmts: Vec<BlockFormat> = Vec::with_capacity(num_blocks);
            for b in 0..num_blocks {
                let start = b * SELECT_BLOCK;
                // F16-truncate K and Q to match R16 block precision
                let k_block: [f32; SELECT_BLOCK] =
                    std::array::from_fn(|i| f32_to_f16_to_f32(chunk.k[start + i]));
                let q_block: [f32; SELECT_BLOCK] =
                    std::array::from_fn(|i| f32_to_f16_to_f32(q_data[start + i]));
                // V is also F16-truncated
                let v_block: [f32; SELECT_BLOCK] =
                    std::array::from_fn(|i| f32_to_f16_to_f32(chunk.v[start + i]));

                let kf = cpu_select_k_qproj(
                    &k_block,
                    &q_block,
                    &k_quant_sorted,
                    eff_k_threshold,
                    eff_k_threshold,
                    rel_lo,
                    rel_hi,
                    K_QREL_GAMMAS[level.min(10)],
                );
                let vf = select_format_from_candidates(&v_block, v_cands, eff_v_threshold);

                // Track relevance skips
                let rel = cpu_block_relevance(&k_block, &q_block);
                if rel < rel_lo {
                    level_relevance_skips[level][0] += 1;
                } else if rel > rel_hi {
                    level_relevance_skips[level][1] += 1;
                }

                cpu_k_fmts.push(kf);
                cpu_v_fmts.push(vf);
            }
            all_cpu_k_fmts.push(cpu_k_fmts);
            all_cpu_v_fmts.push(cpu_v_fmts);
        }

        // ── CUDA kernel (R16 K, F16 V) ──
        let (k_tags_gpu, v_tags_gpu) = select_kv_format_paged_batched_raw(
            &per_head_table_gpu,
            &head_gids,
            &k_ggml,
            &v_ggml,
            base_k_threshold,
            base_k_threshold,
            base_v_threshold,
            base_v_threshold,
            None, // no V Q2_0 promotion in this test
            rel_lo,
            rel_hi,
            blocks_per_chunk,
            1, // n_kv_head=1 in this test
            TEST_ARENA_CHUNKS_R16 as usize,
            7,
            &cuda_dev,
        )
        .expect("select_kv_format_palette4_paged CUDA R16");
        let all_k_tags: Vec<i32> = cuda_dev.memcpy_dtov(&k_tags_gpu).expect("GPU download k");
        let all_v_tags: Vec<i32> = cuda_dev.memcpy_dtov(&v_tags_gpu).expect("GPU download v");

        // ── Compare ──
        for (ci, chunk) in chunks.iter().enumerate() {
            let q_data = chunk.q.as_ref().unwrap();
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let eff_k_threshold = base_k_threshold;
            let cpu_k_fmts = &all_cpu_k_fmts[ci];
            let cpu_v_fmts = &all_cpu_v_fmts[ci];
            let tag_offset = ci * blocks_per_chunk;

            for b in 0..num_blocks {
                let cuda_k = tag_to_block_format(all_k_tags[tag_offset + b]);
                let cuda_v = tag_to_block_format(all_v_tags[tag_offset + b]);
                level_total[level] += 2;

                let is_float = |f: BlockFormat| matches!(f, BlockFormat::F16 | BlockFormat::BF16);
                let k_match =
                    cuda_k == cpu_k_fmts[b] || (is_float(cuda_k) && is_float(cpu_k_fmts[b]));
                let v_match =
                    cuda_v == cpu_v_fmts[b] || (is_float(cuda_v) && is_float(cpu_v_fmts[b]));

                if !k_match {
                    level_mismatches[level] += 1;
                    let cpu_bpe = cpu_k_fmts[b].bits_per_elem();
                    let cuda_bpe = cuda_k.bits_per_elem();
                    if (cpu_bpe - cuda_bpe).abs() < 0.01 {
                        level_bpe_ties[level] += 1;
                    } else {
                        // Compute margin: Q-weighted error distance from threshold
                        let start = b * SELECT_BLOCK;
                        let k_block: [f32; SELECT_BLOCK] =
                            std::array::from_fn(|i| f32_to_f16_to_f32(chunk.k[start + i]));
                        let q_block: [f32; SELECT_BLOCK] =
                            std::array::from_fn(|i| f32_to_f16_to_f32(q_data[start + i]));
                        let err_of = |fmt: BlockFormat| -> f32 {
                            if matches!(fmt, BlockFormat::F16 | BlockFormat::BF16) {
                                return 0.0;
                            }
                            let recon = fmt.apply_quant(&k_block);
                            cpu_q_attn_weighted_loss(&k_block, &recon, &q_block)
                        };
                        let cpu_err = err_of(cpu_k_fmts[b]);
                        let cuda_err = err_of(cuda_k);
                        let thr = eff_k_threshold as f64;
                        let margin = ((cpu_err as f64 - thr) / thr)
                            .abs()
                            .min(((cuda_err as f64 - thr) / thr).abs());
                        level_margin_sum[level] += margin;
                        level_margin_count[level] += 1;
                        if margin > level_max_margin[level] {
                            level_max_margin[level] = margin;
                        }
                    }
                    if level_first_mismatches[level].len() < 5 {
                        level_first_mismatches[level].push(format!(
                            "    L{} tok{} blk{} K: CPU={}({:.1}bpe) CUDA={}({:.1}bpe)",
                            chunk.layer_idx,
                            chunk.token_start,
                            b,
                            cpu_k_fmts[b],
                            cpu_k_fmts[b].bits_per_elem(),
                            cuda_k,
                            cuda_k.bits_per_elem()
                        ));
                    }
                }

                if !v_match {
                    level_mismatches[level] += 1;
                    let cpu_bpe = cpu_v_fmts[b].bits_per_elem();
                    let cuda_bpe = cuda_v.bits_per_elem();
                    if (cpu_bpe - cuda_bpe).abs() < 0.01 {
                        level_bpe_ties[level] += 1;
                    } else {
                        level_margin_count[level] += 1;
                    }
                    if level_first_mismatches[level].len() < 5 {
                        level_first_mismatches[level].push(format!(
                            "    L{} tok{} blk{} V: CPU={}({:.1}bpe) CUDA={}({:.1}bpe)",
                            chunk.layer_idx,
                            chunk.token_start,
                            b,
                            cpu_v_fmts[b],
                            cpu_bpe,
                            cuda_v,
                            cuda_bpe
                        ));
                    }
                }
            }
        }

        grand_total += level_total[level];
        grand_mismatches += level_mismatches[level];
    }

    // ── Results table ──
    println!(
        "\n  {:4}  {:>9}  {:>9}  {:>10}  {:>8}  {:>8}  {:>7}",
        "Mode", "Decisions", "Mismatch", "Mismatch%", "BPE-Tie", "Rel-Lo", "Rel-Hi"
    );
    println!("  {}", "─".repeat(76));
    for level in 0..10 {
        let pct = 100.0 * level_mismatches[level] as f64 / level_total[level].max(1) as f64;
        let status = if pct == 0.0 {
            "PASS"
        } else if pct < 0.5 {
            "FP-OK"
        } else if pct < 1.0 {
            "WARN"
        } else {
            "HIGH"
        };
        println!(
            "  C{level}   {:>8}  {:>8}  {:>9.4}%  {:>7}  {:>7}  {:>7}  {status}",
            level_total[level],
            level_mismatches[level],
            pct,
            level_bpe_ties[level],
            level_relevance_skips[level][0],
            level_relevance_skips[level][1],
        );
        for m in &level_first_mismatches[level] {
            println!("{m}");
        }
    }
    let grand_pct = 100.0 * grand_mismatches as f64 / grand_total.max(1) as f64;
    println!("  {}", "─".repeat(76));
    println!("  TOTAL: {grand_total} decisions, {grand_mismatches} mismatches ({grand_pct:.4}%)");

    // Margin analysis
    let global_max_margin: f64 = level_max_margin.iter().cloned().fold(0.0, f64::max);
    let total_diffs: usize = level_margin_count.iter().sum();
    let total_ties: usize = level_bpe_ties.iter().sum();
    println!(
        "  BPE-Tie: {total_ties}  BPE-Diff: {total_diffs}  Max margin: {global_max_margin:.6}"
    );
    println!("{sep}");

    // Hard assertions (same as the float test)
    assert!(
        grand_pct < 0.5,
        "R16 Q-projected mismatch rate {grand_pct:.4}% exceeds 0.5% tolerance"
    );
    assert!(
        global_max_margin < 0.10,
        "R16 Q-projected max margin {global_max_margin:.6} exceeds 10% envelope"
    );
}
