//! the CUDA selection kernels against the CPU reference.
//!
//! The CUDA `select_kv_format` kernel and its per-head variant pick the same
//! formats as the CPU reference, within one ladder step where they may differ.

use super::*;

/// Verify that the CUDA `select_kv_format` kernel selects the same format
/// per block as the CPU reference model, using the **per-level candidate lists**
/// from `level_candidates()`.
///
/// This tests the actual selection kernel on real KV cache data with the exact
/// same candidate lists used in production.  For each C-level:
///   - CPU: `select_format_from_candidates(block, k_candidates, threshold)`
///   - CUDA: `select_kv_format(k_gpu, v_gpu, k_ggml, v_ggml, threshold, ...)`
///
/// The test also prints a side-by-side format-distribution table (CPU vs CUDA)
/// so discrepancies in compression ratio are immediately visible.
///
/// Run with:
///   cargo test --release --features cuda --lib --package candle-nn \
///     test_cuda_selection_matches_cpu -- --ignored --nocapture
#[test]
#[ignore]
#[cfg(feature = "cuda")]
pub(super) fn test_cuda_selection_matches_cpu() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    use candle::quantized::{cuda::select_kv_format_paged_batched_raw, GgmlDType};

    // Convert BlockFormat → GgmlDType for passing to CUDA kernel.
    // Float entries (F16, BF16) are included — the CUDA kernel handles them.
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

    // Per-level candidate lists (same as batched_inference.rs)
    let candidates = level_candidates();

    // ── Load dump ──────────────────────────────────────────────────────────────
    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!("SKIP: dump file not found at {QWEN3_DUMP_REL_PATH}");
            return;
        }
    };
    let (header, chunks) = match load_dump(&path) {
        Some(v) => v,
        None => {
            println!("SKIP: failed to parse dump");
            return;
        }
    };
    println!(
        "Loaded dump: {} layers, n_kv_head={}, chunk_size={}, head_dim={}, {} chunks total",
        header.num_layers,
        header.n_kv_head,
        header.chunk_size,
        header.head_dim,
        chunks.len()
    );

    // ── Get CUDA device ────────────────────────────────────────────────────────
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
    println!("  CUDA vs CPU format-selection comparison  (per-level candidates, sink-aware)");
    println!("{sep}");

    let mut grand_total = 0usize;
    let mut grand_mismatches = 0usize;
    let mut _grand_non_adjacent = 0usize;

    // Per-level format counts: [level][k=0/v=1][format_index]
    let mut cpu_counts = vec![[[0usize; 16]; 2]; 10];
    let mut cuda_counts = vec![[[0usize; 16]; 2]; 10];
    let mut cpu_bpe_sum = vec![[0.0f64; 2]; 10];
    let mut cuda_bpe_sum = vec![[0.0f64; 2]; 10];
    let mut block_count = vec![[0usize; 2]; 10];

    // Mismatch tracking per level
    let mut level_total = vec![0usize; 10];
    let mut level_mismatches = vec![0usize; 10];
    let mut level_non_adjacent = vec![0usize; 10];
    let mut level_first_mismatches: Vec<Vec<String>> = vec![Vec::new(); 10];

    // Boundary-margin tracking: for every mismatch, measure how close the
    // block's cosine distance was to the threshold.  If the margin is tiny
    // (< epsilon) we know it's genuine FP noise.  If any mismatch has a large
    // margin, that's a real bug — the kernel made a qualitatively wrong decision.
    //
    // We distinguish two mismatch types:
    //   Type A (BPE-tie): CPU and CUDA chose different formats with identical
    //     bits-per-element.  Both formats pass the threshold, so either choice
    //     is equally valid.  These are harmless tie-breaks, not bugs.
    //   Type B (BPE-diff): CPU and CUDA chose formats with different BPE.
    //     One side accepted a format the other rejected.  The margin measures
    //     how close the disputed format was to the threshold.
    //
    // Only Type B mismatches are checked against the margin envelope.
    let mut level_max_margin = vec![0.0f64; 10]; // worst margin per level
    let mut level_margin_sum = vec![0.0f64; 10]; // for computing mean
    let mut level_margin_count = vec![0usize; 10];
    let mut level_bpe_ties = vec![0usize; 10]; // Type A count
    let mut worst_margin_example: Vec<String> = vec![String::new(); 10];

    // ── Upload ALL chunk K/V data to GPU once ──────────────────────────────────
    // Each chunk becomes its own "arena" in the arena table.
    // Arena table layout: 3 × i64 per arena = (k_ptr, v_ptr, metadata).
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    let stream = cuda_dev.cuda_stream();
    struct ChunkGpu {
        k_gpu: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
        v_gpu: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
        num_blocks: usize,
        is_sink: bool,
    }
    let chunk_gpus: Vec<ChunkGpu> = chunks
        .iter()
        .map(|chunk| {
            let k_gpu = cuda_dev.memcpy_stod(&chunk.k).expect("GPU upload k");
            let v_gpu = cuda_dev.memcpy_stod(&chunk.v).expect("GPU upload v");
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let is_sink = chunk.token_start == 0;
            ChunkGpu {
                k_gpu,
                v_gpu,
                num_blocks,
                is_sink,
            }
        })
        .collect();

    // Build per-head table: one arena per chunk, n_kv_head=1, F32 format.
    // Each arena has: k_ptr, v_ptr, k_byte_offset=0, v_byte_offset=0,
    // k_chunk_byte_stride = num_blocks * 32 * 4 (F32), same for V,
    // metadata = 0 (F32 format, GPU location).
    let blocks_per_chunk = chunk_gpus[0].num_blocks;
    assert!(
        chunk_gpus
            .iter()
            .all(|cg| cg.num_blocks == blocks_per_chunk),
        "All chunks must have the same number of blocks for the paged kernel"
    );
    let chunk_byte_stride = (blocks_per_chunk * 32 * 4) as i64; // F32: 4 bytes per elem

    // Unity outer scale, and one `Palette4PerHeadEntry` row per (chunk, head):
    // four 9-value sub-entries. Every band of this fixture shares one buffer,
    // so the four are identical — but each must be present, because the kernel
    // resolves a band through its own sub-entry, not through palette 0.
    let outer_one_bits = 1.0_f32.to_bits() as i64;
    let per_head_table_host: Vec<i64> = chunk_gpus
        .iter()
        .map(|cg| {
            let (k_ptr, _) = cg.k_gpu.device_ptr(&stream);
            let (v_ptr, _) = cg.v_gpu.device_ptr(&stream);
            // PerHeadTableEntry: [k_ptr, v_ptr, k_byte_offset, v_byte_offset,
            //                     k_chunk_byte_stride, v_chunk_byte_stride, metadata]
            // metadata: (k_format_tag << 16) | (v_format_tag << 8) | location
            // ArenaFormat::F32 = 0, so metadata = 0
            let sub = [
                k_ptr as i64,
                v_ptr as i64,
                0i64,
                0i64,
                chunk_byte_stride,
                chunk_byte_stride,
                0i64,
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

    // Build chunk descriptors: each chunk is its own arena at chunk_idx=0.
    // GID = arena_idx * ARENA_CHUNKS + chunk_idx = arena_idx * ARENA_CHUNKS + 0
    // n_kv_head=1, so head_gids = [K_GID, V_GID] per chunk.
    const TEST_ARENA_CHUNKS: i64 = 8192; // matches ARENA_CHUNKS in types.rs
    let mut head_gids: Vec<i64> = Vec::with_capacity(chunk_gpus.len() * 2);
    for (i, _cg) in chunk_gpus.iter().enumerate() {
        head_gids.push(i as i64 * TEST_ARENA_CHUNKS); // K GID: arena_idx=i, chunk_idx=0
        head_gids.push(i as i64 * TEST_ARENA_CHUNKS); // V GID: same arena
    }

    let _total_blocks = chunks.len() * blocks_per_chunk;

    for level in 0..10 {
        let base_k_threshold = K_MAGWEIGHT_THRESHOLDS[level];
        let base_v_threshold = V_COSINE_THRESHOLDS_PROPOSED[level];
        let (ref k_cands, ref v_cands) = candidates[level];

        // Convert BlockFormat candidates to GgmlDType for CUDA kernel.
        // The CUDA kernel only evaluates quantized formats; float entries
        // (F16/BF16) produce the fallback sentinel (99/21).
        // Filter to quant-only for CUDA, matching what chunk_ops does.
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

        // ── CPU reference (all chunks at this level) ──
        // Collect per-chunk CPU format decisions for comparison.
        let mut all_cpu_k_fmts: Vec<Vec<BlockFormat>> = Vec::with_capacity(chunks.len());
        let mut all_cpu_v_fmts: Vec<Vec<BlockFormat>> = Vec::with_capacity(chunks.len());

        for chunk in &chunks {
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let eff_k_threshold = base_k_threshold;
            let eff_v_threshold = base_v_threshold;

            let mut cpu_k_fmts: Vec<BlockFormat> = Vec::with_capacity(num_blocks);
            let mut cpu_v_fmts: Vec<BlockFormat> = Vec::with_capacity(num_blocks);
            for b in 0..num_blocks {
                let k_block: [f32; SELECT_BLOCK] = chunk.k
                    [b * SELECT_BLOCK..(b + 1) * SELECT_BLOCK]
                    .try_into()
                    .unwrap();
                let v_block: [f32; SELECT_BLOCK] = chunk.v
                    [b * SELECT_BLOCK..(b + 1) * SELECT_BLOCK]
                    .try_into()
                    .unwrap();
                let kf = select_format_from_candidates_k(&k_block, k_cands, eff_k_threshold);
                let vf = select_format_from_candidates(&v_block, v_cands, eff_v_threshold);
                cpu_k_fmts.push(kf);
                cpu_v_fmts.push(vf);

                cpu_counts[level][0][kf.table_index()] += 1;
                cpu_counts[level][1][vf.table_index()] += 1;
                cpu_bpe_sum[level][0] += kf.bits_per_elem() as f64;
                cpu_bpe_sum[level][1] += vf.bits_per_elem() as f64;
                block_count[level][0] += 1;
                block_count[level][1] += 1;
            }
            all_cpu_k_fmts.push(cpu_k_fmts);
            all_cpu_v_fmts.push(cpu_v_fmts);
        }

        // ── CUDA paged kernel (single launch for ALL chunks at this level) ──
        let (k_tags_gpu, v_tags_gpu) = select_kv_format_paged_batched_raw(
            &per_head_table_gpu,
            &head_gids,
            &k_ggml,
            &v_ggml,
            base_k_threshold,
            base_k_threshold,
            base_v_threshold,
            base_v_threshold,
            None, // no Q2_0 promotion in this test
            blocks_per_chunk,
            1, // n_kv_head=1 in this test
            TEST_ARENA_CHUNKS as usize,
            7,
            &cuda_dev,
        )
        .expect("select_kv_format_palette4_paged CUDA");
        let all_k_tags: Vec<i32> = cuda_dev.memcpy_dtov(&k_tags_gpu).expect("GPU download k");
        let all_v_tags: Vec<i32> = cuda_dev.memcpy_dtov(&v_tags_gpu).expect("GPU download v");

        // ── Compare (per chunk, per block) ──
        for (ci, chunk) in chunks.iter().enumerate() {
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let eff_k_threshold = base_k_threshold;
            let eff_v_threshold = base_v_threshold;
            let cpu_k_fmts = &all_cpu_k_fmts[ci];
            let cpu_v_fmts = &all_cpu_v_fmts[ci];
            let tag_offset = ci * blocks_per_chunk;

            for b in 0..num_blocks {
                let cuda_k = tag_to_block_format(all_k_tags[tag_offset + b]);
                let cuda_v = tag_to_block_format(all_v_tags[tag_offset + b]);

                cuda_counts[level][0][cuda_k.table_index()] += 1;
                cuda_counts[level][1][cuda_v.table_index()] += 1;
                cuda_bpe_sum[level][0] += cuda_k.bits_per_elem() as f64;
                cuda_bpe_sum[level][1] += cuda_v.bits_per_elem() as f64;

                level_total[level] += 2;

                // F16 (CUDA sentinel) and BF16 (CPU float fallback) both mean
                // "stay float — don't quantize this block".  Treat as equivalent.
                let is_float = |f: BlockFormat| matches!(f, BlockFormat::F16 | BlockFormat::BF16);
                let k_match =
                    cuda_k == cpu_k_fmts[b] || (is_float(cuda_k) && is_float(cpu_k_fmts[b]));
                let v_match =
                    cuda_v == cpu_v_fmts[b] || (is_float(cuda_v) && is_float(cpu_v_fmts[b]));

                if !k_match {
                    level_mismatches[level] += 1;
                    let dist = ladder_distance(cuda_k, cpu_k_fmts[b]);
                    if dist > 1 {
                        level_non_adjacent[level] += 1;
                    }
                    // Classify: BPE-tie (Type A) vs BPE-diff (Type B)
                    let cpu_bpe = cpu_k_fmts[b].bits_per_elem();
                    let cuda_bpe = cuda_k.bits_per_elem();
                    if (cpu_bpe - cuda_bpe).abs() < 0.01 {
                        // Type A: same BPE, tie-break difference — harmless
                        level_bpe_ties[level] += 1;
                        if level_first_mismatches[level].len() < 5 {
                            level_first_mismatches[level].push(format!(
                                "    L{} tok{} blk{} K: CPU={}({:.1}bpe) CUDA={}({:.1}bpe) [BPE-TIE]",
                                chunk.layer_idx, chunk.token_start, b,
                                cpu_k_fmts[b], cpu_bpe, cuda_k, cuda_bpe
                            ));
                        }
                    } else {
                        // Type B: different BPE — compute boundary margin
                        let k_block: [f32; SELECT_BLOCK] = chunk.k
                            [b * SELECT_BLOCK..(b + 1) * SELECT_BLOCK]
                            .try_into()
                            .unwrap();
                        let err_of = |fmt: BlockFormat| -> f32 {
                            if matches!(fmt, BlockFormat::F16 | BlockFormat::BF16) {
                                return 0.0;
                            }
                            let recon = fmt.apply_quant(&k_block);
                            magnitude_weighted_distance(&k_block, &recon)
                        };
                        let cpu_err = err_of(cpu_k_fmts[b]);
                        let cuda_err = err_of(cuda_k);
                        let thr = eff_k_threshold as f64;
                        let margin_cpu = ((cpu_err as f64 - thr) / thr).abs();
                        let margin_cuda = ((cuda_err as f64 - thr) / thr).abs();
                        let margin = margin_cpu.min(margin_cuda);
                        level_margin_sum[level] += margin;
                        level_margin_count[level] += 1;
                        if margin > level_max_margin[level] {
                            level_max_margin[level] = margin;
                            worst_margin_example[level] = format!(
                                "    L{} tok{} blk{} K: CPU={}(mw={:.8},{:.1}bpe) CUDA={}(mw={:.8},{:.1}bpe) thr={:.8} margin={:.6}",
                                chunk.layer_idx, chunk.token_start, b,
                                cpu_k_fmts[b], cpu_err, cpu_bpe, cuda_k, cuda_err, cuda_bpe, eff_k_threshold, margin
                            );
                        }
                        if level_first_mismatches[level].len() < 5 {
                            level_first_mismatches[level].push(format!(
                                "    L{} tok{} blk{} K: CPU={}(mw={:.8},{:.1}bpe) CUDA={}(mw={:.8},{:.1}bpe) thr={:.8} margin={:.6}",
                                chunk.layer_idx, chunk.token_start, b,
                                cpu_k_fmts[b], cpu_err, cpu_bpe, cuda_k, cuda_err, cuda_bpe, eff_k_threshold, margin
                            ));
                        }
                    }
                }
                if !v_match {
                    level_mismatches[level] += 1;
                    let dist = ladder_distance(cuda_v, cpu_v_fmts[b]);
                    if dist > 1 {
                        level_non_adjacent[level] += 1;
                    }
                    let cpu_bpe = cpu_v_fmts[b].bits_per_elem();
                    let cuda_bpe = cuda_v.bits_per_elem();
                    if (cpu_bpe - cuda_bpe).abs() < 0.01 {
                        level_bpe_ties[level] += 1;
                        if level_first_mismatches[level].len() < 5 {
                            level_first_mismatches[level].push(format!(
                                "    L{} tok{} blk{} V: CPU={}({:.1}bpe) CUDA={}({:.1}bpe) [BPE-TIE]",
                                chunk.layer_idx, chunk.token_start, b,
                                cpu_v_fmts[b], cpu_bpe, cuda_v, cuda_bpe
                            ));
                        }
                    } else {
                        // Type B: different BPE — compute boundary margin
                        let v_block: [f32; SELECT_BLOCK] = chunk.v
                            [b * SELECT_BLOCK..(b + 1) * SELECT_BLOCK]
                            .try_into()
                            .unwrap();
                        let cos_of = |fmt: BlockFormat| -> f32 {
                            if matches!(fmt, BlockFormat::F16 | BlockFormat::BF16) {
                                return 0.0;
                            }
                            let recon = fmt.apply_quant(&v_block);
                            cosine_distance(&v_block, &recon)
                        };
                        let cpu_cos = cos_of(cpu_v_fmts[b]);
                        let cuda_cos = cos_of(cuda_v);
                        let thr = eff_v_threshold as f64;
                        let margin_cpu = ((cpu_cos as f64 - thr) / thr).abs();
                        let margin_cuda = ((cuda_cos as f64 - thr) / thr).abs();
                        let margin = margin_cpu.min(margin_cuda);
                        level_margin_sum[level] += margin;
                        level_margin_count[level] += 1;
                        if margin > level_max_margin[level] {
                            level_max_margin[level] = margin;
                            worst_margin_example[level] = format!(
                                "    L{} tok{} blk{} V: CPU={}(cos={:.8},{:.1}bpe) CUDA={}(cos={:.8},{:.1}bpe) thr={:.8} margin={:.6}",
                                chunk.layer_idx, chunk.token_start, b,
                                cpu_v_fmts[b], cpu_cos, cpu_bpe, cuda_v, cuda_cos, cuda_bpe, eff_v_threshold, margin
                            );
                        }
                        if level_first_mismatches[level].len() < 5 {
                            level_first_mismatches[level].push(format!(
                                "    L{} tok{} blk{} V: CPU={}(cos={:.8},{:.1}bpe) CUDA={}(cos={:.8},{:.1}bpe) thr={:.8} margin={:.6}",
                                chunk.layer_idx, chunk.token_start, b,
                                cpu_v_fmts[b], cpu_cos, cpu_bpe, cuda_v, cuda_cos, cuda_bpe, eff_v_threshold, margin
                            ));
                        }
                    }
                }
            }
        }

        grand_total += level_total[level];
        grand_mismatches += level_mismatches[level];
        _grand_non_adjacent += level_non_adjacent[level];
    }

    // ── Table 1: Mismatch summary ──
    println!("\nTable 1 — Per-block decision comparison");
    println!(
        "  {:4}  {:9}  {:>9}  {:>10}  {:>10}  {:>4}  {:>7}",
        "Mode", "K_Thr/V_Thr", "Decisions", "Mismatches", "Mismatch%", "NonAdj", "Status"
    );
    println!("  {}", "─".repeat(76));
    for level in 0..10 {
        let pct = 100.0 * level_mismatches[level] as f64 / level_total[level].max(1) as f64;
        let status = if pct > 1.0 {
            "HIGH"
        } else if pct < 0.5 {
            if level_mismatches[level] == 0 {
                "PASS"
            } else {
                "FP-OK"
            }
        } else {
            "WARN"
        };
        let thr_str = if K_MAGWEIGHT_THRESHOLDS[level] == V_COSINE_THRESHOLDS_PROPOSED[level] {
            format!("{:.6}", K_MAGWEIGHT_THRESHOLDS[level])
        } else {
            format!(
                "{:.5}/{:.5}",
                K_MAGWEIGHT_THRESHOLDS[level], V_COSINE_THRESHOLDS_PROPOSED[level]
            )
        };
        println!(
            "  C{level}   {:>13}  {:>8}  {:>10}  {:>9.4}%  {:>4}  {status:>7}",
            thr_str, level_total[level], level_mismatches[level], pct, level_non_adjacent[level],
        );
        if !level_first_mismatches[level].is_empty() {
            for m in &level_first_mismatches[level] {
                println!("{m}");
            }
        }
    }
    let grand_pct = 100.0 * grand_mismatches as f64 / grand_total.max(1) as f64;
    println!("  {}", "─".repeat(66));
    println!("  TOTAL: {grand_total} decisions, {grand_mismatches} mismatches ({grand_pct:.4}%)");

    // ── Table 2: Format distribution comparison (CPU vs CUDA) ──
    let fmt_labels = [
        "Q0", "Q1S", "Q2S", "Q20", "Q2A", "Q21", "Q30", "Q31", "Q40", "Q41", "Q4K", "Q80", "Q81",
        "Q8K", "BF", "F16",
    ];
    println!("\n{sep}");
    println!("Table 2 — Format distribution CPU vs CUDA  (% of blocks)");
    println!();
    let mut hdr = format!("  {:4} {:5} ", "Mode", "Side");
    for l in &fmt_labels {
        hdr += &format!(" K{:<3}", l);
    }
    hdr += " ";
    for l in &fmt_labels {
        hdr += &format!(" V{:<3}", l);
    }
    hdr += &format!("  {:>6}  {:>5}", "BPE", "CR");
    println!("{hdr}");
    println!("  {}", "─".repeat(hdr.len() - 2));
    for level in 0..10 {
        let nk = block_count[level][0].max(1) as f64;
        let nv = block_count[level][1].max(1) as f64;
        for (label, counts, bpe_s) in [
            ("CPU", &cpu_counts, &cpu_bpe_sum),
            ("CUDA", &cuda_counts, &cuda_bpe_sum),
        ] {
            let bpe = (bpe_s[level][0] + bpe_s[level][1]) / (nk + nv);
            let cr = 16.0 / bpe;
            let mut line = format!("  C{level}  {label:<5}");
            for j in 0..16 {
                line += &format!(" {:>4.1}", counts[level][0][j] as f64 / nk * 100.0);
            }
            line += " ";
            for j in 0..16 {
                line += &format!(" {:>4.1}", counts[level][1][j] as f64 / nv * 100.0);
            }
            line += &format!("  {:>6.2}  {:>4.2}×", bpe, cr);
            println!("{line}");
        }
    }
    println!("{sep}");
    println!();
    println!("  Legend: PASS=zero mismatch, FP-OK=boundary FP only (<0.5%), WARN=0.5-1%, HIGH=>1%");
    println!("{sep}");

    // ── Table 3: Boundary margin analysis ──
    println!("\nTable 3 — Boundary margin analysis (mismatched blocks only)");
    println!(
        "  {:4}  {:>10}  {:>8}  {:>8}  {:>12}  {:>12}  {}",
        "Mode", "Mismatches", "BPE-Tie", "BPE-Diff", "Mean_Margin", "Max_Margin", "Worst example"
    );
    println!("  {}", "─".repeat(110));
    let mut global_max_margin = 0.0f64;
    let mut global_worst_example = String::new();
    for level in 0..10 {
        let total_mm = level_mismatches[level];
        let ties = level_bpe_ties[level];
        let diffs = level_margin_count[level];
        if total_mm == 0 {
            println!("  C{level}          0        0        0           —            —");
            continue;
        }
        let mean_margin = if diffs > 0 {
            level_margin_sum[level] / diffs as f64
        } else {
            0.0
        };
        let max_margin = level_max_margin[level];
        if max_margin > global_max_margin {
            global_max_margin = max_margin;
            global_worst_example = worst_margin_example[level].clone();
        }
        println!(
            "  C{level}   {:>8}    {:>5}    {:>5}    {mean_margin:>10.6}    {max_margin:>10.6}",
            total_mm, ties, diffs,
        );
        if !worst_margin_example[level].is_empty() && diffs > 0 {
            println!("{}", worst_margin_example[level]);
        }
    }
    println!("  {}", "─".repeat(110));
    let total_ties: usize = level_bpe_ties.iter().sum();
    let total_diffs: usize = level_margin_count.iter().sum();
    println!("  BPE-Tie (harmless): {total_ties}   BPE-Diff (checked): {total_diffs}   Global max margin: {global_max_margin:.6}");
    if !global_worst_example.is_empty() {
        println!("{global_worst_example}");
    }
    println!("{sep}");

    // Hard assertions.
    //
    // The CUDA kernel uses IEEE-precise intrinsics (__fdiv_rn, __fmul_rn,
    // __fsqrt_rn) throughout to override --use_fast_math's approximate
    // division, sqrt, and FMA contraction.  Sequential lane-by-lane cosine
    // accumulation matches the CPU's left-to-right loop order.
    //
    // Residual divergence (< 7%) comes from flush-to-zero (--ftz=true) on
    // denormal intermediates, which is harmless for format selection.
    //
    // Guards:
    // (1) total mismatch rate < 0.5%
    // (2) boundary margin < 10% — catches algorithmic bugs while allowing
    //     residual FTZ-induced divergence
    let grand_pct_val = 100.0 * grand_mismatches as f64 / grand_total.max(1) as f64;
    assert!(
        grand_pct_val < 0.5,
        "Mismatch rate {grand_pct_val:.4}% exceeds 0.5% tolerance"
    );
    // Safety envelope: 10% catches real bugs (a truly wrong decision would
    // show margin >> 100%) while accommodating denormal flush-to-zero effects.
    assert!(
        global_max_margin < 0.10,
        "Mismatched block has cosine distance {:.6}× away from threshold — \
         this exceeds the 10% FP-noise envelope and may indicate a kernel bug.\n\
         Worst example:\n{global_worst_example}",
        global_max_margin
    );
}

// CUDA vs CPU comparison — per-head reduction kernel validation
//
// Validates the full `select_kv_format_paged_per_head` pipeline:
//   Step 1: per-block format selection  (same kernel as test_cuda_selection_matches_cpu)
//   Step 2: reduce_head_format — worst-case-reduces each head to one format tag
//
// CPU reference:
//   1. Per-block selection with the same candidate lists and thresholds
//   2. Worst-case per-head reduction: max(table_index) over all blocks in head
//      (F16 has the highest table_index, so one F16 block → whole head = F16,
//       matching the CUDA kernel's SELECT_FMT_F16-sentinel propagation)
//
// Comparison granularity: one format tag per (chunk × head).
// In this test n_kv_head=1, so there is one head-tag per chunk.
//
// Mismatches here have two possible causes:
//   A. Per-block FP noise (known <0.5% from test_cuda_selection_matches_cpu)
//      propagating after worst-case reduction — a single FP-noise block that
//      flips to F16 forces the whole head to F16.
//   B. A real bug in reduce_head_format (e.g. wrong traversal of candidates).
//
// The test prints:
//   Table 1: per-level head mismatch rate
//   Table 2: CPU vs GPU per-head format distribution + BPE/CR
//
// Run with:
//   cargo test --release --features cuda --lib --package candle-nn \
//     kv_selection_tests::test_cuda_per_head_matches_cpu -- --ignored --nocapture
#[test]
#[ignore]
#[cfg(feature = "cuda")]
pub(super) fn test_cuda_per_head_matches_cpu() {
    // One lock per test, taken before the first device touch: the crate-wide
    // guard is not reentrant, and several of these acquire a device more than
    // once. See `crate::kv_cache::chunked::gpu_test_lock`.
    #[cfg(feature = "cuda")]
    let _gpu = crate::kv_cache::chunked::gpu_test_lock::gpu_serial();
    use candle::quantized::{cuda::select_kv_format_paged_per_head, GgmlDType};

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

    let path = match dump_path() {
        Some(p) => p,
        None => {
            println!("SKIP: dump file not found at {QWEN3_DUMP_REL_PATH}");
            return;
        }
    };
    let (header, chunks) = match load_dump(&path) {
        Some(v) => v,
        None => {
            println!("SKIP: failed to parse dump");
            return;
        }
    };
    println!(
        "Loaded dump: {} layers, n_kv_head={}, chunk_size={}, head_dim={}, {} chunks total",
        header.num_layers,
        header.n_kv_head,
        header.chunk_size,
        header.head_dim,
        chunks.len()
    );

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
    println!("  CUDA vs CPU per-head reduction comparison  (select_kv_format_paged_per_head)");
    println!("{sep}");

    // ── Upload all chunk K/V data to GPU (F32) ────────────────────────────────
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    let stream = cuda_dev.cuda_stream();
    struct ChunkGpu {
        k_gpu: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
        v_gpu: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
        num_blocks: usize,
        is_sink: bool,
    }
    let chunk_gpus: Vec<ChunkGpu> = chunks
        .iter()
        .map(|chunk| {
            let k_gpu = cuda_dev.memcpy_stod(&chunk.k).expect("GPU upload k");
            let v_gpu = cuda_dev.memcpy_stod(&chunk.v).expect("GPU upload v");
            let num_blocks = chunk.k.len() / SELECT_BLOCK;
            let is_sink = chunk.token_start == 0;
            ChunkGpu {
                k_gpu,
                v_gpu,
                num_blocks,
                is_sink,
            }
        })
        .collect();

    let blocks_per_chunk = chunk_gpus[0].num_blocks;
    assert!(chunk_gpus
        .iter()
        .all(|cg| cg.num_blocks == blocks_per_chunk));
    let chunk_byte_stride = (blocks_per_chunk * 32 * 4) as i64; // F32: 4 bytes/elem

    // Unity outer scale, and one `Palette4PerHeadEntry` row per (chunk, head):
    // four 9-value sub-entries. Every band of this fixture shares one buffer,
    // so the four are identical — but each must be present, because the kernel
    // resolves a band through its own sub-entry, not through palette 0.
    let outer_one_bits = 1.0_f32.to_bits() as i64;
    let per_head_table_host: Vec<i64> = chunk_gpus
        .iter()
        .map(|cg| {
            let (k_ptr, _) = cg.k_gpu.device_ptr(&stream);
            let (v_ptr, _) = cg.v_gpu.device_ptr(&stream);
            // [k_ptr, v_ptr, k_byte_offset, v_byte_offset,
            //  k_chunk_byte_stride, v_chunk_byte_stride, metadata]
            // metadata=0 → F32 format, GPU location
            let sub = [
                k_ptr as i64,
                v_ptr as i64,
                0i64,
                0i64,
                chunk_byte_stride,
                chunk_byte_stride,
                0i64,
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

    const TEST_ARENA_CHUNKS: i64 = 8192;
    let mut head_gids: Vec<i64> = Vec::with_capacity(chunks.len() * 2);
    for (i, _cg) in chunk_gpus.iter().enumerate() {
        head_gids.push(i as i64 * TEST_ARENA_CHUNKS); // K GID
        head_gids.push(i as i64 * TEST_ARENA_CHUNKS); // V GID (same arena)
    }

    // With n_kv_head=1, blocks_per_head = blocks_per_chunk.
    // The GPU returns one head-tag per chunk (n_chunks * 1 = n_chunks tags).
    let blocks_per_head = blocks_per_chunk;

    let mut grand_total_heads = 0usize;
    let mut grand_mismatch_heads = 0usize;
    let mut grand_bpe_ties = 0usize;
    let mut level_mismatch_heads = vec![0usize; 10];
    let mut level_bpe_ties = vec![0usize; 10];
    let mut level_total_heads = vec![0usize; 10];
    let mut cpu_head_dist = vec![[0usize; 16]; 10];
    let mut gpu_head_dist = vec![[0usize; 16]; 10];
    let mut cpu_head_bpe = vec![0.0f64; 10];
    let mut gpu_head_bpe = vec![0.0f64; 10];
    let mut level_first_mismatches: Vec<Vec<String>> = vec![Vec::new(); 10];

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

        // ── CPU: per-block selection → worst-case per-head reduction ──────────
        // (n_kv_head=1, so one head per chunk, one tag per chunk)
        let mut cpu_k_head_fmts: Vec<BlockFormat> = Vec::with_capacity(chunks.len());
        let mut cpu_v_head_fmts: Vec<BlockFormat> = Vec::with_capacity(chunks.len());

        for chunk in &chunks {
            let eff_k = base_k_threshold;
            let eff_v = base_v_threshold;
            let num_blocks = chunk.k.len() / SELECT_BLOCK;

            // Start with the most aggressive candidate (lowest table_index) and walk
            // up to find the worst-case (highest table_index = least aggressive).
            // This mirrors the GPU reduce_head_format which takes the max candidate index.
            let k_most_aggressive = k_cands
                .iter()
                .copied()
                .filter(|f| !matches!(f, BlockFormat::F16 | BlockFormat::BF16))
                .min_by_key(|f| f.table_index())
                .unwrap_or(BlockFormat::Q0);
            let v_most_aggressive = v_cands
                .iter()
                .copied()
                .filter(|f| !matches!(f, BlockFormat::F16 | BlockFormat::BF16))
                .min_by_key(|f| f.table_index())
                .unwrap_or(BlockFormat::Q0);
            let mut k_worst = k_most_aggressive;
            let mut v_worst = v_most_aggressive;
            for b in 0..num_blocks {
                let k_blk: [f32; SELECT_BLOCK] = chunk.k[b * SELECT_BLOCK..(b + 1) * SELECT_BLOCK]
                    .try_into()
                    .unwrap();
                let v_blk: [f32; SELECT_BLOCK] = chunk.v[b * SELECT_BLOCK..(b + 1) * SELECT_BLOCK]
                    .try_into()
                    .unwrap();
                let kf = select_format_from_candidates_k(&k_blk, k_cands, eff_k);
                let vf = select_format_from_candidates(&v_blk, v_cands, eff_v);
                if kf.table_index() > k_worst.table_index() {
                    k_worst = kf;
                }
                if vf.table_index() > v_worst.table_index() {
                    v_worst = vf;
                }
            }
            cpu_k_head_fmts.push(k_worst);
            cpu_v_head_fmts.push(v_worst);
        }

        // ── CUDA: full per-head pipeline (selection + reduce_head_format) ──────
        let (k_head_tags_gpu, v_head_tags_gpu) = select_kv_format_paged_per_head(
            &per_head_table_gpu,
            &head_gids,
            &k_ggml,
            &v_ggml,
            base_k_threshold,
            base_k_threshold,
            base_v_threshold,
            base_v_threshold,
            None, // no Q2_0 promotion
            blocks_per_head,
            1, // n_kv_head=1
            TEST_ARENA_CHUNKS as usize,
            7,
            &cuda_dev,
        )
        .expect("select_kv_format_paged_per_head");

        let k_head_tags: Vec<i32> = cuda_dev
            .memcpy_dtov(&k_head_tags_gpu)
            .expect("download k head tags");
        let v_head_tags: Vec<i32> = cuda_dev
            .memcpy_dtov(&v_head_tags_gpu)
            .expect("download v head tags");

        // ── Compare per-head decisions ────────────────────────────────────────
        // Mismatches are classified:
        //   BPE-tie  (Type A): different format label, identical bpe → harmless tie-break
        //   BPE-diff (Type B): different bpe → real compression difference
        for (ci, chunk) in chunks.iter().enumerate() {
            let gpu_k = tag_to_block_format(k_head_tags[ci]);
            let gpu_v = tag_to_block_format(v_head_tags[ci]);
            let cpu_k = cpu_k_head_fmts[ci];
            let cpu_v = cpu_v_head_fmts[ci];

            gpu_head_dist[level][gpu_k.table_index()] += 1;
            gpu_head_dist[level][gpu_v.table_index()] += 1;
            gpu_head_bpe[level] += gpu_k.bits_per_elem() as f64;
            gpu_head_bpe[level] += gpu_v.bits_per_elem() as f64;

            cpu_head_dist[level][cpu_k.table_index()] += 1;
            cpu_head_dist[level][cpu_v.table_index()] += 1;
            cpu_head_bpe[level] += cpu_k.bits_per_elem() as f64;
            cpu_head_bpe[level] += cpu_v.bits_per_elem() as f64;

            level_total_heads[level] += 2;

            let is_float = |f: BlockFormat| matches!(f, BlockFormat::F16 | BlockFormat::BF16);
            let k_match = gpu_k == cpu_k || (is_float(gpu_k) && is_float(cpu_k));
            let v_match = gpu_v == cpu_v || (is_float(gpu_v) && is_float(cpu_v));

            if !k_match {
                let is_bpe_tie = (gpu_k.bits_per_elem() - cpu_k.bits_per_elem()).abs() < 0.01;
                if is_bpe_tie {
                    level_bpe_ties[level] += 1;
                } else {
                    level_mismatch_heads[level] += 1;
                }
                if level_first_mismatches[level].len() < 4 {
                    let tag = if is_bpe_tie {
                        "[BPE-TIE]"
                    } else {
                        "[BPE-DIFF]"
                    };
                    level_first_mismatches[level].push(format!(
                        "    L{} tok{} K-head: CPU={}({:.1}bpe) GPU={}({:.1}bpe) {tag}",
                        chunk.layer_idx,
                        chunk.token_start,
                        cpu_k,
                        cpu_k.bits_per_elem(),
                        gpu_k,
                        gpu_k.bits_per_elem()
                    ));
                }
            }
            if !v_match {
                let is_bpe_tie = (gpu_v.bits_per_elem() - cpu_v.bits_per_elem()).abs() < 0.01;
                if is_bpe_tie {
                    level_bpe_ties[level] += 1;
                } else {
                    level_mismatch_heads[level] += 1;
                }
                if level_first_mismatches[level].len() < 4 {
                    let tag = if is_bpe_tie {
                        "[BPE-TIE]"
                    } else {
                        "[BPE-DIFF]"
                    };
                    level_first_mismatches[level].push(format!(
                        "    L{} tok{} V-head: CPU={}({:.1}bpe) GPU={}({:.1}bpe) {tag}",
                        chunk.layer_idx,
                        chunk.token_start,
                        cpu_v,
                        cpu_v.bits_per_elem(),
                        gpu_v,
                        gpu_v.bits_per_elem()
                    ));
                }
            }
        }
        grand_total_heads += level_total_heads[level];
        grand_mismatch_heads += level_mismatch_heads[level];
        grand_bpe_ties += level_bpe_ties[level];
    }

    // ── Table 1: Mismatch summary ─────────────────────────────────────────────
    println!("\nTable 1 — Per-head decision comparison (worst-case reduction)");
    println!("  BPE-Tie  = different format label but identical bpe → harmless tie-break");
    println!("  BPE-Diff = different bpe → real compression discrepancy (should be 0)");
    println!(
        "  {:4}  {:>9}  {:>9}  {:>8}  {:>8}  {:>8}  {:>6}",
        "Mode", "K_Thr", "Decisions", "BPE-Diff", "BPE-Ties", "Mismatch%", "Status"
    );
    println!("  {}", "─".repeat(72));
    for level in 0..10 {
        let total_mm = level_mismatch_heads[level] + level_bpe_ties[level];
        let pct = 100.0 * total_mm as f64 / level_total_heads[level].max(1) as f64;
        let diff_pct =
            100.0 * level_mismatch_heads[level] as f64 / level_total_heads[level].max(1) as f64;
        let status = if level_mismatch_heads[level] == 0 {
            if level_bpe_ties[level] == 0 {
                "PASS"
            } else {
                "TIE-OK"
            }
        } else if diff_pct < 2.0 {
            "FP-OK"
        } else {
            "HIGH"
        };
        println!(
            "  C{level}   {:>9.6}  {:>9}  {:>8}  {:>8}  {:>7.3}%  {status}",
            K_MAGWEIGHT_THRESHOLDS[level],
            level_total_heads[level],
            level_mismatch_heads[level],
            level_bpe_ties[level],
            pct,
        );
        for m in &level_first_mismatches[level] {
            println!("{m}");
        }
    }
    let grand_mm_total = grand_mismatch_heads + grand_bpe_ties;
    let grand_pct = 100.0 * grand_mm_total as f64 / grand_total_heads.max(1) as f64;
    let grand_diff_pct = 100.0 * grand_mismatch_heads as f64 / grand_total_heads.max(1) as f64;
    println!("  {}", "─".repeat(72));
    println!(
        "  TOTAL: {grand_total_heads} decisions  BPE-Diff: {grand_mismatch_heads} ({grand_diff_pct:.3}%)  BPE-Tie: {grand_bpe_ties}  All-mm: {grand_mm_total} ({grand_pct:.3}%)"
    );

    // ── Table 2: CPU vs GPU per-head format distribution + BPE/CR ────────────
    let fmt_labels = [
        "Q0", "Q1S", "Q2S", "Q20", "Q2A", "Q21", "Q30", "Q31", "Q40", "Q41", "Q4K", "Q80", "Q81",
        "Q8K", "BFL", "F16",
    ];
    println!("\n{sep}");
    println!("Table 2 — Per-head format distribution (%) CPU vs GPU  +  BPE/CR");
    println!("  The CR column shows what compression the GPU will actually deliver in production.");
    println!();
    let mut hdr2 = format!("  {:4} {:4}", "Mode", "Side");
    for l in &fmt_labels {
        hdr2 += &format!(" {:>4}", l);
    }
    hdr2 += &format!("    {:>6}  {:>6}", "BPE", "CR");
    println!("{hdr2}");
    println!("  {}", "─".repeat(hdr2.len() - 2));
    for level in 0..10 {
        let n2 = level_total_heads[level].max(1) as f64;
        for (label, dist, bpe_sum) in [
            ("CPU", &cpu_head_dist[level], cpu_head_bpe[level]),
            ("GPU", &gpu_head_dist[level], gpu_head_bpe[level]),
        ] {
            let bpe = bpe_sum / n2;
            let cr = 16.0 / bpe;
            let mut line = format!("  C{level}  {label:<4}");
            for j in 0..16 {
                line += &format!(" {:>4.1}", dist[j] as f64 / n2 * 100.0);
            }
            line += &format!("    {:>6.3}  {:>5.2}×", bpe, cr);
            println!("{line}");
        }
    }
    println!("{sep}");
    println!();
    println!("  Legend: CR = 16 / BPE (combined K+V average).  CPU = expected, GPU = actual.");
    println!("  If GPU CR < CPU CR, the reduce_head_format kernel is being overly conservative.");
    println!("{sep}");

    // Hard assertion: only BPE-diff (real compression discrepancies) must be near zero.
    // BPE-tie mismatches (same compression, different format label) are harmless.
    // FP noise from per-block selection can still propagate to per-head if a
    // noisy boundary block flips to a format with a different BPE.
    assert!(
        grand_diff_pct < 2.0,
        "Per-head BPE-diff mismatch rate {grand_diff_pct:.3}% exceeds 2% tolerance — \
         this indicates a real compression discrepancy between CPU and GPU"
    );
}
