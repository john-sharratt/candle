#include "paged_prefill_int8_kernel.cuh"

// INT8 prefix-attention prefill — BF16 Q/K/V/O.
// HEAD_DIMs: 64, 128, 256 (HEAD_DIM % 64 == 0 for in-thread RoPE pairing).
// 256 runs at 2 blocks/SM on a 4-way output-dim split; see i8_dim_split.
extern "C" void run_paged_prefill_int8_bf16(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const uint8_t* headers_ptr,
    const uint32_t* cu_seqlens_q,
    const uint32_t* q_lens,
    const uint32_t* kv_lens,
    void* o_ptr,
    int32_t total_q,
    int32_t batch_size,
    int32_t n_head,
    int32_t n_kv_head,
    int32_t head_dim,
    int32_t max_q_len,
    float softmax_scale,
    const RopeRungs rungs,
    int32_t rope_interleaved,
    cudaStream_t stream,
    const uint32_t* sel_entries,
    const uint32_t* sel_cnt,
    const uint2* sel_pages,
    const uint2* sel_page_win,
    int32_t sel_stride,
    int32_t sel_ratio,
    uint8_t* stage_buf,
    int64_t stage_bytes,
    int64_t stage_positions,
    int32_t stage_min_q_len,
    int32_t stage_max_kv,
    const uint32_t* group_chunks,
    int32_t n_groups,
    int32_t group_blocks,
    int32_t chunk_positions,
    float* carry,
    uint32_t* resume_words,
    const uint64_t* ra_slot_cls,   // the class bias's class tables, one per sequence (null: none)
    AdapterWeights ra_w,           // and this layer's class K offsets (null cls_k: none)
    uint8_t* ra_scratch,           // its scratch, carved from the wave's span
    int64_t ra_scratch_bytes
) {
    const QsaSel sel{sel_entries, sel_cnt, sel_pages, sel_page_win, sel_stride, sel_ratio};
    const AdapterSel ad{ra_slot_cls};
    // The launcher sets the key window per launch.
    const prefill_int8::PrefillKvStage stage{
        stage_buf, stage_positions, stage_min_q_len, 0, prefill_int8::KV_STAGE_UNBOUNDED, 0};
    uint2* resume = reinterpret_cast<uint2*>(resume_words);
    using prefill_int8::launch_paged_prefill_int8;
    switch (head_dim) {
        case 64:
            launch_paged_prefill_int8<__nv_bfloat16, 64>(
                q_ptr, k_ptr, v_ptr, headers_ptr, cu_seqlens_q, q_lens, kv_lens,
                o_ptr, total_q, batch_size, n_head, n_kv_head, max_q_len,
                softmax_scale, rungs, rope_interleaved, stream, sel,
                stage, stage_bytes, stage_max_kv,
                group_chunks, n_groups, group_blocks, chunk_positions, carry, resume, ad, ra_w,
                ra_scratch, ra_scratch_bytes);
            break;
        case 128:
            launch_paged_prefill_int8<__nv_bfloat16, 128>(
                q_ptr, k_ptr, v_ptr, headers_ptr, cu_seqlens_q, q_lens, kv_lens,
                o_ptr, total_q, batch_size, n_head, n_kv_head, max_q_len,
                softmax_scale, rungs, rope_interleaved, stream, sel,
                stage, stage_bytes, stage_max_kv,
                group_chunks, n_groups, group_blocks, chunk_positions, carry, resume, ad, ra_w,
                ra_scratch, ra_scratch_bytes);
            break;
        case 256:
            launch_paged_prefill_int8<__nv_bfloat16, 256>(
                q_ptr, k_ptr, v_ptr, headers_ptr, cu_seqlens_q, q_lens, kv_lens,
                o_ptr, total_q, batch_size, n_head, n_kv_head, max_q_len,
                softmax_scale, rungs, rope_interleaved, stream, sel,
                stage, stage_bytes, stage_max_kv,
                group_chunks, n_groups, group_blocks, chunk_positions, carry, resume, ad, ra_w,
                ra_scratch, ra_scratch_bytes);
            break;
        default:
            fprintf(stderr, "run_paged_prefill_int8_bf16: unsupported head_dim %d\n", head_dim);
            break;
    }
}

// The K/V pre-staging pass alone — BF16 packed K/V.
extern "C" void run_paged_prefill_kv_stage_bf16(
    const void* k_ptr,
    const void* v_ptr,
    const uint8_t* headers_ptr,
    const uint32_t* cu_seqlens_q,
    const uint32_t* q_lens,
    const uint32_t* kv_lens,
    int32_t batch_size,
    int32_t n_kv_head,
    int32_t head_dim,
    const RopeRungs rungs,
    int32_t rope_interleaved,
    cudaStream_t stream,
    uint8_t* stage_buf,
    int64_t stage_bytes,
    int64_t stage_positions,
    int32_t stage_min_q_len,
    int32_t stage_max_kv
) {
    // Every staged sequence whole: the uncut window.
    const prefill_int8::PrefillKvStage stage{
        stage_buf, stage_positions, stage_min_q_len, 0, prefill_int8::KV_STAGE_UNBOUNDED, 0};
    using prefill_int8::launch_paged_prefill_kv_stage_only;
    switch (head_dim) {
        case 64:
            launch_paged_prefill_kv_stage_only<__nv_bfloat16, 64>(
                k_ptr, v_ptr, headers_ptr, cu_seqlens_q, q_lens, kv_lens, batch_size,
                n_kv_head, rungs, rope_interleaved, stream, stage, stage_bytes, stage_max_kv);
            break;
        case 128:
            launch_paged_prefill_kv_stage_only<__nv_bfloat16, 128>(
                k_ptr, v_ptr, headers_ptr, cu_seqlens_q, q_lens, kv_lens, batch_size,
                n_kv_head, rungs, rope_interleaved, stream, stage, stage_bytes, stage_max_kv);
            break;
        case 256:
            launch_paged_prefill_kv_stage_only<__nv_bfloat16, 256>(
                k_ptr, v_ptr, headers_ptr, cu_seqlens_q, q_lens, kv_lens, batch_size,
                n_kv_head, rungs, rope_interleaved, stream, stage, stage_bytes, stage_max_kv);
            break;
        default:
            fprintf(stderr, "run_paged_prefill_kv_stage_bf16: unsupported head_dim %d\n", head_dim);
            break;
    }
}
