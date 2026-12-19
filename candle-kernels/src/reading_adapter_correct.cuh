// The reading adapter's correction of an attention launch's rows
// (docs/kv_reading_adapter.md §3.3), after the attention kernel.
//
// The attention kernel left, per (row, split), a sum per class present
// (scaled to the max beside it) and the split's classes as a bitmask
// (`AdapterSel`). With x_c the merged, normalised sum of class c, the row's
// correction is W_xᵀ·Σ_c x_c + Σ_c W_cᵀ·(A·x_c) (`AdapterWeights`, the KV
// head's block). Two launches spread it over the card — a decode step has
// few rows, and one block per row walking every class in series left the
// card idle (measured: 191 µs a step at batch 1 over a 40-section knowledge
// base, against 11 µs for the combine itself):
//
//   `ra_merge_kernel`   a block per (row, class): the class's sum merged across
//                       the live splits under the output's own log-sum-exp
//                       weights, normalised, and projected through A;
//   `ra_correct_kernel` a block per (row, 32 output dims): eight threads a
//                       dim over the 256 + classes·rank inputs, reduced, and
//                       written to the decode combine's input or added to the
//                       prefill's output.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "reading_adapter.cuh"

#define RA_LN2 0.6931471805599453f
#define RA_RANK_MAX 32
#define RA_WARP 32

// The row's log-sum-exp over its splits, natural log: gm and 1 / L. Every
// thread of the block returns both.
template <int THREADS>
__device__ __forceinline__ void ra_row_softmax(const float* ml, int num_splits, float& gm,
                                               float& inv) {
    __shared__ float s_red[THREADS / RA_WARP];
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    float m = -1e38f;
    for (int s = t; s < num_splits; s += THREADS) m = fmaxf(m, ml[(int64_t)s * 2]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (lane == 0) s_red[warp] = m;
    __syncthreads();
    m = s_red[0];
    #pragma unroll
    for (int w = 1; w < THREADS / RA_WARP; ++w) m = fmaxf(m, s_red[w]);
    __syncthreads();
    float l = 0.f;
    for (int s = t; s < num_splits; s += THREADS) {
        const float2 v = *reinterpret_cast<const float2*>(ml + (int64_t)s * 2);
        if (v.y != 0.f) l += v.y * expf(v.x - m);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
    if (lane == 0) s_red[warp] = l;
    __syncthreads();
    l = 0.f;
    #pragma unroll
    for (int w = 0; w < THREADS / RA_WARP; ++w) l += s_red[w];
    gm = m;
    inv = __fdividef(1.f, fmaxf(l, 1e-10f));
}

// The most splits a launch's rows are cut into (the decode's MAX_SPLITS).
#define RA_MAX_SPLITS 256

// Block (row, class c), HEAD_DIM threads, thread d owning dim d. `m_scale`
// turns the attention kernel's class maxes into natural log (ln 2 for the
// decode tile kernel's log2, 1 for the prefill kernel's natural log). A class
// no split of the row summed writes nothing: the row's union of classes
// (`cls_union`, written by the class-0 block) says which the correct kernel
// reads.
template <int HEAD_DIM>
__global__ void ra_merge_kernel(
    AdapterSel ad,
    AdapterWeights aw,
    const float* __restrict__ partial_ml,   // [row][split][2], natural log
    int num_splits,
    int row_heads,
    int n_kv_head,
    float m_scale
) {
    const int row = (int)blockIdx.x;
    const int c = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int warp = d >> 5, lane = d & 31;
    const int head = row % row_heads;
    const int kv = head / (row_heads / n_kv_head);
    const int64_t pres_base = (int64_t)row * num_splits;

    // The splits' masks, loaded at once, and their union.
    __shared__ uint32_t s_pres[RA_MAX_SPLITS];
    __shared__ uint32_t s_union;
    if (d == 0) s_union = 0u;
    __syncthreads();
    uint32_t mine = 0u;
    for (int s = d; s < num_splits; s += HEAD_DIM) {
        const uint32_t p = ad.present[pres_base + s];
        s_pres[s] = p;
        mine |= p;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mine |= __shfl_xor_sync(0xffffffffu, mine, off);
    if (lane == 0 && mine != 0u) atomicOr(&s_union, mine);
    __syncthreads();
    const uint32_t classes = s_union;
    if (c == 0 && d == 0) ad.cls_union[row] = classes;
    if (!((classes >> c) & 1u)) return;

    float gm, inv;
    ra_row_softmax<HEAD_DIM>(partial_ml + (int64_t)row * num_splits * 2, num_splits, gm, inv);
    float x = 0.f;
    for (int s = 0; s < num_splits; ++s) {
        if (!((s_pres[s] >> c) & 1u)) continue;
        const int64_t base = ((int64_t)row * num_splits + s) * RA_CLASSES + c;
        x += ad.acc[base * HEAD_DIM + d] * expf(ad.cls_m[base * RA_SLOTS] * m_scale - gm);
    }
    x *= inv;
    ad.x[((int64_t)row * RA_CLASSES + c) * HEAD_DIM + d] = x;

    // A·x_c: warp w the rank rows w, w + warps, …, each lane eight dims.
    __shared__ float s_x[HEAD_DIM];
    s_x[d] = x;
    __syncthreads();
    const int rank = aw.rank;
    const __nv_bfloat16* a = (const __nv_bfloat16*)aw.a + (int64_t)kv * rank * HEAD_DIM;
    constexpr int WARPS = HEAD_DIM / RA_WARP;
    for (int k = warp; k < rank; k += WARPS) {
        const __nv_bfloat16* ar = a + (int64_t)k * HEAD_DIM;
        float u = 0.f;
        #pragma unroll
        for (int e = lane; e < HEAD_DIM; e += RA_WARP) u += __bfloat162float(ar[e]) * s_x[e];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) u += __shfl_xor_sync(0xffffffffu, u, off);
        if (lane == 0) ad.u[((int64_t)row * RA_CLASSES + c) * RA_RANK_MAX + k] = u;
    }
}

// The value an output row of type O holds, and the type O of a value.
template <typename O> __device__ __forceinline__ float ra_load(O v);
template <> __device__ __forceinline__ float ra_load<float>(float v) { return v; }
template <> __device__ __forceinline__ float ra_load<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float ra_load<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <typename O> __device__ __forceinline__ O ra_store(float v);
template <> __device__ __forceinline__ float ra_store<float>(float v) { return v; }
template <> __device__ __forceinline__ __half ra_store<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 ra_store<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

// Block (row, 32-dim tile), 256 threads: thread (part, j) sums output dim
// 32·tile + j over its eighth of the inputs — the 256 dims of Σ_c x_c under
// W_x, then the present classes' rank rows under their cores. With `add_to`
// null the correction goes to `ad.corr` for the decode combine; otherwise it
// is added to the row of `add_to` ([row][HEAD_DIM], the prefill's output). A
// row that read no corrected chunk has nothing to add.
template <int HEAD_DIM, typename O>
__global__ void ra_correct_kernel(AdapterSel ad, AdapterWeights aw, int row_heads, int n_kv_head,
                                  O* add_to) {
    constexpr int THREADS = 256;
    constexpr int PARTS = THREADS / 32;
    const int row = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int j = t & 31;
    const int part = t >> 5;
    const int dim = (int)blockIdx.y * 32 + j;
    const int head = row % row_heads;
    const int kv = head / (row_heads / n_kv_head);
    const int rank = aw.rank;
    const uint32_t classes = ad.cls_union[row];
    const int64_t at = (int64_t)row * HEAD_DIM + dim;
    if (classes == 0u) {
        if (add_to == nullptr && part == 0) ad.corr[at] = 0.f;
        return;
    }
    const int n_cls = __popc(classes);

    __shared__ float s_xp[HEAD_DIM];
    __shared__ float s_u[RA_CLASSES * RA_RANK_MAX];
    __shared__ uint8_t s_cls[RA_CLASSES];
    __shared__ float s_part[PARTS][32];
    if (t == 0) {
        int n = 0;
        for (uint32_t rest = classes; rest != 0u; rest &= rest - 1u) s_cls[n++] = (uint8_t)(__ffs(rest) - 1);
    }
    __syncthreads();
    const float* xr = ad.x + (int64_t)row * RA_CLASSES * HEAD_DIM;
    for (int e = t; e < HEAD_DIM; e += THREADS) {
        float s = 0.f;
        for (int i = 0; i < n_cls; ++i) s += xr[(int64_t)s_cls[i] * HEAD_DIM + e];
        s_xp[e] = s;
    }
    const float* ur = ad.u + (int64_t)row * RA_CLASSES * RA_RANK_MAX;
    for (int i = t; i < n_cls * rank; i += THREADS) {
        const int ci = i / rank, k = i - ci * rank;
        s_u[i] = ur[(int)s_cls[ci] * RA_RANK_MAX + k];
    }
    __syncthreads();

    const __nv_bfloat16* wx = (const __nv_bfloat16*)aw.w_x + (int64_t)kv * HEAD_DIM * HEAD_DIM;
    const __nv_bfloat16* wc =
        (const __nv_bfloat16*)aw.w_core + (int64_t)kv * RA_CLASSES * rank * HEAD_DIM;
    float acc = 0.f;
    for (int e = part; e < HEAD_DIM; e += PARTS)
        acc += __bfloat162float(wx[(int64_t)e * HEAD_DIM + dim]) * s_xp[e];
    for (int i = part; i < n_cls * rank; i += PARTS) {
        const int ci = i / rank, k = i - ci * rank;
        acc += __bfloat162float(wc[((int64_t)s_cls[ci] * rank + k) * HEAD_DIM + dim]) * s_u[i];
    }
    s_part[part][j] = acc;
    __syncthreads();
    if (part == 0) {
        float s = 0.f;
        #pragma unroll
        for (int p = 0; p < PARTS; ++p) s += s_part[p][j];
        if (add_to != nullptr) add_to[at] = ra_store<O>(ra_load<O>(add_to[at]) + s);
        else ad.corr[at] = s;
    }
}
