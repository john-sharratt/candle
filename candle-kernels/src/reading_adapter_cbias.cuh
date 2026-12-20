// The class bias's row biases (docs/kv_placed_unmask_theory.md §4,
// docs/kv_placed_unmask.md §9.3): for every query row (token·n_head + head in
// prefill, slot·n_q_head + head in decode) and class, `(q·c_class)·mul` — the
// score bias every key of the class takes — at `out[row·(RA_CLASSES + 1) +
// class]`, class 0 (not corrected) zero. `mul` is `−scale` in the prefill
// kernel's natural-log units and `−scale·log2e` in the decode tile kernel's
// log2 units. A class offset is zero in the rotary pairs, so the unrotated
// query gives the dot the rotated one would.
//
// Computed once a launch, ahead of the attention, rather than in every block
// that stages the row: a decode row is staged once per KV split, a prefill
// row once per split and key window, and each staging would otherwise read
// the head's 30 offsets (15 KB) again. The attention then loads its rows' 31
// values.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "reading_adapter.cuh"

// The values a row's bias table holds: the class bias and the 30 classes.
#define RA_CBIAS_STRIDE (RA_CLASSES + 1)

__device__ __forceinline__ float ra_cbias_in(float v) { return v; }
__device__ __forceinline__ float ra_cbias_in(__half v) { return __half2float(v); }
__device__ __forceinline__ float ra_cbias_in(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ void ra_cbias_out(float* o, float v) { *o = v; }
__device__ __forceinline__ void ra_cbias_out(__half* o, float v) { *o = __float2half(v); }

// One block per row; warp w takes classes w, w + warps, …, a lane HEAD_DIM / 32
// of the head's dims, reduced across the warp.
template <typename Q_T, typename OUT_T, int HEAD_DIM>
__global__ void ra_cbias_rows_kernel(
    const Q_T* __restrict__ q,                // [rows][HEAD_DIM], unrotated
    const __nv_bfloat16* __restrict__ cls_k,  // [n_kv_head][RA_CLASSES][HEAD_DIM]
    OUT_T* __restrict__ out,                  // [rows][RA_CBIAS_STRIDE]
    int n_head,
    int n_kv_head,
    float mul
) {
    static_assert(HEAD_DIM % 32 == 0, "a lane takes HEAD_DIM / 32 dims");
    constexpr int PER_LANE = HEAD_DIM / 32;
    const int64_t row = (int64_t)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int warps = (int)blockDim.x >> 5;
    int hpg = n_head / n_kv_head;
    if (hpg < 1) hpg = 1;
    const int kv = (int)(row % n_head) / hpg;
    const Q_T* qrow = q + row * HEAD_DIM;
    float x[PER_LANE];
    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) x[i] = ra_cbias_in(qrow[lane + 32 * i]);
    const __nv_bfloat16* ck = cls_k + (int64_t)kv * RA_CLASSES * HEAD_DIM;
    OUT_T* o = out + row * RA_CBIAS_STRIDE;
    if (threadIdx.x == 0) ra_cbias_out(o, 0.f);
    for (int c = warp; c < RA_CLASSES; c += warps) {
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < PER_LANE; ++i)
            dot += x[i] * __bfloat162float(ck[c * HEAD_DIM + lane + 32 * i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) ra_cbias_out(o + c + 1, dot * mul);
    }
}

// Launches the row biases of `rows` rows on `stream`.
template <typename Q_T, typename OUT_T, int HEAD_DIM>
inline void ra_cbias_rows(const Q_T* q, const __nv_bfloat16* cls_k, OUT_T* out, int64_t rows,
                          int n_head, int n_kv_head, float mul, cudaStream_t stream) {
    if (rows <= 0) return;
    ra_cbias_rows_kernel<Q_T, OUT_T, HEAD_DIM><<<(unsigned)rows, 256, 0, stream>>>(
        q, cls_k, out, n_head, n_kv_head, mul);
}
