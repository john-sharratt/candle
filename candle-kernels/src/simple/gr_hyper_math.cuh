#pragma once
// The Gated Residual's element arithmetic: the one definition both the
// separate pre-mix kernels (`gr_hyper.cu`) and the fused decode pre-mix
// (`quantized/hc_premix.cuh`) compute with.
//
// The fused pre-mix is held to the separate kernels bit for bit, and under
// `--use_fast_math` that is a statement about expression trees, not about
// algebra: `acc += a*a + b*b` contracts into a different chain of FMAs than
// `acc = fmaf(a, a, acc); …`, and `v * rs * g` rounds differently from
// `v * (rs * g)`. Each expression below is therefore written once, here, and
// both kernels inline the same text — so the compiler sees the same tree in
// both and contracts it the same way.

#include <cuda_runtime.h>

#include "../fast_exp.cuh"

namespace gr_math {

// The sigmoid the read gate takes — the SHARED `fast_exp` one, the cubic
// polynomial `candle_nn::ops::sigmoid` routes to (see `gr_hyper.cu` for why a
// more accurate one would be wrong here).
__device__ __forceinline__ float sigmoid(float x) {
    return fast_exp::sigmoid<float>(x);
}

// One `float4`'s squares into a thread's running sum of squares.
__device__ __forceinline__ void accumulate_sumsq(float& acc, float4 v) {
    acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
}

// The sum of `v` over the `WARPS · 32` threads of a group: a shuffle-down
// tree inside each warp, then warp 0 folds the warps' totals with the same
// tree. `t` is the thread's index within the group, `shared` holds `WARPS`
// floats, and `sync` is the group's barrier. Every thread gets the total.
//
// The order of the adds is the whole contract: the fused pre-mix runs this
// over four of its eight warps behind a named barrier, `gr_norm` over its
// whole 128-thread block behind `__syncthreads`, and both reach the same bits
// because the tree is the same.
template <int WARPS, typename Sync>
__device__ __forceinline__ float group_sum(float v, float* shared, int t, Sync sync) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    const int lane = t & 31;
    const int warp = t >> 5;
    if (lane == 0) shared[warp] = v;
    sync();
    float total = 0.f;
    if (t < WARPS) total = shared[t];
    if (warp == 0) {
        #pragma unroll
        for (int off = WARPS / 2; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) shared[0] = total;
    }
    sync();
    return shared[0];
}

// A stream's reciprocal RMS from its sum of squares over `d` columns.
// `sum · (1/d)`, not `sum / d`: the reference's `rms_norm` precomputes the
// reciprocal and multiplies, and under `--use_fast_math` a division is the
// approximate one.
__device__ __forceinline__ float norm_rsqrt(float total, int d, float eps) {
    const float inv_d = 1.0f / (float)d;
    return rsqrtf(total * inv_d + eps);
}

// One normed element: the residual times its stream's reciprocal RMS times the
// per-(stream, column) gain, rounded in that order.
__device__ __forceinline__ float norm_scale(float v, float rs, float g) {
    return v * rs * g;
}

__device__ __forceinline__ float4 norm_scale4(float4 v, float rs, float4 g) {
    float4 o;
    o.x = norm_scale(v.x, rs, g.x);
    o.y = norm_scale(v.y, rs, g.y);
    o.z = norm_scale(v.z, rs, g.z);
    o.w = norm_scale(v.w, rs, g.w);
    return o;
}

// One column of the stream collapse: `(1/HC) · Σ_s xn[s] · sigmoid(gate_raw[s])`,
// accumulated in ascending stream order — the order the eager path's `hc − 1`
// pairwise adds produce, since `0 + s0` is exact. Exact `1/HC`: `HC` is a power
// of two.
template <int HC>
__device__ __forceinline__ float mix_column(const float (&xn)[HC], const float (&gate_raw)[HC]) {
    constexpr float inv_hc = 1.0f / (float)HC;
    float acc = 0.f;
    #pragma unroll
    for (int s = 0; s < HC; ++s) {
        acc += xn[s] * sigmoid(gate_raw[s]);
    }
    return acc * inv_hc;
}

} // namespace gr_math
