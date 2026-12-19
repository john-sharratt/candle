// The reading adapter's correction of a prefill launch's rows
// (docs/kv_reading_adapter.md §3.3), after the attention kernel: the same two
// steps as `reading_adapter_correct.cuh`, over tiles of rows instead of one
// row a block.
//
// A prefill has thousands of rows (a 256-token prompt over 16 query heads is
// 4,096), and the per-row kernels read the layer's weights once a row: the
// projection A (16 KB a KV head) once a row and class, W_x and the class cores
// (up to 600 KB) once a row. A tile is `RA_TILE_ROWS` consecutive rows of one
// KV head — (token, head-in-group) in order, so any group width tiles — and
// reads every weight once for all of them:
//
//   `ra_merge_rows_kernel`   a block per (tile, class c): each row's sum of c
//                            merged across its splits under the output's own
//                            log-sum-exp weights and normalised, then A·x_c
//                            for the tile's rows from one copy of A;
//   `ra_correct_rows_kernel` a block per tile, thread d owning output dim d
//                            for every row: W_x's row e read once against the
//                            tile's Σ_c x_c, each class core present in the
//                            tile read once against its rows' A·x_c, the sum
//                            added to the prefill's output (before the gate).
//
// A row whose class is absent contributes a zero input to the tile's product,
// and a class no row of the tile summed is skipped. The merged sum x_c of a
// row is written over its first split's sum of c (the prefill carve keeps no
// `x` of its own, `reading_adapter_pool.cuh`).

#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

#include "reading_adapter.cuh"
#include "reading_adapter_correct.cuh"

#define RA_TILE_ROWS 16

// The output row of tile row `i` of tile `tile` (the grid's x): the tile's KV
// head and its first (token, head-in-group) index. -1 past the launch's rows.
__device__ __forceinline__ int64_t ra_tile_row(int tile, int i, int n_kv_head, int hpg,
                                               int n_head, int64_t total_q) {
    const int kv = tile % n_kv_head;
    const int64_t r = (int64_t)(tile / n_kv_head) * RA_TILE_ROWS + i;
    const int64_t t = r / hpg;
    if (t >= total_q) return -1;
    return t * n_head + (int64_t)kv * hpg + (int)(r - t * hpg);
}

// Tiles of a launch of `total_q` tokens.
__host__ __device__ __forceinline__ int ra_row_tiles(int64_t total_q, int n_head, int n_kv_head) {
    const int64_t group_rows = total_q * (n_head / n_kv_head);
    return (int)((group_rows + RA_TILE_ROWS - 1) / RA_TILE_ROWS) * n_kv_head;
}

// Block (tile, class c), HEAD_DIM threads. `partial_ml` [row][split][2] in
// natural log, as the class maxes are (the prefill kernel's units). The class-0
// block of a tile writes each row's union of classes, which the correct kernel
// reads.
template <int HEAD_DIM>
__global__ void ra_merge_rows_kernel(
    AdapterSel ad,
    AdapterWeights aw,
    const float* __restrict__ partial_ml,
    int num_splits,
    int n_head,
    int n_kv_head,
    int64_t total_q
) {
    static_assert(HEAD_DIM % RA_WARP == 0 && HEAD_DIM >= RA_TILE_ROWS * 2, "a warp per two rows");
    constexpr int WARPS = HEAD_DIM / RA_WARP;
    const int tile = (int)blockIdx.x;
    const int c = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int hpg = n_head / n_kv_head;
    const int kv = tile % n_kv_head;

    __shared__ int64_t s_row[RA_TILE_ROWS];
    __shared__ uint32_t s_has[RA_TILE_ROWS];   // the row summed class c
    __shared__ float s_gm[RA_TILE_ROWS], s_inv[RA_TILE_ROWS];
    __shared__ uint32_t s_any;
    __shared__ float s_x[RA_TILE_ROWS][HEAD_DIM];
    __shared__ __nv_bfloat16 s_at[HEAD_DIM][RA_RANK_MAX];   // Aᵀ, rank contiguous

    if (t == 0) s_any = 0u;
    __syncthreads();
    // A warp a row at a time: the union of its splits' classes, and its
    // log-sum-exp over the splits.
    for (int i = warp; i < RA_TILE_ROWS; i += WARPS) {
        const int64_t row = ra_tile_row(tile, i, n_kv_head, hpg, n_head, total_q);
        uint32_t un = 0u;
        float m = -1e38f;
        if (row >= 0) {
            for (int s = lane; s < num_splits; s += RA_WARP) {
                const int64_t at = row * num_splits + s;
                un |= ad.present[at];
                m = fmaxf(m, partial_ml[at * 2]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            un |= __shfl_xor_sync(0xffffffffu, un, off);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        float l = 0.f;
        if (row >= 0) {
            for (int s = lane; s < num_splits; s += RA_WARP) {
                const float2 v = *reinterpret_cast<const float2*>(partial_ml + (row * num_splits + s) * 2);
                if (v.y != 0.f) l += v.y * expf(v.x - m);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
        if (lane == 0) {
            s_row[i] = row;
            s_has[i] = (row >= 0) ? (un >> c) & 1u : 0u;
            s_gm[i] = m;
            s_inv[i] = __fdividef(1.f, fmaxf(l, 1e-10f));
            if (c == 0 && row >= 0) ad.cls_union[row] = un;
            if ((row >= 0) && ((un >> c) & 1u)) atomicOr(&s_any, 1u);
        }
    }
    __syncthreads();
    if (s_any == 0u) return;

    // x_c of each row, thread t dim t: zero for a row without the class.
    // Written over the class's sum of the row's first split, which this
    // thread alone reads, and only after reading it.
    for (int i = 0; i < RA_TILE_ROWS; ++i) {
        float x = 0.f;
        if (s_has[i]) {
            const int64_t row = s_row[i];
            for (int s = 0; s < num_splits; ++s) {
                const int64_t rs = row * num_splits + s;
                if (!((ad.present[rs] >> c) & 1u)) continue;
                const int64_t base = rs * RA_CLASSES + c;
                x += ad.acc[base * HEAD_DIM + t] * expf(ad.cls_m[base * RA_SLOTS] - s_gm[i]);
            }
            x *= s_inv[i];
            ad.acc[(row * num_splits * RA_CLASSES + c) * HEAD_DIM + t] = x;
        }
        s_x[i][t] = x;
    }
    // Aᵀ of the tile's KV head, once.
    const int rank = aw.rank;
    const __nv_bfloat16* a = (const __nv_bfloat16*)aw.a + (int64_t)kv * rank * HEAD_DIM;
    for (int k = 0; k < rank; ++k) s_at[t][k] = a[(int64_t)k * HEAD_DIM + t];
    __syncthreads();

    // A·x_c: thread (row group, k) the rank row k of rows ig, ig + WARPS, ….
    const int k = lane;
    if (k < rank) {
        for (int i = warp; i < RA_TILE_ROWS; i += WARPS) {
            if (!s_has[i]) continue;
            float u = 0.f;
            #pragma unroll 8
            for (int e = 0; e < HEAD_DIM; ++e) u += __bfloat162float(s_at[e][k]) * s_x[i][e];
            ad.u[(s_row[i] * RA_CLASSES + c) * RA_RANK_MAX + k] = u;
        }
    }
}

// Block per tile, HEAD_DIM threads, thread d output dim d of every row of the
// tile: W_xᵀ·Σ_c x_c, then each class present in the tile, its core against its
// rows' A·x_c, added to `out` ([row][HEAD_DIM]).
template <int HEAD_DIM, typename O>
__global__ void ra_correct_rows_kernel(
    AdapterSel ad,
    AdapterWeights aw,
    int num_splits,
    int n_head,
    int n_kv_head,
    int64_t total_q,
    O* __restrict__ out
) {
    const int tile = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    const int hpg = n_head / n_kv_head;
    const int kv = tile % n_kv_head;
    const int rank = aw.rank;

    __shared__ int64_t s_row[RA_TILE_ROWS];
    __shared__ uint32_t s_cls[RA_TILE_ROWS];
    __shared__ uint32_t s_tile_cls;
    // Read four rows at a time (float4), so 16-byte aligned.
    __shared__ __align__(16) float s_xp[HEAD_DIM][RA_TILE_ROWS];   // Σ_c x_c, rows contiguous
    __shared__ __align__(16) float s_u[RA_RANK_MAX][RA_TILE_ROWS];

    if (d == 0) s_tile_cls = 0u;
    __syncthreads();
    if (d < RA_TILE_ROWS) {
        const int64_t row = ra_tile_row(tile, d, n_kv_head, hpg, n_head, total_q);
        const uint32_t cls = (row >= 0) ? ad.cls_union[row] : 0u;
        s_row[d] = row;
        s_cls[d] = cls;
        if (cls != 0u) atomicOr(&s_tile_cls, cls);
    }
    __syncthreads();
    const uint32_t tile_cls = s_tile_cls;
    if (tile_cls == 0u) return;

    // Σ_c x_c of each row, thread d dim d.
    for (int i = 0; i < RA_TILE_ROWS; ++i) {
        float s = 0.f;
        const uint32_t cls = s_cls[i];
        if (cls != 0u) {
            // The merged sums, over the row's first split's class sums.
            const float* xr = ad.acc + s_row[i] * num_splits * RA_CLASSES * HEAD_DIM + d;
            for (uint32_t rest = cls; rest != 0u; rest &= rest - 1u)
                s += xr[(int64_t)(__ffs(rest) - 1) * HEAD_DIM];
        }
        s_xp[d][i] = s;
    }
    __syncthreads();

    float acc[RA_TILE_ROWS];
    #pragma unroll
    for (int i = 0; i < RA_TILE_ROWS; ++i) acc[i] = 0.f;
    const __nv_bfloat16* wx = (const __nv_bfloat16*)aw.w_x + (int64_t)kv * HEAD_DIM * HEAD_DIM;
    #pragma unroll 4
    for (int e = 0; e < HEAD_DIM; ++e) {
        const float w = __bfloat162float(wx[(int64_t)e * HEAD_DIM + d]);
        const float4* xp = reinterpret_cast<const float4*>(&s_xp[e][0]);
        #pragma unroll
        for (int q = 0; q < RA_TILE_ROWS / 4; ++q) {
            const float4 v = xp[q];
            acc[q * 4 + 0] += w * v.x;
            acc[q * 4 + 1] += w * v.y;
            acc[q * 4 + 2] += w * v.z;
            acc[q * 4 + 3] += w * v.w;
        }
    }

    const __nv_bfloat16* wc =
        (const __nv_bfloat16*)aw.w_core + (int64_t)kv * RA_CLASSES * rank * HEAD_DIM;
    for (uint32_t rest = tile_cls; rest != 0u; rest &= rest - 1u) {
        const int c = __ffs(rest) - 1;
        __syncthreads();   // the previous class's s_u is read out
        for (int j = d; j < RA_RANK_MAX * RA_TILE_ROWS; j += HEAD_DIM) {
            const int k = j / RA_TILE_ROWS, i = j - k * RA_TILE_ROWS;
            s_u[k][i] = (k < rank && ((s_cls[i] >> c) & 1u))
                            ? ad.u[(s_row[i] * RA_CLASSES + c) * RA_RANK_MAX + k]
                            : 0.f;
        }
        __syncthreads();
        const __nv_bfloat16* core = wc + (int64_t)c * rank * HEAD_DIM + d;
        for (int k = 0; k < rank; ++k) {
            const float w = __bfloat162float(core[(int64_t)k * HEAD_DIM]);
            const float4* ur = reinterpret_cast<const float4*>(&s_u[k][0]);
            #pragma unroll
            for (int q = 0; q < RA_TILE_ROWS / 4; ++q) {
                const float4 v = ur[q];
                acc[q * 4 + 0] += w * v.x;
                acc[q * 4 + 1] += w * v.y;
                acc[q * 4 + 2] += w * v.z;
                acc[q * 4 + 3] += w * v.w;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < RA_TILE_ROWS; ++i) {
        if (s_cls[i] == 0u) continue;
        O* o = out + s_row[i] * HEAD_DIM + d;
        *o = ra_store<O>(ra_load<O>(*o) + acc[i]);
    }
}
