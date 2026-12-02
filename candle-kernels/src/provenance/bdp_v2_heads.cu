// Version-2 provenance scan, per-head readings (docs/provenance_selection_v2.md
// §4.2, §6.2–§6.3, §9.3). The chunk, the operands and the MMA are the shape
// scan's (`bdp_v2_chunk.cuh`); the K-loop is split at the head boundary, so
// each head's dot product is its own, and each element is scaled.
//
// For probe row r (scales qs[r][layer][h]) and gallery token t (head scales
// gs[t][h] = G · r_{layer,h}, from its header through `scale_lut`):
//
//   SCALED  phase 1's scaled reading, x = Σ_h (qs_h · gs_h) · acc_h; per case
//           its best (order-preserving word), the sum and the sum of squares;
//   REVMAX  reverse attention's logit per head,
//           y_h = ((gs_h · qs_h) · acc_h) / √256, the probe row being a key;
//           per (case, head) the largest;
//   REVEXP  the same logit, Σ exp(T · (y_h − M)) per (case, head), M the
//           case's largest from a REVMAX pass (`max_in`) — the lse pass,
//           exact against overflow because y ≤ M.
//
// Every element's value is the CPU reference's (`sig_v2::dot`), operation for
// operation, so each case's best is exact; float sums follow the atomics'
// order. Outputs are per (probe row, launch group, case[, head]) and are the
// caller's, zeroed: these are accumulators.

#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

#include "bdp_v2_chunk.cuh"

#define V2H_SCALED 0
#define V2H_REVMAX 1
#define V2H_REVEXP 2

template <int MODE>
__global__ void __launch_bounds__(256) bdp_v2_heads_kernel(
    const unsigned int *__restrict__ gallery_case,
    const signed char *__restrict__ probe_rows,
    const float *__restrict__ probe_scales,       // n_probe * 3 * 2
    const int *__restrict__ group_layer,
    const unsigned long long *__restrict__ page_ptr,
    const unsigned long long *__restrict__ page_head,
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots,
    const float *__restrict__ scale_lut,          // 256
    const unsigned int *__restrict__ max_in,      // REVEXP: n_probe * n_groups * n_cases * 2
    float temp,
    int n_slots,
    int n_probe_tokens,
    int n_groups,
    int n_cases,
    int row_stride,
    unsigned int *__restrict__ out_max,           // SCALED: [q][g][c]; REVMAX: [q][g][c][2]
    float *__restrict__ out_sum,                  // SCALED: [q][g][c]; REVEXP: [q][g][c][2]
    float *__restrict__ out_sq)                   // SCALED: [q][g][c]
{
#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
    const int j0 = blockIdx.x * V2_TC;
    const int g = blockIdx.y;
    if (j0 >= n_slots) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int tq = tid >> 5;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    __shared__ V2Chunk ch;
    __shared__ uint4 sh_afrag[2 * V2_KSTEPS * 32];
    __shared__ float sh_gscale[V2_TC][2];
    __shared__ float sh_qscale[V2_QT][2];
    // SCALED: max word, sum, sum of squares a (row, rank); REV*: a value a
    // (row, rank, head).
    __shared__ unsigned int sh_acc[3 * V2_QT * V2_ACC_STRIDE];

    const int nranks = v2_stage_chunk(ch, j0, g, n_slots, n_groups, gallery_case, page_ptr,
                                      page_head, entry_page, entry_slots);
    if (nranks == 0) {
        return;
    }
    const int layer = group_layer[g];
    for (int i = tid; i < V2_TC * 2; i += blockDim.x) {
        const int t = i >> 1;
        const int h = i & 1;
        const int ce = t >> 5;
        const int sl = t & (V2_PAGE_TOKENS - 1);
        float s = 0.0f;
        if ((ch.entry_slots[ce] >> sl) & 1u) {
            const unsigned char *hd = ch.entry_head[ce] + (size_t)sl * V2_HEAD_BYTES;
            s = __fmul_rn(scale_lut[hd[0]], scale_lut[hd[1 + 2 * layer + h]]);
        }
        sh_gscale[t][h] = s;
    }
    unsigned int bfrag[2][V2_KSTEPS][2];
    v2_expand_b(ch, tq, grp, tig, bfrag);

    unsigned int *acc_max = sh_acc;
    float *acc_sum = reinterpret_cast<float *>(sh_acc + V2_QT * V2_ACC_STRIDE);
    float *acc_sq = reinterpret_cast<float *>(sh_acc + 2 * V2_QT * V2_ACC_STRIDE);
    unsigned int *acc_hmax = sh_acc;                                   // [row][rank][2]
    float *acc_hsum = reinterpret_cast<float *>(sh_acc);              // [row][rank][2]

    const int n_qtiles = (n_probe_tokens + V2_QT - 1) / V2_QT;
    for (int qt = 0; qt < n_qtiles; qt++) {
        const int q0 = qt * V2_QT;
        const int nmb = (n_probe_tokens - q0) > 16 ? 2 : 1;
        __syncthreads();
        v2_stage_a(sh_afrag, probe_rows, layer, q0, nmb, n_probe_tokens, row_stride);
        for (int i = tid; i < V2_QT * 2; i += blockDim.x) {
            const int q = q0 + (i >> 1);
            sh_qscale[i >> 1][i & 1] =
                q < n_probe_tokens ? probe_scales[(size_t)q * 6 + layer * 2 + (i & 1)] : 0.0f;
        }

        for (int rw = 0; rw < nranks; rw += V2_RANK_CAP) {
            const int wcount = (nranks - rw) < V2_RANK_CAP ? (nranks - rw) : V2_RANK_CAP;
            for (int idx = tid; idx < 3 * V2_QT * V2_ACC_STRIDE; idx += blockDim.x) {
                sh_acc[idx] = 0u;
            }
            __syncthreads();

            for (int qb = 0; qb < nmb; qb++) {
                int acc[2][2][4];
                const uint4 *afrag = &sh_afrag[qb * V2_KSTEPS * 32];
#pragma unroll
                for (int tile = 0; tile < 2; tile++) {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        acc[tile][h][0] = acc[tile][h][1] = acc[tile][h][2] = acc[tile][h][3] = 0;
                        v2_mma(afrag, lane, bfrag[tile], h * V2_HEAD_KSTEPS,
                               (h + 1) * V2_HEAD_KSTEPS, acc[tile][h]);
                    }
                }
#pragma unroll
                for (int tile = 0; tile < 2; tile++) {
#pragma unroll
                    for (int half = 0; half < 2; half++) {
                        const int row = qb * 16 + grp + half * 8;
                        const int q = q0 + row;
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            const int n = tq * 16 + tile * 8 + tig * 2 + i;
                            const unsigned short rk = ch.rank[n];
                            if ((unsigned int)((int)rk - rw) >= (unsigned int)wcount ||
                                q >= n_probe_tokens) {
                                continue;
                            }
                            const int at = row * V2_ACC_STRIDE - rw + rk;
                            if (MODE == V2H_SCALED) {
                                float x = 0.0f;
#pragma unroll
                                for (int h = 0; h < 2; h++) {
                                    const float v = __fmul_rn(
                                        __fmul_rn(sh_qscale[row][h], sh_gscale[n][h]),
                                        (float)acc[tile][h][half * 2 + i]);
                                    x = __fadd_rn(x, v);
                                }
                                atomicMax(&acc_max[at], bdp2_fenc(x));
                                atomicAdd(&acc_sum[at], x);
                                atomicAdd(&acc_sq[at], __fmul_rn(x, x));
                            } else {
                                const unsigned int c = ch.rank_case[rk];
#pragma unroll
                                for (int h = 0; h < 2; h++) {
                                    const float y = __fdiv_rn(
                                        __fmul_rn(__fmul_rn(sh_gscale[n][h], sh_qscale[row][h]),
                                                  (float)acc[tile][h][half * 2 + i]),
                                        16.0f);
                                    if (MODE == V2H_REVMAX) {
                                        atomicMax(&acc_hmax[at * 2 + h], bdp2_fenc(y));
                                    } else {
                                        const float m = bdp2_fdec(
                                            max_in[(((size_t)q * n_groups + g) * n_cases + c) * 2 + h]);
                                        atomicAdd(&acc_hsum[at * 2 + h],
                                                  __expf(__fmul_rn(temp, y - m)));
                                    }
                                }
                            }
                        }
                    }
                }
                __syncwarp();
            }
            __syncthreads();

            for (int idx = tid; idx < V2_QT * wcount; idx += blockDim.x) {
                const int qq = idx / wcount;
                const int r = idx % wcount;
                const int q = q0 + qq;
                if (q >= n_probe_tokens || qq >= nmb * 16) {
                    continue;
                }
                const int sbase = qq * V2_ACC_STRIDE + r;
                const unsigned int c = ch.rank_case[rw + r];
                const size_t gbase = ((size_t)q * n_groups + g) * n_cases + c;
                if (MODE == V2H_SCALED) {
                    if (acc_max[sbase] == 0u) {
                        continue;
                    }
                    atomicMax(&out_max[gbase], acc_max[sbase]);
                    atomicAdd(&out_sum[gbase], acc_sum[sbase]);
                    atomicAdd(&out_sq[gbase], acc_sq[sbase]);
                } else if (MODE == V2H_REVMAX) {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        if (acc_hmax[sbase * 2 + h] != 0u) {
                            atomicMax(&out_max[gbase * 2 + h], acc_hmax[sbase * 2 + h]);
                        }
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        atomicAdd(&out_sum[gbase * 2 + h], acc_hsum[sbase * 2 + h]);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void)gallery_case; (void)probe_rows; (void)probe_scales; (void)group_layer; (void)page_ptr;
    (void)page_head; (void)entry_page; (void)entry_slots; (void)scale_lut; (void)max_in;
    (void)temp; (void)n_slots; (void)n_probe_tokens; (void)n_groups; (void)n_cases;
    (void)row_stride; (void)out_max; (void)out_sum; (void)out_sq;
#endif
}

// Launch one per-head pass. `mode`: 0 scaled, 1 reverse max, 2 reverse
// exp-sum. Returns 0 on launch, 1 when the device or geometry cannot run it,
// or the negated cudaError of the launch.
extern "C" int run_bdp_v2_heads(
    int mode,
    const unsigned int *gallery_case,
    const signed char *probe_rows,
    const float *probe_scales,
    const int *group_layer,
    const unsigned long long *page_ptr,
    const unsigned long long *page_head,
    const unsigned int *entry_page,
    const unsigned int *entry_slots,
    const float *scale_lut,
    const unsigned int *max_in,
    float temp,
    int n_slots,
    int n_probe_tokens,
    int n_groups,
    int n_cases,
    int row_stride,
    unsigned int *out_max,
    float *out_sum,
    float *out_sq,
    void *stream)
{
    if (page_ptr == nullptr || page_head == nullptr || entry_page == nullptr ||
        entry_slots == nullptr || scale_lut == nullptr || n_slots <= 0 || n_probe_tokens <= 0 ||
        n_groups <= 0 || n_cases <= 0 || row_stride <= 0 || row_stride % 16 != 0) {
        return 1;
    }
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        major < 8) {
        return 1;
    }
    cudaStream_t s = (cudaStream_t)stream;
    (void)cudaGetLastError();
    const dim3 grid((n_slots + V2_TC - 1) / V2_TC, n_groups);
    switch (mode) {
    case V2H_SCALED:
        if (out_max == nullptr || out_sum == nullptr || out_sq == nullptr) {
            return 1;
        }
        bdp_v2_heads_kernel<V2H_SCALED><<<grid, 256, 0, s>>>(
            gallery_case, probe_rows, probe_scales, group_layer, page_ptr, page_head, entry_page,
            entry_slots, scale_lut, max_in, temp, n_slots, n_probe_tokens, n_groups, n_cases,
            row_stride, out_max, out_sum, out_sq);
        break;
    case V2H_REVMAX:
        if (out_max == nullptr) {
            return 1;
        }
        bdp_v2_heads_kernel<V2H_REVMAX><<<grid, 256, 0, s>>>(
            gallery_case, probe_rows, probe_scales, group_layer, page_ptr, page_head, entry_page,
            entry_slots, scale_lut, max_in, temp, n_slots, n_probe_tokens, n_groups, n_cases,
            row_stride, out_max, out_sum, out_sq);
        break;
    case V2H_REVEXP:
        if (out_sum == nullptr || max_in == nullptr) {
            return 1;
        }
        bdp_v2_heads_kernel<V2H_REVEXP><<<grid, 256, 0, s>>>(
            gallery_case, probe_rows, probe_scales, group_layer, page_ptr, page_head, entry_page,
            entry_slots, scale_lut, max_in, temp, n_slots, n_probe_tokens, n_groups, n_cases,
            row_stride, out_max, out_sum, out_sq);
        break;
    default:
        return 1;
    }
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -(int)err;
}
