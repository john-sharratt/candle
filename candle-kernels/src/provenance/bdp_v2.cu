// Version-2 provenance scan, shape readings — INT8 tensor cores over 2-bit
// signatures (docs/provenance_selection_v2.md §4.2, §9.3).
//
// The same scan as the IMMA backend (`bdp_imma.cu`) — the chunk grid, the
// warp-per-16-tokens tiling, the ballot dense-ranking, the rank windows and
// the per-case global accumulators — with its operands and its arithmetic
// changed (the shared machinery is `bdp_v2_chunk.cuh`):
//
//  * The PROBE (A) operand is the probe token's int8 row at the launch
//    group's signed layer: 512 bytes, the two heads' 256 dims at their places
//    in the model's order, copied into the fragment image as it is.
//  * The GALLERY (B) operand is each token's stored values s · (1 + L), in
//    {−2, −1, 1, 2}, expanded from 2 bits a dim on chip, once per chunk.
//  * The MMA accumulates the dot product itself, signed.
//  * Statistics are signed. A case's best reading is kept as `x ^ 0x80000000`
//    (order-preserving as an unsigned word, so 0 still means "no token
//    scored"); sums are two's complement in u64.

#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

#include "bdp_chunk.cuh"
#include "bdp_v2_chunk.cuh"
#include "bdp_vote.cuh"
#include "../grow_scratch.cuh"

extern "C" __global__ void __launch_bounds__(256) bdp_v2_accum_kernel(
    const unsigned int *__restrict__ gallery_case,
    const signed char *__restrict__ probe_rows,   // n_probe * row_stride bytes
    const int *__restrict__ group_layer,          // n_groups: each group's layer in a row
    const unsigned long long *__restrict__ page_ptr,
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots,
    int n_slots,
    int n_probe_tokens,
    int n_groups,
    int n_cases,
    int row_stride,
    unsigned int *__restrict__ case_max,
    unsigned long long *__restrict__ case_sum,
    unsigned long long *__restrict__ case_sumsq)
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
    __shared__ unsigned int sh_max[V2_QT * V2_ACC_STRIDE];
    __shared__ int sh_sum[V2_QT * V2_ACC_STRIDE];
    __shared__ unsigned long long sh_sq[V2_QT * V2_ACC_STRIDE];

    const int nranks = v2_stage_chunk(ch, j0, g, n_slots, n_groups, gallery_case, page_ptr,
                                      nullptr, entry_page, entry_slots);
    if (nranks == 0) {
        return;
    }
    unsigned int bfrag[2][V2_KSTEPS][2];
    v2_expand_b(ch, tq, grp, tig, bfrag);

    const int layer = group_layer[g];
    const int n_qtiles = (n_probe_tokens + V2_QT - 1) / V2_QT;
    for (int qt = 0; qt < n_qtiles; qt++) {
        const int q0 = qt * V2_QT;
        const int nmb = (n_probe_tokens - q0) > 16 ? 2 : 1;
        __syncthreads();
        v2_stage_a(sh_afrag, probe_rows, layer, q0, nmb, n_probe_tokens, row_stride);

        for (int rw = 0; rw < nranks; rw += V2_RANK_CAP) {
            const int wcount = (nranks - rw) < V2_RANK_CAP ? (nranks - rw) : V2_RANK_CAP;
            for (int idx = tid; idx < nmb * 16 * wcount; idx += blockDim.x) {
                const int base = (idx / wcount) * V2_ACC_STRIDE + (idx % wcount);
                sh_max[base] = 0u;
                sh_sum[base] = 0;
                sh_sq[base] = 0ull;
            }
            __syncthreads();

            const unsigned short rq = ch.rank[tq * 16];
            const bool one_case = __all_sync(0xFFFFFFFFu, ch.rank[tq * 16 + (lane & 15)] == rq) &&
                                  (unsigned int)((int)rq - rw) < (unsigned int)wcount;

            for (int qb = 0; qb < nmb; qb++) {
                int acc[2][4];
                const uint4 *afrag = &sh_afrag[qb * V2_KSTEPS * 32];
#pragma unroll
                for (int tile = 0; tile < 2; tile++) {
                    acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0;
                    v2_mma(afrag, lane, bfrag[tile], 0, V2_KSTEPS, acc[tile]);
                }

                if (one_case) {
#pragma unroll
                    for (int half = 0; half < 2; half++) {
                        int mx = INT_MIN, sm = 0;
                        unsigned long long sq = 0ull;
#pragma unroll
                        for (int tile = 0; tile < 2; tile++) {
#pragma unroll
                            for (int i = 0; i < 2; i++) {
                                const int x = acc[tile][half * 2 + i];
                                mx = x > mx ? x : mx;
                                sm += x;
                                sq += (unsigned long long)((long long)x * x);
                            }
                        }
#pragma unroll
                        for (int off = 1; off < 4; off <<= 1) {
                            const int omx = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
                            mx = omx > mx ? omx : mx;
                            sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
                            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
                        }
                        if (tig == 0) {
                            const int at = (qb * 16 + grp + half * 8) * V2_ACC_STRIDE - rw + rq;
                            atomicMax(&sh_max[at], bdp2_enc(mx));
                            atomicAdd(&sh_sum[at], sm);
                            atomicAdd(&sh_sq[at], sq);
                        }
                    }
                } else {
#pragma unroll
                    for (int tile = 0; tile < 2; tile++) {
                        const int n0 = tq * 16 + tile * 8 + tig * 2;
                        const unsigned short rk0 = ch.rank[n0];
                        const unsigned short rk1 = ch.rank[n0 + 1];
                        const bool ok0 = (unsigned int)((int)rk0 - rw) < (unsigned int)wcount;
                        const bool ok1 = (unsigned int)((int)rk1 - rw) < (unsigned int)wcount;
#pragma unroll
                        for (int half = 0; half < 2; half++) {
                            const int row = qb * 16 + grp + half * 8;
                            const int xa = acc[tile][half * 2];
                            const int xb = acc[tile][half * 2 + 1];
                            const int base = row * V2_ACC_STRIDE - rw;
                            if (ok0) {
                                atomicMax(&sh_max[base + rk0], bdp2_enc(xa));
                                atomicAdd(&sh_sum[base + rk0], xa);
                                atomicAdd(&sh_sq[base + rk0],
                                          (unsigned long long)((long long)xa * xa));
                            }
                            if (ok1) {
                                atomicMax(&sh_max[base + rk1], bdp2_enc(xb));
                                atomicAdd(&sh_sum[base + rk1], xb);
                                atomicAdd(&sh_sq[base + rk1],
                                          (unsigned long long)((long long)xb * xb));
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
                if (sh_max[sbase] == 0u) {
                    continue; // no token of this rank was read in this tile
                }
                const unsigned int c = ch.rank_case[rw + r];
                const size_t gbase = ((size_t)q * n_groups + g) * n_cases + c;
                atomicMax(&case_max[gbase], sh_max[sbase]);
                atomicAdd(&case_sum[gbase], (unsigned long long)(long long)sh_sum[sbase]);
                atomicAdd(&case_sumsq[gbase], sh_sq[sbase]);
            }
            __syncthreads();
        }
    }
#else
    (void)gallery_case; (void)probe_rows; (void)group_layer; (void)page_ptr; (void)entry_page;
    (void)entry_slots; (void)n_slots; (void)n_probe_tokens; (void)n_groups; (void)n_cases;
    (void)row_stride; (void)case_max; (void)case_sum; (void)case_sumsq;
#endif
}

// A segment's statistics for one probe token and group, signed: the leading
// and runner-up cases' best readings as their order-preserving words, the
// sums over the segment's scanned tokens in two's complement.
extern "C" __global__ void bdp_v2_stats_finalize_kernel(
    const unsigned int *__restrict__ case_max,
    const unsigned long long *__restrict__ case_sum,
    const unsigned long long *__restrict__ case_sumsq,
    const int *__restrict__ seg_case_start,
    int n_probe_tokens,
    int n_groups,
    int n_segments,
    int n_cases,
    BdpStats *__restrict__ out_stats)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_probe_tokens * n_groups * n_segments;
    if (idx >= total) {
        return;
    }
    const int s = idx % n_segments;
    const int rem = idx / n_segments;
    const int g = rem % n_groups;
    const int q = rem / n_groups;
    const int c0 = seg_case_start[s];
    const int c1 = seg_case_start[s + 1];
    const size_t base = ((size_t)q * n_groups + g) * n_cases;
    unsigned long long sum = 0ull, sumsq = 0ull;
    for (int c = c0; c < c1; c++) {
        sum += case_sum[base + c];
        sumsq += case_sumsq[base + c];
    }
    bdp_stats_emit(case_max + base + c0, c1 > c0 ? c1 - c0 : 0, c0, sum, sumsq, out_stats + idx);
}

// z × margin for case reading `a` over the floor `floor` (both decoded), the
// segment's mean and spread from its signed sums. An absent floor (no k+1-th
// case) takes the mean: a signed reading has no least value to stand for
// "agrees with nothing".
__device__ __forceinline__ float bdp2_vote(int a, int floor, bool has_floor, long long sum,
                                           unsigned long long sumsq, int n_gal) {
    const float n = (float)n_gal;
    const float mean = (float)sum / n;
    float var = (float)sumsq / n - mean * mean;
    if (var < 1e-6f) {
        var = 1e-6f;
    }
    float z = ((float)a - mean) / sqrtf(var);
    if (z < 0.0f) {
        z = 0.0f;
    }
    const float margin = has_floor ? (float)(a - floor) : (float)a - mean;
    return z * margin;
}

// One warp per (query, group, segment): its best `k` cases and their votes.
extern "C" __global__ void bdp_v2_finalize_kernel(
    const unsigned int *__restrict__ case_max,
    const unsigned long long *__restrict__ case_sum,
    const unsigned long long *__restrict__ case_sumsq,
    const int *__restrict__ seg_tok_count,
    const int *__restrict__ seg_case_start,
    const int *__restrict__ seg_top_k,
    int n_probe_tokens,
    int n_groups,
    int n_segments,
    int n_cases,
    int max_k,
    int *__restrict__ out_case,
    float *__restrict__ out_vote)
{
    const int lane = threadIdx.x & 31;
    const int idx = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int total = n_probe_tokens * n_groups * n_segments;
    if (idx >= total) {
        return;
    }
    const int s = idx % n_segments;
    const int rem = idx / n_segments;
    const int g = rem % n_groups;
    const int q = rem / n_groups;
    const int oi = idx * max_k;
    const int n_gal = seg_tok_count[s + 1] - seg_tok_count[s];
    const int c0 = seg_case_start[s];
    const int c1 = seg_case_start[s + 1];
    if (c1 <= c0 || n_gal <= 0) {
        for (int r = lane; r < max_k; r += 32) {
            out_case[oi + r] = -1;
            out_vote[oi + r] = 0.0f;
        }
        return;
    }
    const int k = seg_top_k ? seg_top_k[s] : 1;
    unsigned long long sum = 0ull, sumsq = 0ull;
    const size_t base = ((size_t)q * n_groups + g) * n_cases;
    BdpRanks ranks;
    bdp_ranks_init(ranks);
    for (int c = c0 + lane; c < c1; c += 32) {
        sum += case_sum[base + c];
        sumsq += case_sumsq[base + c];
        bdp_ranks_offer(ranks, k, case_max[base + c], c - c0);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        sumsq += __shfl_xor_sync(0xFFFFFFFFu, sumsq, off);
    }
    bdp_ranks_warp_merge(ranks, k);
    if (lane == 0) {
        const bool has_floor = ranks.floor != 0u;
        const int floor = bdp2_dec(ranks.floor);
#pragma unroll
        for (int j = 0; j < BDP_MAX_TOP_K; j++) {
            if (j < max_k) {
                const bool live = j < k && ranks.c[j] >= 0;
                out_case[oi + j] = live ? c0 + ranks.c[j] : -1;
                out_vote[oi + j] = live ? bdp2_vote(bdp2_dec(ranks.a[j]), floor, has_floor,
                                                    (long long)sum, sumsq, n_gal)
                                        : 0.0f;
            }
        }
    }
}

// Whether this device runs the scan: INT8 MMA (sm_80+) and a loadable image.
static int bdp_v2_supported() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return 0;
    }
    if (major < 8) {
        return 0;
    }
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, (const void *)bdp_v2_accum_kernel) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

#define V2_STAGE_ALLOC 1
#define V2_STAGE_MEMSET 2
#define V2_STAGE_ACCUM 3
#define V2_STAGE_FINALIZE 4

// The launcher: the same index and return contract as `run_imma_bdp_scan`
// (0 ok, 1 unsupported, negative stage-encoded cudaError), over int8 probe
// rows. `row_stride` is a probe row's bytes (3 layers × 512); `group_layer`
// names each launch group's layer in a row.
extern "C" int run_bdp_v2_scan(
    const unsigned int *gallery_case,
    const signed char *probe_rows,
    const int *group_layer,
    const int *seg_tok_count,
    const int *seg_case_start,
    const unsigned long long *page_ptr,
    const unsigned int *entry_page,
    const unsigned int *entry_slots,
    const int *seg_top_k,
    int n_slots,
    int n_probe_tokens,
    int n_groups,
    int n_segments,
    int n_cases,
    int row_stride,
    int max_k,
    int *out_case,
    float *out_vote,
    BdpStats *out_stats,
    void *stream)
{
    if (!bdp_v2_supported() || page_ptr == nullptr || entry_page == nullptr ||
        entry_slots == nullptr || max_k <= 0 || max_k > BDP_MAX_TOP_K) {
        return 1;
    }
    if (n_slots <= 0 || n_probe_tokens <= 0 || n_groups <= 0 || n_segments <= 0 ||
        n_cases <= 0 || row_stride <= 0 || row_stride % 16 != 0) {
        return 1;
    }
    cudaStream_t s = (cudaStream_t)stream;
    (void)cudaGetLastError();
    const int chunk = bdp_probe_chunk(n_groups, n_cases);
    const size_t nc = (size_t)chunk * n_groups * n_cases;
    static void *s_block = nullptr;
    static size_t s_cap = 0;
    static unsigned long long s_epoch = 0;
    const size_t max_bytes = (nc * sizeof(unsigned int) + 255) & ~(size_t)255;
    const size_t acc_bytes = (nc * sizeof(unsigned long long) + 255) & ~(size_t)255;
    unsigned int *d_max = nullptr;
    unsigned long long *d_sum = nullptr;
    unsigned long long *d_sq = nullptr;
    int stage = V2_STAGE_ALLOC;
    cudaError_t err = grow_scratch(&s_block, &s_cap, &s_epoch, max_bytes + 2 * acc_bytes);
    if (err == cudaSuccess) {
        d_max = (unsigned int *)s_block;
        d_sum = (unsigned long long *)((char *)s_block + max_bytes);
        d_sq = (unsigned long long *)((char *)s_block + max_bytes + acc_bytes);
    }
    for (int q0 = 0; err == cudaSuccess && q0 < n_probe_tokens; q0 += chunk) {
        const int nq = (n_probe_tokens - q0) < chunk ? (n_probe_tokens - q0) : chunk;
        const size_t ncq = (size_t)nq * n_groups * n_cases;
        const size_t out_at = (size_t)q0 * n_groups * n_segments * max_k;
        const size_t stats_at = (size_t)q0 * n_groups * n_segments;
        stage = V2_STAGE_MEMSET;
        err = cudaMemsetAsync(d_max, 0, ncq * sizeof(unsigned int), s);
        if (err == cudaSuccess) {
            err = cudaMemsetAsync(d_sum, 0, ncq * sizeof(unsigned long long), s);
        }
        if (err == cudaSuccess) {
            err = cudaMemsetAsync(d_sq, 0, ncq * sizeof(unsigned long long), s);
        }
        if (err == cudaSuccess) {
            stage = V2_STAGE_ACCUM;
            const dim3 grid((n_slots + V2_TC - 1) / V2_TC, n_groups);
            bdp_v2_accum_kernel<<<grid, 256, 0, s>>>(
                gallery_case, probe_rows + (size_t)q0 * row_stride, group_layer, page_ptr,
                entry_page, entry_slots, n_slots, nq, n_groups, n_cases, row_stride, d_max,
                d_sum, d_sq);
            err = cudaGetLastError();
        }
        if (err == cudaSuccess) {
            stage = V2_STAGE_FINALIZE;
            const int total = nq * n_groups * n_segments;
            if (out_stats != nullptr) {
                bdp_v2_stats_finalize_kernel<<<(total + 255) / 256, 256, 0, s>>>(
                    d_max, d_sum, d_sq, seg_case_start, nq, n_groups, n_segments, n_cases,
                    out_stats + stats_at);
            } else {
                bdp_v2_finalize_kernel<<<(total + 7) / 8, 256, 0, s>>>(
                    d_max, d_sum, d_sq, seg_tok_count, seg_case_start, seg_top_k, nq, n_groups,
                    n_segments, n_cases, max_k, out_case + out_at, out_vote + out_at);
            }
            err = cudaGetLastError();
        }
    }
    return (err == cudaSuccess) ? 0 : -(stage * 1000 + (int)err);
}
