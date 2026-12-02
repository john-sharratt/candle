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

// Each warp holds 16 gallery tokens (two 8-token MMA tiles) in registers and
// streams every probe tile against them, reading the probe's fragments from
// its global image (L1/L2-resident, 16 KB a tile). A chunk spans four pages,
// one case each, so it holds at most four case ranks: the accumulators cover
// every probe row of the launch at once, zeroed and flushed once a chunk,
// and the tile loop runs with no barrier at all. (Staged a tile at a time,
// each tile cost four barriers, and the scan was latency-bound behind them.)
#define V2_SHAPE_NT 2
#define V2_SHAPE_THREADS 256
#define V2_SHAPE_RANKS V2_CHUNK_ENTRIES
#define V2_SHAPE_ROWS 256 // probe rows a launch
#define V2_SHAPE_STRIDE (V2_SHAPE_RANKS + 1)
// One accumulator plane (best, sum, low and high square counters), in bytes.
#define V2_SHAPE_PLANE_BYTES (V2_SHAPE_ROWS * V2_SHAPE_STRIDE * 4)
// A sum of squares is kept in shared memory as two 32-bit counters — its
// low `V2_SQ_LO_BITS` bits and the rest — each added with a native atomic. A
// 64-bit shared atomicAdd has no instruction of its own: it compiles to a
// compare-and-swap loop, and with the chunk's warps on the same rows it spun,
// the warps drifted apart, and the tile loop's closing barrier waited them
// out. Exact: a slot takes at most 8 warp partials of < 2^38 (or 128 single
// squares < 2^35), so the low counter stays under 2^27 and the high under 2^22.
#define V2_SQ_LO_BITS 20
#define V2_SQ_LO_MASK ((1ull << V2_SQ_LO_BITS) - 1ull)

// The probe's fragment image (`V2_TILE_FRAGS` a tile): rows past the probe's
// end are zero.
extern "C" __global__ void bdp_v2_swizzle_kernel(const signed char *__restrict__ probe_rows,
                                                 int row_stride, int n_probe_tokens,
                                                 int n_qtiles, uint4 *__restrict__ frag) {
    const size_t total = (size_t)3 * n_qtiles * V2_TILE_FRAGS;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int e = (int)(idx % V2_TILE_FRAGS);
        const int qt = (int)((idx / V2_TILE_FRAGS) % n_qtiles);
        const int layer = (int)(idx / ((size_t)V2_TILE_FRAGS * n_qtiles));
        const int eb = e >> 9;
        const int ks = (e >> 5) & 15;
        const int el = e & 31;
        const int r0 = qt * V2_QT + eb * 16 + (el >> 2);
        const int r1 = r0 + 8;
        const int k = ks * 32 + (el & 3) * 4;
        const unsigned int *row0 = reinterpret_cast<const unsigned int *>(
            probe_rows + (size_t)r0 * row_stride + (size_t)layer * V2_K);
        const unsigned int *row1 = reinterpret_cast<const unsigned int *>(
            probe_rows + (size_t)r1 * row_stride + (size_t)layer * V2_K);
        const bool ok0 = r0 < n_probe_tokens;
        const bool ok1 = r1 < n_probe_tokens;
        frag[idx] = make_uint4(ok0 ? row0[k >> 2] : 0u, ok1 ? row1[k >> 2] : 0u,
                               ok0 ? row0[(k + 16) >> 2] : 0u, ok1 ? row1[(k + 16) >> 2] : 0u);
    }
}

#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
// The MMAs of one 16-row query block against the warp's token tiles: `f` is
// this lane's fragment of the block's first K-step; each K-step's fragment is
// loaded a step ahead of the MMAs that take it. (Carrying the next block's
// first fragment across as well needs four more registers than the 128 the
// two-CTA occupancy allows, and spills.)
__device__ __forceinline__ void v2_shape_block(const uint4 *__restrict__ f,
                                               const unsigned int (&b)[V2_SHAPE_NT][V2_KSTEPS][2],
                                               int (&acc)[V2_SHAPE_NT][4]) {
#pragma unroll
    for (int tile = 0; tile < V2_SHAPE_NT; tile++) {
        acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0;
    }
    uint4 a = __ldg(&f[0]);
#pragma unroll
    for (int ks = 0; ks < V2_KSTEPS; ks++) {
        uint4 an;
        if (ks + 1 < V2_KSTEPS) {
            an = __ldg(&f[(ks + 1) * 32]);
        }
#pragma unroll
        for (int tile = 0; tile < V2_SHAPE_NT; tile++) {
            // Not volatile: the MMA has outputs and no side effect, so the
            // scheduler may interleave it with the epilogue around it.
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(acc[tile][0]), "+r"(acc[tile][1]), "+r"(acc[tile][2]), "+r"(acc[tile][3])
                : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[tile][ks][0]), "r"(b[tile][ks][1]));
        }
        if (ks + 1 < V2_KSTEPS) {
            a = an;
        }
    }
}

// A block's statistics when the warp's 16 tokens are one case. Each lane's
// partials for its two rows (grp, grp + 8) are reduced over the group's four
// lanes as a reduce-scatter: lanes with tig bit 0 clear keep row grp, set keep
// row grp + 8, and the first exchange carries only the row given away. Lanes
// with tig bit 1 clear then add the row into the accumulators at shared
// address `at` (best, sum, then the square counters a plane apart), as
// predicated reductions: no branch, so the scheduler interleaves this block
// with the next block's MMAs.
__device__ __forceinline__ void v2_shape_epi_one(const int (&acc)[V2_SHAPE_NT][4], int tig,
                                                 unsigned int at) {
    int mx[2] = {INT_MIN, INT_MIN}, sm[2] = {0, 0};
    unsigned long long sq[2] = {0ull, 0ull};
#pragma unroll
    for (int half = 0; half < 2; half++) {
#pragma unroll
        for (int tile = 0; tile < V2_SHAPE_NT; tile++) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int x = acc[tile][half * 2 + i];
                mx[half] = x > mx[half] ? x : mx[half];
                sm[half] += x;
                sq[half] += (unsigned long long)((long long)x * x);
            }
        }
    }
    const int keep = tig & 1;
    const int gmx = keep ? mx[0] : mx[1];
    const int gsm = keep ? sm[0] : sm[1];
    const unsigned long long gsq = keep ? sq[0] : sq[1];
    const int omx = __shfl_xor_sync(0xFFFFFFFFu, gmx, 1);
    int kmx = keep ? mx[1] : mx[0];
    kmx = omx > kmx ? omx : kmx;
    int ksm = (keep ? sm[1] : sm[0]) + __shfl_xor_sync(0xFFFFFFFFu, gsm, 1);
    unsigned long long ksq = (keep ? sq[1] : sq[0]) + __shfl_xor_sync(0xFFFFFFFFu, gsq, 1);
    const int omx2 = __shfl_xor_sync(0xFFFFFFFFu, kmx, 2);
    kmx = omx2 > kmx ? omx2 : kmx;
    ksm += __shfl_xor_sync(0xFFFFFFFFu, ksm, 2);
    ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, 2);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "setp.eq.u32 p, %0, 0;\n\t"
        "@p red.shared.max.u32 [%1], %2;\n\t"
        "@p red.shared.add.u32 [%1+%6], %3;\n\t"
        "@p red.shared.add.u32 [%1+%7], %4;\n\t"
        "@p red.shared.add.u32 [%1+%8], %5;\n\t}"
        ::"r"((unsigned int)(tig & 2)), "r"(at), "r"(bdp2_enc(kmx)), "r"((unsigned int)ksm),
          "r"((unsigned int)(ksq & V2_SQ_LO_MASK)), "r"((unsigned int)(ksq >> V2_SQ_LO_BITS)),
          "n"(V2_SHAPE_PLANE_BYTES), "n"(2 * V2_SHAPE_PLANE_BYTES), "n"(3 * V2_SHAPE_PLANE_BYTES));
}

// A block's statistics when the warp's tokens span cases (or run past the
// chunk's scanned slots): each reading into its own token's rank, if that
// rank is in the window.
__device__ __forceinline__ void v2_shape_epi_mixed(const int (&acc)[V2_SHAPE_NT][4],
                                                   const V2Chunk &ch, int row0, int tok0, int grp,
                                                   int tig, int rw, int wcount,
                                                   unsigned int (*sh_acc)[V2_SHAPE_ROWS * V2_SHAPE_STRIDE]) {
#pragma unroll
    for (int tile = 0; tile < V2_SHAPE_NT; tile++) {
        const int n0 = tok0 + tile * 8 + tig * 2;
        const unsigned short rk0 = ch.rank[n0];
        const unsigned short rk1 = ch.rank[n0 + 1];
        const bool ok0 = (unsigned int)((int)rk0 - rw) < (unsigned int)wcount;
        const bool ok1 = (unsigned int)((int)rk1 - rw) < (unsigned int)wcount;
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int row = row0 + grp + half * 8;
            const int xa = acc[tile][half * 2];
            const int xb = acc[tile][half * 2 + 1];
            const int base = row * V2_SHAPE_STRIDE - rw;
            if (ok0) {
                const unsigned long long s2 = (unsigned long long)((long long)xa * xa);
                atomicMax(&sh_acc[0][base + rk0], bdp2_enc(xa));
                atomicAdd(&sh_acc[1][base + rk0], (unsigned int)xa);
                atomicAdd(&sh_acc[2][base + rk0], (unsigned int)(s2 & V2_SQ_LO_MASK));
                atomicAdd(&sh_acc[3][base + rk0], (unsigned int)(s2 >> V2_SQ_LO_BITS));
            }
            if (ok1) {
                const unsigned long long s2 = (unsigned long long)((long long)xb * xb);
                atomicMax(&sh_acc[0][base + rk1], bdp2_enc(xb));
                atomicAdd(&sh_acc[1][base + rk1], (unsigned int)xb);
                atomicAdd(&sh_acc[2][base + rk1], (unsigned int)(s2 & V2_SQ_LO_MASK));
                atomicAdd(&sh_acc[3][base + rk1], (unsigned int)(s2 >> V2_SQ_LO_BITS));
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(V2_SHAPE_THREADS, 2) bdp_v2_accum_kernel(
    const unsigned int *__restrict__ gallery_case,
    const uint4 *__restrict__ probe_frag,         // [layer][tile][V2_TILE_FRAGS]
    const int *__restrict__ group_layer,          // n_groups: each group's layer in a row
    const unsigned long long *__restrict__ page_ptr,
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots,
    int n_slots,
    int n_probe_tokens,
    int n_groups,
    int n_cases,
    int frag_tiles,                               // tiles a layer of `probe_frag` holds
    int tile0,                                    // this launch's first tile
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
    const int layer = group_layer[g];
    const uint4 *layer_frag = probe_frag + ((size_t)layer * frag_tiles + tile0) * V2_TILE_FRAGS;

    __shared__ V2Chunk ch;
    // The accumulators, one array so every reduction addresses off one base:
    // [0] best (order-preserving word), [1] sum (two's complement), [2] and
    // [3] the sum of squares' low and high counters.
    __shared__ unsigned int sh_acc[4][V2_SHAPE_ROWS * V2_SHAPE_STRIDE];

    const int nranks = v2_stage_chunk(ch, j0, g, n_slots, n_groups, gallery_case, page_ptr,
                                      nullptr, entry_page, entry_slots);
    if (nranks == 0) {
        return;
    }
    unsigned int bfrag[V2_SHAPE_NT][V2_KSTEPS][2];
    v2_expand_b<V2_SHAPE_NT>(ch, tq, grp, tig, bfrag);

    const uint4 *lane_frag = layer_frag + lane;
    const int n_qtiles = (n_probe_tokens + V2_QT - 1) / V2_QT;
    const int tok0 = tq * (V2_SHAPE_NT * 8);
    // A chunk's ranks are at most one a page, so this runs once; the loop
    // keeps the bound honest all the same.
    for (int rw = 0; rw < nranks; rw += V2_SHAPE_RANKS) {
        const int wcount = (nranks - rw) < V2_SHAPE_RANKS ? (nranks - rw) : V2_SHAPE_RANKS;
        for (int idx = tid; idx < n_probe_tokens * V2_SHAPE_STRIDE; idx += blockDim.x) {
            sh_acc[0][idx] = 0u;
            sh_acc[1][idx] = 0u;
            sh_acc[2][idx] = 0u;
            sh_acc[3][idx] = 0u;
        }
        __syncthreads();

        const unsigned short rq = ch.rank[tok0];
        const bool one_case = __all_sync(0xFFFFFFFFu, ch.rank[tok0 + (lane & 15)] == rq) &&
                              (unsigned int)((int)rq - rw) < (unsigned int)wcount;

        // Both 16-row query blocks of a tile in two accumulator sets. A
        // block past the probe's end multiplies zero rows; they are never
        // flushed.
        int accx[V2_SHAPE_NT][4], accy[V2_SHAPE_NT][4];
        if (one_case) {
            // Software-pipelined a block deep: each block's MMAs are issued
            // in one straight run with the previous block's epilogue, so the
            // epilogue's wait on its MMAs' last results and its two rounds of
            // shuffles overlap tensor work instead of stalling the warp.
            const unsigned int row_bytes = V2_SHAPE_STRIDE * 4;
            const unsigned int at0 =
                (unsigned int)__cvta_generic_to_shared(&sh_acc[0][0]) +
                (unsigned int)((grp + (tig & 1) * 8) * V2_SHAPE_STRIDE + (int)rq - rw) * 4u;
            v2_shape_block(lane_frag, bfrag, accx);
            int qt = 0;
            for (; qt + 1 < n_qtiles; qt++) {
                const uint4 *tf = lane_frag + (size_t)qt * V2_TILE_FRAGS;
                const unsigned int at = at0 + (unsigned int)(qt * V2_QT) * row_bytes;
                v2_shape_block(tf + V2_KSTEPS * 32, bfrag, accy);
                v2_shape_epi_one(accx, tig, at);
                v2_shape_block(tf + V2_TILE_FRAGS, bfrag, accx);
                v2_shape_epi_one(accy, tig, at + 16u * row_bytes);
            }
            const unsigned int at = at0 + (unsigned int)(qt * V2_QT) * row_bytes;
            v2_shape_block(lane_frag + (size_t)qt * V2_TILE_FRAGS + V2_KSTEPS * 32, bfrag, accy);
            v2_shape_epi_one(accx, tig, at);
            v2_shape_epi_one(accy, tig, at + 16u * row_bytes);
        } else {
            for (int qt = 0; qt < n_qtiles; qt++) {
                const uint4 *tf = lane_frag + (size_t)qt * V2_TILE_FRAGS;
                v2_shape_block(tf, bfrag, accx);
                v2_shape_block(tf + V2_KSTEPS * 32, bfrag, accy);
                v2_shape_epi_mixed(accx, ch, qt * V2_QT, tok0, grp, tig, rw, wcount, sh_acc);
                v2_shape_epi_mixed(accy, ch, qt * V2_QT + 16, tok0, grp, tig, rw, wcount, sh_acc);
            }
        }
        __syncthreads();

        // A probe row a thread (a launch has at most `V2_SHAPE_ROWS`, one a
        // thread), each of its ranks in turn.
        for (int q = tid; q < n_probe_tokens; q += blockDim.x) {
            for (int r = 0; r < wcount; r++) {
                const int sbase = q * V2_SHAPE_STRIDE + r;
                if (sh_acc[0][sbase] == 0u) {
                    continue; // no token of this rank was read
                }
                const unsigned int c = ch.rank_case[rw + r];
                const size_t gbase = ((size_t)q * n_groups + g) * n_cases + c;
                atomicMax(&case_max[gbase], sh_acc[0][sbase]);
                atomicAdd(&case_sum[gbase], (unsigned long long)(long long)(int)sh_acc[1][sbase]);
                atomicAdd(&case_sumsq[gbase],
                          ((unsigned long long)sh_acc[3][sbase] << V2_SQ_LO_BITS) + sh_acc[2][sbase]);
            }
        }
        __syncthreads();
    }
#else
    (void)gallery_case; (void)probe_frag; (void)group_layer; (void)page_ptr; (void)entry_page;
    (void)entry_slots; (void)n_slots; (void)n_probe_tokens; (void)n_groups; (void)n_cases;
    (void)frag_tiles; (void)tile0; (void)case_max; (void)case_sum; (void)case_sumsq;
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
    // A pass takes whole 32-row tiles of the fragment image.
    int chunk = bdp_probe_chunk(n_groups, n_cases);
    chunk = chunk < V2_SHAPE_ROWS ? chunk : V2_SHAPE_ROWS;
    chunk = chunk < V2_QT ? V2_QT : chunk - chunk % V2_QT;
    const size_t nc = (size_t)chunk * n_groups * n_cases;
    const int frag_tiles = (n_probe_tokens + V2_QT - 1) / V2_QT;
    static void *s_block = nullptr;
    static size_t s_cap = 0;
    static unsigned long long s_epoch = 0;
    const size_t max_bytes = (nc * sizeof(unsigned int) + 255) & ~(size_t)255;
    const size_t acc_bytes = (nc * sizeof(unsigned long long) + 255) & ~(size_t)255;
    const size_t frag_bytes = (size_t)3 * frag_tiles * V2_TILE_FRAGS * sizeof(uint4);
    unsigned int *d_max = nullptr;
    unsigned long long *d_sum = nullptr;
    unsigned long long *d_sq = nullptr;
    uint4 *d_frag = nullptr;
    int stage = V2_STAGE_ALLOC;
    cudaError_t err =
        grow_scratch(&s_block, &s_cap, &s_epoch, max_bytes + 2 * acc_bytes + frag_bytes);
    if (err == cudaSuccess) {
        d_max = (unsigned int *)s_block;
        d_sum = (unsigned long long *)((char *)s_block + max_bytes);
        d_sq = (unsigned long long *)((char *)s_block + max_bytes + acc_bytes);
        d_frag = (uint4 *)((char *)s_block + max_bytes + 2 * acc_bytes);
        stage = V2_STAGE_ACCUM;
        bdp_v2_swizzle_kernel<<<256, 256, 0, s>>>(probe_rows, row_stride, n_probe_tokens,
                                                  frag_tiles, d_frag);
        err = cudaGetLastError();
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
            bdp_v2_accum_kernel<<<grid, V2_SHAPE_THREADS, 0, s>>>(
                gallery_case, d_frag, group_layer, page_ptr, entry_page, entry_slots, n_slots,
                nq, n_groups, n_cases, frag_tiles, q0 / V2_QT, d_max, d_sum, d_sq);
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
