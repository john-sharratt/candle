// Phase locks, fused: each question's best ordered run in each section of the
// pool (docs/provenance_selection_v2.md §5), from the gallery's version-2
// signatures and the question's, both with their magnitudes.
//
// For question row i (a probe token: int8 values, scales qs[l][h]) and pool
// token t (stored values s · (1 + L), head scales gs[l][h] = G · r_{l,h}):
//
//   READING  x_l(t, i) = Σ_h (qs_h · gs_h) · acc_h, each head's dot product
//            its own MMA (heads 0 then 1, added to 0);
//   SPREAD   σ_l(i), row i's standard deviation over every pool token
//            (`prov_ls_stats_kernel`, then `prov_ls_spread_kernel`);
//   LEVEL    y_l = round(x_l · k_l(i)), k_l(i) = (1 / σ_l(i)) · 1024, an
//            integer clamped to ±2^19: the reading in 1/1024ths of its row's
//            spread. The row's mean is not subtracted — the filter adds each
//            pair and subtracts its anti-diagonal partner in the same row, so
//            a mean cancels;
//   FILTER   at a pair at least 3 from every edge of its section and question,
//            f_l = max(0, D − A), D the 7 levels on its diagonal and A on its
//            anti-diagonal; elsewhere 0;
//   SUMMED   w = f_0 + f_1 + f_2: a lock held on every layer counts three
//            times, one held on a single layer once;
//   RUN      consecutive pairs along one diagonal with w ≥ θ, each adding
//            round(w · ω(i)), its row's weight; a section's score is its
//            largest run sum. The weight moves what a run adds, never whether
//            a pair joins one.
//
// Every layer is read for every chunk: a pair below θ after one layer can
// still reach it with the next.
//
// Two launches. `run_prov_lock_count` measures each row's spread over the
// whole pool and, over a sample of its sections, the sections in which the
// row reaches θ anywhere — how common the row's lock is, from which the host
// weighs it. `run_prov_lock_score` scores every section under those spreads
// and weights.
//
// Past the levels every step is integer arithmetic or one rounded product,
// exact in any order, so a section's score is the CPU reference's
// (`sig_v2::lock_score`) exactly given the same spreads and weights. The
// spreads are sums over the pool in an order the shape fixes — f32 within a
// warp's 16 tokens, f64 past them — so a launch's are the same every time, and
// agree with the reference's to f32 rounding.
//
// The score pass runs a CTA per (question, segment): a segment is up to
// `seg_tokens` columns of one section, and its CTA reads them in chunks of 128
// tokens, 122 filtered columns each, carrying each diagonal's open run from
// chunk to chunk. A run is at most a question long, so a segment's CTA starts
// reading a question's length (and the filter's reach) before its columns:
// every run that ends in the segment is whole in that CTA, and a run it sees
// cut is a part of one that is whole elsewhere, never larger.

#include <cstdint>
#include <cuda_runtime.h>

#include "bdp_v2_chunk.cuh"
#include "../grow_scratch.cuh"

#define LS_LAYERS 3
#define LS_HALF 3
#define LS_STEP (V2_TC - 2 * LS_HALF) // filtered columns a chunk
#define LS_NQ_MAX 72                  // rows a question: the score pass's shared
                                      // memory at this many fits 99 KB (below)
#define LS_ROWS_MAX 2048              // rows a launch
#define LS_YS 129                     // a staged row's stride, in words: odd, so a
                                      // warp walking diagonals hits 32 banks
#define LS_LEVEL 1024.0f              // levels a standard deviation
#define LS_LEVEL_MAX (1 << 19)        // a level's magnitude, at most
#define LS_PAGES 5                    // pages 128 slots can touch

// The score pass: 16 warps of 8 tokens; the statistics pass: 8 warps of 16.
#define LS_SCORE_THREADS 512
#define LS_SCORE_WARPS (LS_SCORE_THREADS / 32)
#define LS_STATS_THREADS 256
#define LS_STATS_CTAS 256             // statistics CTAs a layer: fixed, so the
                                      // sums' order is the shape's alone
#define LS_STATS_GROUP 4              // row blocks a statistics CTA meets over

// A question: its first row, its rows, its first 16-row block in the
// fragment image.
struct LsQuestion {
    int row0;
    int rows;
    int rb0;
};

// A segment: the section it is in, the slots of the section, and the slots
// its CTA reads, `[y0, y1)`.
struct LsSegment {
    int sec;
    int sec_start;
    int sec_end;
    int y0;
    int y1;
};

// One chunk's staged gallery at one layer: what the B expansion reads.
struct LsChunk {
    unsigned int vlut[256];
    unsigned int sign[V2_TC * V2_SIGN_WORDS];
    unsigned int lvl[V2_TC * V2_LEVEL_WORDS];
};

// The pages a chunk's slots lie in: each layer's region, the header strip,
// the scanned-slot bits.
struct LsPages {
    const unsigned char *strip[LS_PAGES][LS_LAYERS];
    const unsigned char *head[LS_PAGES];
    unsigned int slots[LS_PAGES];
    int e0;
};

// The score pass's shared memory for a question of `nq` rows: its static
// arrays (chunk, pages, scales, row factors, carries, row hits, warp bests)
// and the two dynamic `[nq][LS_YS]` int planes.
#define LS_SCORE_STATIC_BYTES                                                              \
    (sizeof(LsChunk) + sizeof(LsPages) + sizeof(float2) * LS_LAYERS * V2_TC +              \
     sizeof(float4) * LS_LAYERS * LS_NQ_MAX + sizeof(int) * 3 * LS_NQ_MAX +                \
     sizeof(unsigned int) * LS_SCORE_WARPS)
#define LS_SCORE_DYN_BYTES(nq) ((size_t)2 * (nq) * LS_YS * sizeof(int))
// The opt-in shared memory a block may hold on sm_86, sm_89 and sm_120: 99 KB.
#define LS_SMEM_OPTIN 101376
static_assert(LS_SCORE_STATIC_BYTES + LS_SCORE_DYN_BYTES(LS_NQ_MAX) <= LS_SMEM_OPTIN,
              "a question of LS_NQ_MAX rows must fit the score pass's shared memory");

// The probe's fragment image, `[layer][block][ks][lane]` uint4: block `b`
// holds rows `rb_row0[b] ..` (at most 16, `rb_rows[b]` of them), zero past
// them. Every question starts a block.
__global__ void prov_ls_swizzle_kernel(const signed char *__restrict__ rows, int row_stride,
                                       const int *__restrict__ rb_row0,
                                       const int *__restrict__ rb_rows, int n_blocks,
                                       uint4 *__restrict__ frag) {
    const size_t total = (size_t)LS_LAYERS * n_blocks * V2_KSTEPS * 32;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int lane = (int)(idx & 31);
        const int ks = (int)((idx >> 5) % V2_KSTEPS);
        const size_t rest = idx / ((size_t)V2_KSTEPS * 32);
        const int b = (int)(rest % n_blocks);
        const int layer = (int)(rest / n_blocks);
        const int r = lane >> 2;
        const int k = ks * 32 + (lane & 3) * 4;
        const int n = rb_rows[b];
        const unsigned int *row0 = reinterpret_cast<const unsigned int *>(
            rows + (size_t)(rb_row0[b] + r) * row_stride + (size_t)layer * V2_K);
        const unsigned int *row1 = reinterpret_cast<const unsigned int *>(
            rows + (size_t)(rb_row0[b] + r + 8) * row_stride + (size_t)layer * V2_K);
        const bool ok0 = r < n;
        const bool ok1 = r + 8 < n;
        frag[idx] = make_uint4(ok0 ? row0[k >> 2] : 0u, ok1 ? row1[k >> 2] : 0u,
                               ok0 ? row0[(k + 16) >> 2] : 0u, ok1 ? row1[(k + 16) >> 2] : 0u);
    }
}

#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
// The pages of slots `[base, base + 128)`, read once a chunk so the staging
// copies take their sources from shared memory rather than a chain of global
// loads. The caller synchronises before use.
__device__ __forceinline__ void ls_pages(LsPages &p, int base, int n_slots,
                                         const unsigned long long *__restrict__ page_ptr,
                                         const unsigned long long *__restrict__ page_head,
                                         const unsigned int *__restrict__ entry_page,
                                         const unsigned int *__restrict__ entry_slots) {
    const int tid = threadIdx.x;
    const int e0 = base >> 5;
    if (tid < LS_PAGES) {
        const int e = e0 + tid;
        const bool live = e * V2_PAGE_TOKENS < n_slots;
        const unsigned int page = live ? entry_page[e] : 0u;
#pragma unroll
        for (int l = 0; l < LS_LAYERS; l++) {
            p.strip[tid][l] = (const unsigned char *)page_ptr[(size_t)page * LS_LAYERS + l];
        }
        p.head[tid] = (const unsigned char *)page_head[page];
        p.slots[tid] = live ? entry_slots[e] : 0u;
    }
    if (tid == 0) {
        p.e0 = e0;
    }
}

// Whether chunk token `t` (slot `base + t`) is staged: below `cnt` and
// scanned.
__device__ __forceinline__ bool ls_live(const LsPages &p, int base, int t, int cnt) {
    const int slot = base + t;
    return t < cnt && ((p.slots[(slot >> 5) - p.e0] >> (slot & 31)) & 1u);
}

// Each staged token's head scales at every layer, `gs[layer][t]`, 0 for a
// token not staged.
__device__ __forceinline__ void ls_scales(float2 (*gs)[V2_TC], const LsPages &p, int base,
                                          int cnt, const float *__restrict__ lut) {
    for (int t = threadIdx.x; t < V2_TC; t += blockDim.x) {
        float2 s[LS_LAYERS];
#pragma unroll
        for (int l = 0; l < LS_LAYERS; l++) {
            s[l] = make_float2(0.0f, 0.0f);
        }
        if (ls_live(p, base, t, cnt)) {
            const int slot = base + t;
            const uint2 hd = *reinterpret_cast<const uint2 *>(
                p.head[(slot >> 5) - p.e0] + (size_t)(slot & 31) * V2_HEAD_BYTES);
            const float g = lut[hd.x & 0xFFu];
#pragma unroll
            for (int l = 0; l < LS_LAYERS; l++) {
                const int b0 = 1 + 2 * l;
                const unsigned int e0 = b0 < 4 ? (hd.x >> (8 * b0)) & 0xFFu
                                               : (hd.y >> (8 * (b0 - 4))) & 0xFFu;
                const unsigned int e1 = b0 + 1 < 4 ? (hd.x >> (8 * (b0 + 1))) & 0xFFu
                                                   : (hd.y >> (8 * (b0 + 1 - 4))) & 0xFFu;
                s[l] = make_float2(__fmul_rn(g, lut[e0]), __fmul_rn(g, lut[e1]));
            }
        }
#pragma unroll
        for (int l = 0; l < LS_LAYERS; l++) {
            gs[l][t] = s[l];
        }
    }
}

// Stage the chunk's signs and levels at `layer`; an unstaged token's copy
// reads nothing and fills zeros. Waits for its copies and synchronises.
__device__ __forceinline__ void ls_stage(LsChunk &c, const LsPages &p, int base, int cnt,
                                         int layer) {
    const int tid = threadIdx.x;
    for (int idx = tid; idx < V2_TC * 5; idx += blockDim.x) {
        const bool level = idx >= V2_TC * 4;
        const int t = level ? idx - V2_TC * 4 : idx >> 2;
        const int h = idx & 3;
        const int slot = base + t;
        const int sl = slot & 31;
        const bool live = ls_live(p, base, t, cnt);
        const unsigned char *strip = p.strip[live ? (slot >> 5) - p.e0 : 0][layer];
        const unsigned char *src = !live ? strip
            : !level ? strip + (size_t)sl * V2_SIGN_BYTES + 16 * h
                     : strip + (size_t)V2_PAGE_TOKENS * V2_SIGN_BYTES + (size_t)sl * V2_LEVEL_BYTES;
        unsigned int *dst = !level ? &c.sign[t * V2_SIGN_WORDS + 4 * h] : &c.lvl[t * V2_LEVEL_WORDS];
        const unsigned int saddr = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(src),
                     "r"(live ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
    __syncthreads();
}

// One 16-row block's dot products against the warp's `NT × 8` tokens:
// `acc[tile][h]`, each head's its own.
template <int NT>
__device__ __forceinline__ void ls_block(const uint4 *__restrict__ af, int lane,
                                         const unsigned int (&b)[NT][V2_KSTEPS][2],
                                         int (&acc)[NT][2][4]) {
#pragma unroll
    for (int tile = 0; tile < NT; tile++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            acc[tile][h][0] = acc[tile][h][1] = acc[tile][h][2] = acc[tile][h][3] = 0;
            v2_mma(af, lane, b[tile], h * V2_HEAD_KSTEPS, (h + 1) * V2_HEAD_KSTEPS, acc[tile][h]);
        }
    }
}

// A pair's reading from its heads' dot products and scales.
__device__ __forceinline__ float ls_reading(float qs0, float qs1, float2 gs, int a0, int a1) {
    float x = 0.0f;
    x = __fadd_rn(x, __fmul_rn(__fmul_rn(qs0, gs.x), (float)a0));
    x = __fadd_rn(x, __fmul_rn(__fmul_rn(qs1, gs.y), (float)a1));
    return x;
}

// A reading's level: `round(x · k)`, clamped.
__device__ __forceinline__ int ls_level(float x, float k) {
    const int y = __float2int_rn(__fmul_rn(x, k));
    return y > LS_LEVEL_MAX ? LS_LEVEL_MAX : (y < -LS_LEVEL_MAX ? -LS_LEVEL_MAX : y);
}

// What a pair of value `v` adds to a run under its row's weight `w`:
// `round(v · w)`, ties to even, as u32 (saturating).
__device__ __forceinline__ unsigned int ls_weighted(int v, float w) {
    return __float2uint_rn(__fmul_rn(__int2float_rn(v), w));
}

// `a + b`, held at the u32 ceiling.
__device__ __forceinline__ unsigned int ls_add_sat(unsigned int a, unsigned int b) {
    return a > 0xFFFFFFFFu - b ? 0xFFFFFFFFu : a + b;
}
#endif

// Each row's readings over the pool, summed, in an order fixed by the shape
// alone, so a launch's spreads are the same every time. `LS_STATS_CTAS` CTAs
// a layer, CTA `c` taking chunks `c, c + LS_STATS_CTAS, ..` of 128 slots in
// turn. A warp adds its 16 tokens' readings of each row in f32; the CTA adds
// its 8 warps' in order, in f64 (`acc`, `rows × 2`, dynamic), and writes its
// totals to `part[(layer · LS_STATS_CTAS + c) · rows + row]` (sum, sum of
// squares).
__global__ void __launch_bounds__(LS_STATS_THREADS, 2) prov_ls_stats_kernel(
    const unsigned long long *__restrict__ page_ptr,
    const unsigned long long *__restrict__ page_head,
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots,
    const float *__restrict__ scale_lut,
    const uint4 *__restrict__ frag,
    const float *__restrict__ probe_scales, // [row][layer][head]
    const int *__restrict__ rb_row0,
    const int *__restrict__ rb_rows,
    int n_blocks,
    int n_rows,
    int n_slots,
    double2 *__restrict__ part)
{
#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
    const int layer = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int tq = tid >> 5;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    __shared__ LsChunk ch;
    __shared__ LsPages pg;
    __shared__ float2 gs[LS_LAYERS][V2_TC];
    // Each warp's sums of a block's 16 rows, a ring of two groups of
    // `LS_STATS_GROUP` blocks: the CTA meets once a group, and the group
    // after writes the other half of the ring.
    __shared__ float2 wsum[2 * LS_STATS_GROUP][LS_STATS_THREADS / 32][16];
    extern __shared__ double2 acc_rows[]; // [row]

    v2_fill_vlut(ch);
    for (int i = tid; i < n_rows; i += blockDim.x) {
        acc_rows[i] = make_double2(0.0, 0.0);
    }
    const int n_chunks = (n_slots + V2_TC - 1) / V2_TC;
    for (int c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        const int j0 = c * V2_TC;
        const int cnt = (n_slots - j0) < V2_TC ? (n_slots - j0) : V2_TC;
        ls_pages(pg, j0, n_slots, page_ptr, page_head, entry_page, entry_slots);
        __syncthreads();
        ls_scales(gs, pg, j0, cnt, scale_lut);
        ls_stage(ch, pg, j0, cnt, layer);
        unsigned int bfrag[2][V2_KSTEPS][2];
        v2_expand_b<2>(ch, tq, grp, tig, bfrag);

        for (int b = 0; b < n_blocks; b++) {
            int acc[2][2][4];
            ls_block<2>(frag + ((size_t)layer * n_blocks + b) * V2_KSTEPS * 32, lane, bfrag, acc);
            const int nrow = rb_rows[b];
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const int r = grp + half * 8;
                const int row = rb_row0[b] + (r < nrow ? r : 0);
                const float qs0 = probe_scales[(size_t)row * 6 + layer * 2];
                const float qs1 = probe_scales[(size_t)row * 6 + layer * 2 + 1];
                float s = 0.0f, q = 0.0f;
#pragma unroll
                for (int tile = 0; tile < 2; tile++) {
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int n = tq * 16 + tile * 8 + tig * 2 + e;
                        const float x = ls_reading(qs0, qs1, gs[layer][n],
                                                   acc[tile][0][half * 2 + e],
                                                   acc[tile][1][half * 2 + e]);
                        s = __fadd_rn(s, x);
                        q = __fadd_rn(q, __fmul_rn(x, x));
                    }
                }
                s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, 1));
                q = __fadd_rn(q, __shfl_xor_sync(0xFFFFFFFFu, q, 1));
                s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, 2));
                q = __fadd_rn(q, __shfl_xor_sync(0xFFFFFFFFu, q, 2));
                if (tig == 0) {
                    wsum[b % (2 * LS_STATS_GROUP)][tq][r] = make_float2(s, q);
                }
            }
            // At a group's end, its blocks' rows, each warp's in order.
            if ((b % LS_STATS_GROUP) == LS_STATS_GROUP - 1 || b == n_blocks - 1) {
                __syncthreads();
                const int g0 = b - b % LS_STATS_GROUP;
                const int bb = g0 + (tid >> 4);
                const int r = tid & 15;
                if (tid < 16 * LS_STATS_GROUP && bb <= b && r < rb_rows[bb]) {
                    double2 a = acc_rows[rb_row0[bb] + r];
#pragma unroll
                    for (int w = 0; w < LS_STATS_THREADS / 32; w++) {
                        const float2 v = wsum[bb % (2 * LS_STATS_GROUP)][w][r];
                        a.x = __dadd_rn(a.x, (double)v.x);
                        a.y = __dadd_rn(a.y, (double)v.y);
                    }
                    acc_rows[rb_row0[bb] + r] = a;
                }
            }
        }
    }
    __syncthreads();
    double2 *out = part + ((size_t)layer * gridDim.x + blockIdx.x) * n_rows;
    for (int row = tid; row < n_rows; row += blockDim.x) {
        out[row] = acc_rows[row];
    }
#else
    (void)page_ptr; (void)page_head; (void)entry_page; (void)entry_slots; (void)scale_lut;
    (void)frag; (void)probe_scales; (void)rb_row0; (void)rb_rows; (void)n_blocks; (void)n_rows;
    (void)n_slots; (void)part;
#endif
}

// Each row's spread at each layer from the statistics CTAs' sums over `n`
// pool tokens, added in CTA order: the standard deviation, never below
// `FLT_EPSILON` — `RowStats::mean_sd`.
__global__ void prov_ls_spread_kernel(const double2 *__restrict__ part, int n_rows, double n,
                                      float *__restrict__ sd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * LS_LAYERS) {
        return;
    }
    const int row = idx / LS_LAYERS;
    const int layer = idx % LS_LAYERS;
    double s = 0.0, q = 0.0;
    for (int c = 0; c < LS_STATS_CTAS; c++) {
        const double2 v = part[((size_t)layer * LS_STATS_CTAS + c) * n_rows + row];
        s = __dadd_rn(s, v.x);
        q = __dadd_rn(q, v.y);
    }
    const double mean = __ddiv_rn(s, n);
    double var = __dsub_rn(__ddiv_rn(q, n), __dmul_rn(mean, mean));
    var = var > 0.0 ? var : 0.0;
    const float r = __double2float_rn(__dsqrt_rn(var));
    sd[(size_t)row * LS_LAYERS + layer] = r > 1.1920929e-7f ? r : 1.1920929e-7f;
}

// The score pass: a CTA per (question, segment). Dynamic shared memory holds
// the chunk's levels `ys[row][LS_YS]` at one layer and its filtered values
// summed over the layers so far, `ws[row][LS_YS]`, a question's rows each.
//
// `COUNT`: instead of runs, mark each row that reaches θ at any pair of the
// segment, `out_hit[row × n_sections + section] = 1`. Otherwise each
// section's largest weighted run sum, `out_score[question × n_sections +
// section]`.
template <bool COUNT>
__global__ void __launch_bounds__(LS_SCORE_THREADS, 1) prov_ls_score_kernel(
    const unsigned long long *__restrict__ page_ptr,
    const unsigned long long *__restrict__ page_head,
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots,
    int n_slots,
    const float *__restrict__ scale_lut,
    const uint4 *__restrict__ frag,
    const float *__restrict__ probe_scales,
    const float *__restrict__ sd,           // [row][layer]
    const float *__restrict__ row_weight,   // [row]; read when scoring
    const LsQuestion *__restrict__ questions,
    const LsSegment *__restrict__ segments,
    int n_blocks,
    int n_sections,
    int theta,
    unsigned int *__restrict__ out_score,   // [question][section]; when scoring
    unsigned char *__restrict__ out_hit)    // [row][section]; when counting
{
#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
    // Segments on x, whose limit is 2^31 − 1: a pool with its calibration
    // questions runs to hundreds of thousands, past y's 65,535.
    const int qi = blockIdx.y;
    const LsSegment seg = segments[blockIdx.x];
    const LsQuestion qn = questions[qi];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int tq = tid >> 5;
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int nq = qn.rows;
    const int nrb = (nq + 15) >> 4;

    __shared__ LsChunk ch;
    __shared__ LsPages pg;
    __shared__ float2 gs[LS_LAYERS][V2_TC];
    // Each row's factors at each layer: qs₀, qs₁, k = 1024 / σ and its
    // weight.
    __shared__ float4 rowf[LS_LAYERS][LS_NQ_MAX];
    __shared__ int carry[2][LS_NQ_MAX];
    __shared__ unsigned int wbest[LS_SCORE_WARPS];
    __shared__ int hit[LS_NQ_MAX];
    extern __shared__ int dyn[];
    int *ys = dyn;                          // [nq][LS_YS]
    int *ws = dyn + (size_t)nq * LS_YS;     // [nq][LS_YS]

    v2_fill_vlut(ch);
    for (int idx = tid; idx < LS_LAYERS * nq; idx += blockDim.x) {
        const int l = idx / nq;
        const int i = idx % nq;
        const int row = qn.row0 + i;
        const float k = __fmul_rn(__frcp_rn(sd[(size_t)row * LS_LAYERS + l]), LS_LEVEL);
        rowf[l][i] = make_float4(probe_scales[(size_t)row * 6 + l * 2],
                                 probe_scales[(size_t)row * 6 + l * 2 + 1], k,
                                 COUNT ? 1.0f : row_weight[row]);
    }
    for (int i = tid; i < LS_NQ_MAX; i += blockDim.x) {
        carry[0][i] = 0;
        hit[i] = 0;
    }
    unsigned int best = 0u;
    int cur = 0;

    for (int c0 = seg.y0; c0 + 2 * LS_HALF < seg.y1; c0 += LS_STEP) {
        const int cnt = (seg.y1 - c0) < V2_TC ? (seg.y1 - c0) : V2_TC;
        const int t_end = cnt - LS_HALF; // filtered columns [LS_HALF, t_end)
        ls_pages(pg, c0, n_slots, page_ptr, page_head, entry_page, entry_slots);
        __syncthreads();
        ls_scales(gs, pg, c0, cnt, scale_lut);
        for (int l = 0; l < LS_LAYERS; l++) {
            ls_stage(ch, pg, c0, cnt, l);
            unsigned int bfrag[1][V2_KSTEPS][2];
            v2_expand_b<1>(ch, tq, grp, tig, bfrag);
            for (int rb = 0; rb < nrb; rb++) {
                int acc[1][2][4];
                ls_block<1>(frag + ((size_t)l * n_blocks + qn.rb0 + rb) * V2_KSTEPS * 32, lane,
                            bfrag, acc);
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    const int i = rb * 16 + grp + half * 8;
                    if (i < nq) {
                        const float4 f = rowf[l][i];
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int n = tq * 8 + tig * 2 + e;
                            const float x = ls_reading(f.x, f.y, gs[l][n], acc[0][0][half * 2 + e],
                                                       acc[0][1][half * 2 + e]);
                            ys[i * LS_YS + n] = ls_level(x, f.z);
                        }
                    }
                }
            }
            __syncthreads();
            // Filter the interior rows and add to the layers so far.
            const int n = LS_HALF + (tid & (V2_TC - 1));
            const int t = c0 + n;
            const bool col_in = n < t_end;
            const bool sec_in = t - LS_HALF >= seg.sec_start && t + LS_HALF < seg.sec_end;
            if (col_in) {
                for (int i = LS_HALF + (tid >> 7); i + LS_HALF < nq; i += LS_SCORE_THREADS / V2_TC) {
                    int *wp = &ws[i * LS_YS + n];
                    int f = 0;
                    if (sec_in) {
                        int d = 0, a = 0;
#pragma unroll
                        for (int k = 0; k <= 2 * LS_HALF; k++) {
                            const int r = (i + k - LS_HALF) * LS_YS;
                            d += ys[r + n + k - LS_HALF];
                            a += ys[r + n + LS_HALF - k];
                        }
                        f = d > a ? d - a : 0;
                    }
                    *wp = l == 0 ? f : *wp + f;
                }
            }
            __syncthreads();
        }
        const int ncol = t_end - LS_HALF;
        if (COUNT) {
            // The rows that reach θ anywhere in the chunk's filtered columns.
            for (int idx = tid; idx < nq * ncol; idx += blockDim.x) {
                const int i = idx / ncol;
                const int n = LS_HALF + idx % ncol;
                if (i >= LS_HALF && i + LS_HALF < nq && ws[i * LS_YS + n] >= theta) {
                    hit[i] = 1;
                }
            }
            __syncthreads();
            continue;
        }
        // The runs: a thread a diagonal through columns [LS_HALF, t_end), the
        // rows the filter reaches.
        for (int d = tid; d < nq + ncol - 1; d += blockDim.x) {
            int i, n;
            unsigned int sum;
            if (d < nq) {
                i = d;
                n = LS_HALF;
                sum = (unsigned int)carry[cur][i];
            } else {
                i = 0;
                n = LS_HALF + d - nq + 1;
                sum = 0u;
            }
            for (; i < nq && n < t_end; i++, n++) {
                const int v = (i >= LS_HALF && i + LS_HALF < nq) ? ws[i * LS_YS + n] : 0;
                if (v >= theta) {
                    sum = ls_add_sat(sum, ls_weighted(v, rowf[0][i].w));
                    best = sum > best ? sum : best;
                } else {
                    sum = 0u;
                }
            }
            if (i < nq) {
                carry[cur ^ 1][i] = (int)sum;
            }
        }
        if (tid == 0) {
            carry[cur ^ 1][0] = 0;
        }
        cur ^= 1;
        __syncthreads();
    }

    if (COUNT) {
        for (int i = tid; i < nq; i += blockDim.x) {
            if (hit[i]) {
                out_hit[(size_t)(qn.row0 + i) * n_sections + seg.sec] = 1;
            }
        }
        return;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned int o = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        best = o > best ? o : best;
    }
    if (lane == 0) {
        wbest[tq] = best;
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int b = 0u;
#pragma unroll
        for (int w = 0; w < LS_SCORE_WARPS; w++) {
            b = wbest[w] > b ? wbest[w] : b;
        }
        if (b > 0u) {
            atomicMax(&out_score[(size_t)qi * n_sections + seg.sec], b);
        }
    }
#else
    (void)page_ptr; (void)page_head; (void)entry_page; (void)entry_slots; (void)n_slots;
    (void)scale_lut; (void)frag; (void)probe_scales; (void)sd; (void)row_weight;
    (void)questions; (void)segments; (void)n_blocks; (void)n_sections; (void)theta;
    (void)out_score; (void)out_hit;
#endif
}

#define LS_STAGE_ALLOC 1
#define LS_STAGE_UPLOAD 2
#define LS_STAGE_STATS 3
#define LS_STAGE_SCORE 4

// A launch's host tables — its questions, their 16-row blocks and the segments
// of the sections it reads — in one allocation, and what they measure.
struct LsHost {
    unsigned char *bytes;
    size_t size;
    size_t q_bytes;
    size_t seg_bytes;
    int n_rows;
    int n_blocks;
    int nq_max;
    int n_segments;
    long long n_pool;
};

// The tables for `q_rows` against the sections `read` names (each segment's
// section the index of its entry in `read`), every section of the pool
// checked against `n_slots` and counted into `n_pool`. False when the shape
// cannot run.
static bool ls_host(const int *q_rows, int n_questions, const int *sec_slot, const int *sec_len,
                    int n_sections, const int *read, int n_read, int seg_tokens, int n_slots,
                    LsHost *h) {
    *h = LsHost{};
    for (int q = 0; q < n_questions; q++) {
        if (q_rows[q] <= 0 || q_rows[q] > LS_NQ_MAX) {
            return false;
        }
        h->n_rows += q_rows[q];
        h->n_blocks += (q_rows[q] + 15) / 16;
        h->nq_max = q_rows[q] > h->nq_max ? q_rows[q] : h->nq_max;
    }
    if (h->n_rows > LS_ROWS_MAX) {
        return false;
    }
    for (int s = 0; s < n_sections; s++) {
        if (sec_len[s] < 0 || sec_slot[s] < 0 || sec_slot[s] + sec_len[s] > n_slots) {
            return false;
        }
        h->n_pool += sec_len[s];
    }
    for (int k = 0; k < n_read; k++) {
        if (read[k] < 0 || read[k] >= n_sections) {
            return false;
        }
        h->n_segments += (sec_len[read[k]] + seg_tokens - 1) / seg_tokens;
    }
    if (h->n_pool <= 0) {
        return false;
    }
    h->q_bytes = (size_t)n_questions * sizeof(LsQuestion);
    h->seg_bytes = (size_t)h->n_segments * sizeof(LsSegment);
    const size_t rb_bytes = (size_t)2 * h->n_blocks * sizeof(int);
    h->size = (h->q_bytes + h->seg_bytes + rb_bytes + 255) & ~(size_t)255;
    h->bytes = new unsigned char[h->size];
    LsQuestion *h_q = reinterpret_cast<LsQuestion *>(h->bytes);
    LsSegment *h_seg = reinterpret_cast<LsSegment *>(h->bytes + h->q_bytes);
    int *h_rb_row0 = reinterpret_cast<int *>(h->bytes + h->q_bytes + h->seg_bytes);
    int *h_rb_rows = h_rb_row0 + h->n_blocks;
    for (int q = 0, row = 0, b = 0; q < n_questions; q++) {
        h_q[q] = LsQuestion{row, q_rows[q], b};
        for (int r = 0; r < q_rows[q]; r += 16, b++) {
            h_rb_row0[b] = row + r;
            h_rb_rows[b] = (q_rows[q] - r) < 16 ? (q_rows[q] - r) : 16;
        }
        row += q_rows[q];
    }
    // A segment's CTA reads from a question's length and the filter's reach
    // before its first column, and the filter's reach past its last.
    const int lead = h->nq_max + LS_HALF;
    for (int k = 0, g = 0; k < n_read; k++) {
        const int a = sec_slot[read[k]];
        const int e = a + sec_len[read[k]];
        for (int s0 = a; s0 < e; s0 += seg_tokens, g++) {
            const int s1 = (s0 + seg_tokens) < e ? (s0 + seg_tokens) : e;
            const int y0 = (s0 - lead) > a ? (s0 - lead) : a;
            const int y1 = (s1 + LS_HALF) < e ? (s1 + LS_HALF) : e;
            h_seg[g] = LsSegment{k, a, e, y0, y1};
        }
    }
    return true;
}

// Whether the device runs the kernels: sm_80 or later.
static bool ls_device_ok() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) ==
               cudaSuccess &&
           major >= 8;
}

// The counting launcher (see `api.rs`): each row's spread over the pool into
// `out_sd`, and `out_hit[row × n_sample + k]` 1 where the row reaches θ in
// section `sample[k]`. 0 ok, 1 when the device or the shape cannot run it, or
// a negative stage-encoded cudaError (`-(stage · 1000 + err)`).
extern "C" int run_prov_lock_count(
    const unsigned long long *page_ptr,
    const unsigned long long *page_head,
    const unsigned int *entry_page,
    const unsigned int *entry_slots,
    int n_slots,
    const float *scale_lut,
    const signed char *probe_rows,
    int row_stride,
    const float *probe_scales,
    const int *q_rows,
    int n_questions,
    const int *sec_slot,
    const int *sec_len,
    int n_sections,
    const int *sample,
    int n_sample,
    int seg_tokens,
    int theta,
    float *out_sd,
    unsigned char *out_hit,
    void *stream)
{
    if (page_ptr == nullptr || page_head == nullptr || entry_page == nullptr ||
        entry_slots == nullptr || scale_lut == nullptr || probe_rows == nullptr ||
        probe_scales == nullptr || q_rows == nullptr || sec_slot == nullptr ||
        sec_len == nullptr || sample == nullptr || out_sd == nullptr || out_hit == nullptr ||
        n_slots <= 0 || n_questions <= 0 || n_sections <= 0 || n_sample <= 0 ||
        seg_tokens <= 0 || row_stride <= 0 || row_stride % 16 != 0 || theta <= 0 ||
        !ls_device_ok()) {
        return 1;
    }
    LsHost h;
    if (!ls_host(q_rows, n_questions, sec_slot, sec_len, n_sections, sample, n_sample,
                 seg_tokens, n_slots, &h)) {
        return 1;
    }

    cudaStream_t s = (cudaStream_t)stream;
    (void)cudaGetLastError();
    static void *s_block = nullptr;
    static size_t s_cap = 0;
    static unsigned long long s_epoch = 0;
    const size_t frag_bytes = (size_t)LS_LAYERS * h.n_blocks * V2_KSTEPS * 32 * sizeof(uint4);
    const size_t stats_bytes =
        ((size_t)LS_LAYERS * LS_STATS_CTAS * h.n_rows * sizeof(double2) + 255) & ~(size_t)255;
    int stage = LS_STAGE_ALLOC;
    cudaError_t err = grow_scratch(&s_block, &s_cap, &s_epoch, frag_bytes + stats_bytes + h.size);
    uint4 *d_frag = nullptr;
    double2 *d_part = nullptr;
    unsigned char *d_host = nullptr;
    if (err == cudaSuccess) {
        d_frag = (uint4 *)s_block;
        d_part = (double2 *)((char *)s_block + frag_bytes);
        d_host = (unsigned char *)s_block + frag_bytes + stats_bytes;
        stage = LS_STAGE_UPLOAD;
        err = cudaMemcpyAsync(d_host, h.bytes, h.size, cudaMemcpyHostToDevice, s);
    }
    // A pageable copy returns once the source is staged.
    delete[] h.bytes;
    const LsQuestion *d_q = reinterpret_cast<const LsQuestion *>(d_host);
    const LsSegment *d_seg = reinterpret_cast<const LsSegment *>(d_host + h.q_bytes);
    const int *d_rb_row0 = reinterpret_cast<const int *>(d_host + h.q_bytes + h.seg_bytes);
    const int *d_rb_rows = d_rb_row0 + h.n_blocks;
    if (err == cudaSuccess) {
        // Hits are marked, never cleared: every flag starts at 0.
        err = cudaMemsetAsync(out_hit, 0, (size_t)h.n_rows * n_sample, s);
    }
    if (err == cudaSuccess) {
        stage = LS_STAGE_STATS;
        const size_t acc_rows = (size_t)h.n_rows * sizeof(double2);
        err = cudaFuncSetAttribute(prov_ls_stats_kernel,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)acc_rows);
        if (err == cudaSuccess) {
            prov_ls_swizzle_kernel<<<256, 256, 0, s>>>(probe_rows, row_stride, d_rb_row0,
                                                       d_rb_rows, h.n_blocks, d_frag);
            const dim3 grid(LS_STATS_CTAS, LS_LAYERS);
            prov_ls_stats_kernel<<<grid, LS_STATS_THREADS, acc_rows, s>>>(
                page_ptr, page_head, entry_page, entry_slots, scale_lut, d_frag, probe_scales,
                d_rb_row0, d_rb_rows, h.n_blocks, h.n_rows, n_slots, d_part);
            const int n_entries = h.n_rows * LS_LAYERS;
            prov_ls_spread_kernel<<<(n_entries + 255) / 256, 256, 0, s>>>(
                d_part, h.n_rows, (double)h.n_pool, out_sd);
            err = cudaGetLastError();
        }
    }
    if (err == cudaSuccess && h.n_segments > 0) {
        stage = LS_STAGE_SCORE;
        const size_t dyn = LS_SCORE_DYN_BYTES(h.nq_max);
        err = cudaFuncSetAttribute(prov_ls_score_kernel<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
        if (err == cudaSuccess) {
            const dim3 grid(h.n_segments, n_questions);
            prov_ls_score_kernel<true><<<grid, LS_SCORE_THREADS, dyn, s>>>(
                page_ptr, page_head, entry_page, entry_slots, n_slots, scale_lut, d_frag,
                probe_scales, out_sd, nullptr, d_q, d_seg, h.n_blocks, n_sample, theta, nullptr,
                out_hit);
            err = cudaGetLastError();
        }
    }
    // A refused attribute or launch leaves its error on the thread; read it
    // here, where it is reported, so the next launch on the stream is not
    // blamed for it.
    (void)cudaGetLastError();
    return err == cudaSuccess ? 0 : -(stage * 1000 + (int)err);
}

// The scoring launcher (see `api.rs`): each question's largest weighted run
// sum in each section under the spreads `sd` and the row weights
// `row_weight`. 0 ok, 1 when the device or the shape cannot run it, or a
// negative stage-encoded cudaError (`-(stage · 1000 + err)`).
extern "C" int run_prov_lock_score(
    const unsigned long long *page_ptr,
    const unsigned long long *page_head,
    const unsigned int *entry_page,
    const unsigned int *entry_slots,
    int n_slots,
    const float *scale_lut,
    const signed char *probe_rows,
    int row_stride,
    const float *probe_scales,
    const int *q_rows,
    int n_questions,
    const int *sec_slot,
    const int *sec_len,
    int n_sections,
    int seg_tokens,
    int theta,
    const float *sd,
    const float *row_weight,
    unsigned int *out_score,
    void *stream)
{
    if (page_ptr == nullptr || page_head == nullptr || entry_page == nullptr ||
        entry_slots == nullptr || scale_lut == nullptr || probe_rows == nullptr ||
        probe_scales == nullptr || q_rows == nullptr || sec_slot == nullptr ||
        sec_len == nullptr || sd == nullptr || row_weight == nullptr || out_score == nullptr ||
        n_slots <= 0 || n_questions <= 0 || n_sections <= 0 || seg_tokens <= 0 ||
        row_stride <= 0 || row_stride % 16 != 0 || theta <= 0 || !ls_device_ok()) {
        return 1;
    }
    int *every = new int[n_sections];
    for (int k = 0; k < n_sections; k++) {
        every[k] = k;
    }
    LsHost h;
    const bool ok = ls_host(q_rows, n_questions, sec_slot, sec_len, n_sections, every,
                            n_sections, seg_tokens, n_slots, &h);
    delete[] every;
    if (!ok) {
        return 1;
    }

    cudaStream_t s = (cudaStream_t)stream;
    (void)cudaGetLastError();
    static void *s_block = nullptr;
    static size_t s_cap = 0;
    static unsigned long long s_epoch = 0;
    const size_t frag_bytes = (size_t)LS_LAYERS * h.n_blocks * V2_KSTEPS * 32 * sizeof(uint4);
    int stage = LS_STAGE_ALLOC;
    cudaError_t err = grow_scratch(&s_block, &s_cap, &s_epoch, frag_bytes + h.size);
    uint4 *d_frag = nullptr;
    unsigned char *d_host = nullptr;
    if (err == cudaSuccess) {
        d_frag = (uint4 *)s_block;
        d_host = (unsigned char *)s_block + frag_bytes;
        stage = LS_STAGE_UPLOAD;
        err = cudaMemcpyAsync(d_host, h.bytes, h.size, cudaMemcpyHostToDevice, s);
    }
    // A pageable copy returns once the source is staged.
    delete[] h.bytes;
    const LsQuestion *d_q = reinterpret_cast<const LsQuestion *>(d_host);
    const LsSegment *d_seg = reinterpret_cast<const LsSegment *>(d_host + h.q_bytes);
    const int *d_rb_row0 = reinterpret_cast<const int *>(d_host + h.q_bytes + h.seg_bytes);
    const int *d_rb_rows = d_rb_row0 + h.n_blocks;
    if (err == cudaSuccess) {
        // A section no run reaches keeps 0: the scores are maxima over CTAs.
        err = cudaMemsetAsync(out_score, 0,
                              (size_t)n_questions * n_sections * sizeof(unsigned int), s);
    }
    if (err == cudaSuccess) {
        stage = LS_STAGE_SCORE;
        const size_t dyn = LS_SCORE_DYN_BYTES(h.nq_max);
        err = cudaFuncSetAttribute(prov_ls_score_kernel<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
        if (err == cudaSuccess) {
            prov_ls_swizzle_kernel<<<256, 256, 0, s>>>(probe_rows, row_stride, d_rb_row0,
                                                       d_rb_rows, h.n_blocks, d_frag);
            const dim3 grid(h.n_segments, n_questions);
            prov_ls_score_kernel<false><<<grid, LS_SCORE_THREADS, dyn, s>>>(
                page_ptr, page_head, entry_page, entry_slots, n_slots, scale_lut, d_frag,
                probe_scales, sd, row_weight, d_q, d_seg, h.n_blocks, n_sections, theta,
                out_score, nullptr);
            err = cudaGetLastError();
        }
    }
    (void)cudaGetLastError();
    return err == cudaSuccess ? 0 : -(stage * 1000 + (int)err);
}
