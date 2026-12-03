// Phase 3 on the card (docs/provenance_selection_v2.md §9.11): questions' raw Q
// against sections' L43 K held as Q2_K K pages beside the gallery's signature
// pages.
//
// A K page holds 32 tokens' K, `[head][token]` of one Q2_K block each (ggml's
// block_q2_K: scales[16], qs[64], d, dmin; 84 B), 5,376 B for two heads.
//
// The host cuts every (question, section) pair into segments of pages. A CTA
// takes one segment and one head; each of its warps takes 16 of the question's
// query rows and works alone. For each row it keeps an online softmax over the
// segment's tokens — the largest scaled logit `m = max(q · k) · scale`, and at
// each temperature `T` the sum `Σ exp(T · (x · scale − m))` — and writes them
// as the segment's partial, `out[seg][head][row][1 + temps]`, the max first; the
// host merges a pair's segments by log-sum-exp.
//
// **The logits are taken on the codes.** A block's value `l` of scale group `g`
// (16 values) is `d (s_g & 15) c_l − dmin (s_g >> 4)`, so
//
//   q · k = Σ_g d (s_g & 15) · Σ_{l∈g} q_l c_l  −  Σ_g dmin (s_g >> 4) · S_g,
//
// `S_g = Σ_{l∈g} q_l`. The codes 0..3 are exact in half precision, so the
// tensor cores take `Σ_{l∈g} q_l c_l` a group a k-step (`mma.m16n8k16`, f32
// accumulation), and each group's product is scaled by its token's
// `d (s_g & 15)`, less `dmin (s_g >> 4) S_g`, in f32 as it is added. Nothing of K
// is rounded but the codes' own quantisation; the query is rounded to half.
//
// **Registers carry the work.** A warp's 16 query rows are its MMA A fragments,
// loaded once. A lane's B fragment bytes for a token are the same for every
// group of one byte column, only the shift differing, so a token costs eight
// 16-bit loads for all 16 groups. A row's 32 logits of a page lie across the
// four lanes of a quad and the four 8-token tiles, so the softmax reads the
// accumulators where they are: two shuffles a reduction, the state in
// registers. Shared memory holds each warp's page scales and row group sums.
// The launch bound holds a thread to 168 registers so that three CTAs share an
// SM: 3.9 ms against 5.2 ms at two (16 questions × 40 rows × 50 sections × 8 K
// tokens on sm_120, `microbench/prov_forward_bench.cu`); at four the spills
// cost more than the occupancy gains. Shared memory is 10.5 KB a warp: a
// question of up to 48 rows is three warps, 32 KB a CTA, and three CTAs fit the
// 100 KB an SM of sm_86, sm_89 and sm_120 alike; at four warps (49 to 64 rows,
// 43 KB) two fit, and the bound costs only registers.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define FQ_PAGE 32        // tokens a K page
#define FQ_DIM 256        // values a block, a head's row
#define FQ_BLOCK 84       // bytes a block
#define FQ_GROUPS 16      // scale groups a block, one k-step each
#define FQ_TEMPS 5        // temperatures
#define FQ_QMAX 128       // query rows a question, at most
#define FQ_WARPS 4        // warps a CTA: 64 query rows
#define FQ_THREADS (FQ_WARPS * 32)

#define FQ_SLICE (FQ_PAGE * FQ_BLOCK)  // one head's bytes of a K page: 2,688
#define FQ_CHUNKS (FQ_SLICE / 16)      // its 16-byte copies

// One warp's shared memory.
struct FqWarp {
    // A token's group `g`: `x` = d · (s & 15) · 2²⁴ (the codes go in as
    // c · 2⁻²⁴), `y` = dmin · (s >> 4) — one 8-byte read for both.
    float2 am[FQ_PAGE][FQ_GROUPS + 1];
    float s[16][FQ_GROUPS];           // the rows' group sums
    // The page being read and the next, copied in ahead of the reading.
    __align__(16) unsigned char page[2][FQ_SLICE];
};

// The warp's copy of one page slice into shared memory, asynchronous: a
// 16-byte piece a lane at a time.
__device__ __forceinline__ void fq_fetch(unsigned char *dst, const unsigned char *src, int lane) {
    for (int c = lane; c < FQ_CHUNKS; c += 32) {
        const unsigned int s = (unsigned int)__cvta_generic_to_shared(dst + c * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src + c * 16));
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void fq_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                       uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two codes as a half2 of `c · 2⁻²⁴`: `pair` holds the two code bytes (first in
// bits 0..7, second in 8..15), each code at bit `sh` of its byte. The half bit
// pattern `c` is exactly the subnormal `c · 2⁻²⁴`, so the bytes are spread one
// to each half and masked — no conversion — and the 2²⁴ is folded into each
// group's scale (`FqWarp::am`).
__device__ __forceinline__ uint32_t fq_codes(uint32_t pair, int sh) {
    const uint32_t spread = __byte_perm(pair >> sh, 0u, 0x7170u);  // byte 0 → 0, byte 1 → 2
    return spread & 0x00030003u;
}

__global__ void __launch_bounds__(FQ_THREADS, 3) prov_fq_kernel(
    const unsigned long long *__restrict__ k_pages,
    const float *__restrict__ queries,      // [row][head][256]
    int row_stride,                         // floats a row: heads × 256
    const int *__restrict__ q_row0,
    const int *__restrict__ q_rows,
    const int *__restrict__ seg_q,
    const int *__restrict__ seg_page0,
    const int *__restrict__ seg_pages,
    const int *__restrict__ seg_tokens,
    int n_heads,
    float scale,
    float *__restrict__ out)                // [seg][head][FQ_QMAX][1 + FQ_TEMPS]
{
    extern __shared__ __align__(16) unsigned char fq_shared[];
    FqWarp *wsh = reinterpret_cast<FqWarp *>(fq_shared);
    const int seg = blockIdx.x;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int q = seg_q[seg];
    const int nq = q_rows[q];
    const int tile0 = (blockIdx.z * (blockDim.x >> 5) + warp) * 16;  // this warp's first row
    if (tile0 >= nq) {
        return;
    }
    FqWarp &ws = wsh[warp];
    const int ra = tile0 + gid, rb = ra + 8;  // this lane's two rows
    const bool live_a = ra < nq, live_b = rb < nq;

    // The rows' A fragments, a group a k-step, and their group sums.
    uint32_t af[FQ_GROUPS][4];
    {
        const float *qa = queries + (size_t)(q_row0[q] + min(ra, nq - 1)) * row_stride + h * FQ_DIM;
        const float *qb = queries + (size_t)(q_row0[q] + min(rb, nq - 1)) * row_stride + h * FQ_DIM;
#pragma unroll
        for (int g = 0; g < FQ_GROUPS; g++) {
            const int k0 = g * 16 + tig * 2;
            const float2 a0 = live_a ? *reinterpret_cast<const float2 *>(qa + k0) : make_float2(0, 0);
            const float2 a2 = live_a ? *reinterpret_cast<const float2 *>(qa + k0 + 8) : make_float2(0, 0);
            const float2 b0 = live_b ? *reinterpret_cast<const float2 *>(qb + k0) : make_float2(0, 0);
            const float2 b2 = live_b ? *reinterpret_cast<const float2 *>(qb + k0 + 8) : make_float2(0, 0);
            const __half2 h0 = __floats2half2_rn(a0.x, a0.y), h1 = __floats2half2_rn(b0.x, b0.y);
            const __half2 h2 = __floats2half2_rn(a2.x, a2.y), h3 = __floats2half2_rn(b2.x, b2.y);
            af[g][0] = *reinterpret_cast<const uint32_t *>(&h0);
            af[g][1] = *reinterpret_cast<const uint32_t *>(&h1);
            af[g][2] = *reinterpret_cast<const uint32_t *>(&h2);
            af[g][3] = *reinterpret_cast<const uint32_t *>(&h3);
            // The group sums of the half values the products take, so the
            // logit is that of the rounded query exactly: summed from the
            // float values instead, the dmin term would not cancel the
            // rounding the code term carries.
            const float2 fa0 = __half22float2(h0), fa2 = __half22float2(h2);
            const float2 fb0 = __half22float2(h1), fb2 = __half22float2(h3);
            float sa = fa0.x + fa0.y + fa2.x + fa2.y, sb = fb0.x + fb0.y + fb2.x + fb2.y;
            sa += __shfl_xor_sync(0xFFFFFFFFu, sa, 1);
            sa += __shfl_xor_sync(0xFFFFFFFFu, sa, 2);
            sb += __shfl_xor_sync(0xFFFFFFFFu, sb, 1);
            sb += __shfl_xor_sync(0xFFFFFFFFu, sb, 2);
            if (tig == 0) {
                ws.s[gid][g] = sa;
                ws.s[gid + 8][g] = sb;
            }
        }
    }

    // The online softmax of rows `ra` (index 0) and `rb` (index 1), the same in
    // every lane of the quad.
    float st_m[2] = {-INFINITY, -INFINITY};
    float st_s[2][FQ_TEMPS];
#pragma unroll
    for (int k = 0; k < FQ_TEMPS; k++) {
        st_s[0][k] = 0.0f;
        st_s[1][k] = 0.0f;
    }

    const int pages = seg_pages[seg];
    const int tokens = seg_tokens[seg];
    // The first page's slice on its way before anything waits on it.
    const unsigned long long *slots = k_pages + seg_page0[seg];
    fq_fetch(ws.page[0], (const unsigned char *)slots[0] + (size_t)h * FQ_SLICE, lane);
    for (int p = 0; p < pages; p++) {
        // The next page's slice copied in while this one is read: a page
        // waits only on its own copy, issued a whole page earlier. It lands in
        // the buffer the previous page was read from, so every lane is past
        // that page first.
        __syncwarp();
        if (p + 1 < pages) {
            fq_fetch(ws.page[(p + 1) & 1], (const unsigned char *)slots[p + 1] + (size_t)h * FQ_SLICE,
                     lane);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        const unsigned char *page = ws.page[p & 1];
        const int cnt = min(FQ_PAGE, tokens - p * FQ_PAGE);
        __syncwarp();  // every lane's copy has landed, and the previous scales are read
        {
            // Lane `t`'s token: its 16 scale bytes and d, dmin as the table.
            const unsigned char *b = page + lane * FQ_BLOCK;
            if (lane < cnt) {
                const float d = __half2float(*reinterpret_cast<const __half *>(b + 80));
                const float dm = __half2float(*reinterpret_cast<const __half *>(b + 82));
#pragma unroll
                for (int w = 0; w < 4; w++) {
                    const uint32_t sw = reinterpret_cast<const uint32_t *>(b)[w];
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const uint32_t s = (sw >> (8 * i)) & 0xFFu;
                        ws.am[lane][w * 4 + i] =
                            make_float2(d * (float)(s & 15u) * 16777216.0f, dm * (float)(s >> 4));
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < FQ_GROUPS; g++) {
                    ws.am[lane][g] = make_float2(0.0f, 0.0f);
                }
            }
        }
        __syncwarp();

        // The product: a group a k-step, the four 8-token tiles within it, each
        // scaled by its tokens' `d (s & 15)`, less their dmin term, as it is
        // added. A token past the page's count reads its zeroed scales.
        float acc[4][4];
#pragma unroll
        for (int ct = 0; ct < 4; ct++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[ct][i] = 0.0f;
            }
        }
        // The lane's code bytes of each tile's token `ct·8 + gid`: byte column
        // `col = n · 2 + w` (half `n`, second 16 `w`) holds the codes of four
        // groups, `g = n·8 + j·2 + w` at shift `2j`; the lane's bytes of it are
        // the two at `tig·2` and the two at `tig·2 + 8`, a 16-bit word each.
        // All are read before the products, which keeps the loads ahead of the
        // tensor cores.
        uint32_t cb[4][4][2];
#pragma unroll
        for (int ct = 0; ct < 4; ct++) {
            const unsigned char *qs = page + (ct * 8 + gid) * FQ_BLOCK + 16 + tig * 2;
#pragma unroll
            for (int col = 0; col < 4; col++) {
                const unsigned char *src = qs + (col >> 1) * 32 + (col & 1) * 16;
                cb[ct][col][0] = *reinterpret_cast<const unsigned short *>(src);
                cb[ct][col][1] = *reinterpret_cast<const unsigned short *>(src + 8);
            }
        }
#pragma unroll
        for (int g = 0; g < FQ_GROUPS; g++) {
            const int col = (g >> 3) * 2 + (g & 1), sh = ((g >> 1) & 3) * 2;
            const float sa = ws.s[gid][g], sb = ws.s[gid + 8][g];
#pragma unroll
            for (int ct = 0; ct < 4; ct++) {
                const int c0 = ct * 8 + tig * 2;  // this lane's two accumulator tokens
                float part[4] = {0.f, 0.f, 0.f, 0.f};
                fq_mma(part, af[g], fq_codes(cb[ct][col][0], sh), fq_codes(cb[ct][col][1], sh));
                const float2 t0 = ws.am[c0][g], t1 = ws.am[c0 + 1][g];
                acc[ct][0] += t0.x * part[0] - t0.y * sa;
                acc[ct][1] += t1.x * part[1] - t1.y * sa;
                acc[ct][2] += t0.x * part[2] - t0.y * sb;
                acc[ct][3] += t1.x * part[3] - t1.y * sb;
            }
        }

        // The softmax, on the accumulators: row `ra` holds acc[ct][0..1], row
        // `rb` acc[ct][2..3], of tokens `ct·8 + tig·2 + {0, 1}`.
#pragma unroll
        for (int half = 0; half < 2; half++) {
            float x[8];
            float lm = -INFINITY;
#pragma unroll
            for (int ct = 0; ct < 4; ct++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int t = ct * 8 + tig * 2 + e;
                    const float v = t < cnt ? acc[ct][half * 2 + e] * scale : -INFINITY;
                    x[ct * 2 + e] = v;
                    lm = fmaxf(lm, v);
                }
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            const float old = st_m[half];
            const float nm = fmaxf(old, lm);
            // One exponential a logit: `e^(T (x − m))` at T = 1, 2, 4, 8, 16 is
            // `e^(x − m)` squared T's power-of-two times over.
            float s[FQ_TEMPS] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float e = __expf(x[i] - nm);
#pragma unroll
                for (int k = 0; k < FQ_TEMPS; k++) {
                    s[k] += e;
                    e *= e;
                }
            }
            float carry = old == -INFINITY ? 0.0f : __expf(old - nm);
#pragma unroll
            for (int k = 0; k < FQ_TEMPS; k++) {
                float v = s[k];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                st_s[half][k] = st_s[half][k] * carry + v;
                carry *= carry;
            }
            st_m[half] = nm;
        }
    }
    if (tig == 0) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int r = half ? rb : ra;
            if (r < nq) {
                float *o = out + (((size_t)seg * n_heads + h) * FQ_QMAX + r) * (1 + FQ_TEMPS);
                o[0] = st_m[half];
#pragma unroll
                for (int k = 0; k < FQ_TEMPS; k++) {
                    o[1 + k] = st_s[half][k];
                }
            }
        }
    }
}

// The launcher (see `api.rs`): 0 on launch, 1 when the shape cannot run, or the
// negated cudaError of the launch.
extern "C" int run_prov_forward_q2k(
    const unsigned long long *k_pages,
    const float *queries,
    int row_stride,
    const int *q_row0,
    const int *q_rows,
    int max_rows,
    const int *seg_q,
    const int *seg_page0,
    const int *seg_pages,
    const int *seg_tokens,
    int n_segs,
    int n_heads,
    float scale,
    float *out,
    void *stream)
{
    if (k_pages == nullptr || queries == nullptr || q_row0 == nullptr || q_rows == nullptr ||
        seg_q == nullptr || seg_page0 == nullptr || seg_pages == nullptr ||
        seg_tokens == nullptr || out == nullptr || n_segs <= 0 || n_heads <= 0 ||
        max_rows <= 0 || max_rows > FQ_QMAX || row_stride < n_heads * FQ_DIM ||
        row_stride % 2 != 0) {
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
    // A warp a 16-row tile of the longest question, at most FQ_WARPS a CTA,
    // each warp its own shared memory.
    const int tiles = (max_rows + 15) / 16;
    const int warps = tiles < FQ_WARPS ? tiles : FQ_WARPS;
    const size_t dyn = (size_t)warps * sizeof(FqWarp);
    cudaError_t err = cudaFuncSetAttribute(prov_fq_kernel,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    if (err != cudaSuccess) {
        return -(int)err;
    }
    const dim3 grid(n_segs, n_heads, (tiles + warps - 1) / warps);
    prov_fq_kernel<<<grid, warps * 32, dyn, s>>>(k_pages, queries, row_stride, q_row0, q_rows,
                                                 seg_q, seg_page0, seg_pages, seg_tokens, n_heads,
                                                 scale, out);
    err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -(int)err;
}
