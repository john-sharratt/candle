// =============================================================================
// prov_sig_layer — one signed layer's part of every token's version-2
// provenance signature (docs/provenance_signature_v2.md §2–§3,
// docs/provenance_selection_v2.md §9.1)
// =============================================================================
//
// A JOB is one block (CHUNK_SIZE tokens) of one signed layer. Its Q lives in
// the block's R16 K chunks, one chunk per (KV head, palette band):
//   Q[token][d] = q_ptrs[job * n_bands + head * n_palette + band]
//                 + d * 128 + 64 + token * 2           (f16, d < sub)
// and kernel dim d of band `band` is head dim `band * sub + d`.
//
// For every token of the job the kernel writes every byte of its LAYER PART,
// PART_BYTES:
//   [0, 64)   signs: head h's place p at byte 32h + p/8, bit p%8, set ⇔ q ≥ 0
//             (places past head_dim clear)
//   [64, 80)  levels: group g at byte g/8, bit g%8
//   [80, 88)  each head's RMS, f32 little-endian
// A place is where the model's order puts a dim: `place_of[table][dim]`, the
// job's table named by `job_table[job]`.
//
// Level groups over places (GroupLayout): places [0, 2P) are P rotary pairs,
// place p in group p % P; [2P, 2P + S) are singles; the rest fours.
//
// **Deterministic, bit for bit with the CPU reference** (`sig_v2::capture`):
//  - a group is large when  Σ_g fixed(|q|) · head_dim · 4
//                         ≥ tau_q · Σ_layer fixed(|q|) · size(g),
//    fixed(x) = rint(|x| · 4096) — integer sums, exact in any order;
//  - a head's sum of squares is summed per band in dim order and the bands
//    added in order, with no fused multiply-add.
//
// GRID: n_jobs CTAs.  BLOCK: (CHUNK_SIZE, n_kv_head * n_palette) — a warp per
// (head, band), a lane per token. Supports n_kv_head 2, n_palette 4,
// sub ≤ 64, head_dim ≤ 256.
// =============================================================================

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "blocks.cuh"

#define PSV_PART_BYTES 88
#define PSV_GROUPS 128
#define PSV_HEADS 2
#define PSV_BANDS 4
#define PSV_MAX_HEAD_DIM 256

__device__ __forceinline__ int psv_group_of(int p, int pairs, int singles) {
    if (p < 2 * pairs) {
        return p % pairs;
    }
    if (p < 2 * pairs + singles) {
        return pairs + (p - 2 * pairs);
    }
    return pairs + singles + (p - 2 * pairs - singles) / 4;
}

__device__ __forceinline__ unsigned long long psv_fixed(float x) {
    return (unsigned long long)rintf(__fmul_rn(fabsf(x), 4096.0f));
}

__global__ void prov_sig_layer_kernel(
    const int64_t* __restrict__ q_ptrs,
    const uint16_t* __restrict__ place_of,
    const uint8_t* __restrict__ job_table,
    uint8_t* __restrict__ out,
    int head_dim,
    int sub,
    int pairs,
    int singles,
    int tau_q
) {
    const int job = blockIdx.x;
    const int token = threadIdx.x;            // lane
    const int band_ix = threadIdx.y;          // head * PSV_BANDS + band
    const int head = band_ix / PSV_BANDS;
    const int band = band_ix % PSV_BANDS;
    const int tid = band_ix * CHUNK_SIZE + token;

    // Sign words: [head][word][token], word w holds places 32w .. 32w+31.
    __shared__ unsigned int sh_sign[PSV_HEADS][PSV_MAX_HEAD_DIM / 32][CHUNK_SIZE];
    __shared__ unsigned long long sh_group[PSV_GROUPS][CHUNK_SIZE];
    __shared__ unsigned long long sh_layer[CHUNK_SIZE];
    __shared__ float sh_sq[PSV_HEADS][PSV_BANDS][CHUNK_SIZE];

    const int nthreads = blockDim.x * blockDim.y;
    for (int i = tid; i < PSV_HEADS * (PSV_MAX_HEAD_DIM / 32) * CHUNK_SIZE; i += nthreads) {
        (&sh_sign[0][0][0])[i] = 0u;
    }
    for (int i = tid; i < PSV_GROUPS * CHUNK_SIZE; i += nthreads) {
        (&sh_group[0][0])[i] = 0ull;
    }
    for (int i = tid; i < CHUNK_SIZE; i += nthreads) {
        sh_layer[i] = 0ull;
    }
    __syncthreads();

    const int64_t base = q_ptrs[(int64_t)job * blockDim.y + band_ix];
    const uint16_t* places = place_of + (size_t)job_table[job] * head_dim;
    float sq = 0.0f;
    unsigned long long layer = 0ull;
    for (int d = 0; d < sub; d++) {
        const __half hq = *(const __half*)(base + (int64_t)d * 128 + 64 + (int64_t)token * 2);
        const float q = __half2float(hq);
        sq = __fadd_rn(sq, __fmul_rn(q, q));
        const unsigned long long f = psv_fixed(q);
        layer += f;
        const int p = places[band * sub + d];
        atomicAdd(&sh_group[psv_group_of(p, pairs, singles)][token], f);
        if (q >= 0.0f) {
            atomicOr(&sh_sign[head][p >> 5][token], 1u << (p & 31));
        }
    }
    sh_sq[head][band][token] = sq;
    atomicAdd(&sh_layer[token], layer);
    __syncthreads();

    uint8_t* part_base = out + (size_t)job * CHUNK_SIZE * PSV_PART_BYTES;

    // Signs: 64 bytes a token, head h's at byte 32h whatever the head's width
    // — a head of fewer than 256 dims leaves its places past head_dim clear,
    // so every byte of the part is written.
    const int sign_words = PSV_MAX_HEAD_DIM / 32;
    for (int i = tid; i < CHUNK_SIZE * PSV_HEADS * sign_words; i += nthreads) {
        const int t = i / (PSV_HEADS * sign_words);
        const int hw = i % (PSV_HEADS * sign_words);
        const int h = hw / sign_words;
        const int w = hw % sign_words;
        const unsigned int bits = sh_sign[h][w][t];
        uint8_t* dst =
            part_base + (size_t)t * PSV_PART_BYTES + h * (PSV_MAX_HEAD_DIM / 8) + w * 4;
        dst[0] = (uint8_t)(bits & 0xFF);
        dst[1] = (uint8_t)((bits >> 8) & 0xFF);
        dst[2] = (uint8_t)((bits >> 16) & 0xFF);
        dst[3] = (uint8_t)(bits >> 24);
    }

    // Levels: a byte (eight groups) per thread.
    for (int i = tid; i < CHUNK_SIZE * (PSV_GROUPS / 8); i += nthreads) {
        const int t = i / (PSV_GROUPS / 8);
        const int byte = i % (PSV_GROUPS / 8);
        const unsigned long long ls = sh_layer[t];
        uint8_t bits = 0;
        for (int k = 0; k < 8; k++) {
            const int g = byte * 8 + k;
            const unsigned long long size =
                g < pairs ? 2ull : (g < pairs + singles ? 1ull : 4ull);
            if (sh_group[g][t] * (unsigned long long)head_dim * 4ull >=
                (unsigned long long)tau_q * ls * size) {
                bits |= (uint8_t)(1u << k);
            }
        }
        part_base[(size_t)t * PSV_PART_BYTES + 64 + byte] = bits;
    }

    // Each head's RMS: its bands summed in order.
    for (int i = tid; i < CHUNK_SIZE * PSV_HEADS; i += nthreads) {
        const int t = i / PSV_HEADS;
        const int h = i % PSV_HEADS;
        float total = 0.0f;
        for (int b = 0; b < PSV_BANDS; b++) {
            total = __fadd_rn(total, sh_sq[h][b][t]);
        }
        const float rms = __fsqrt_rn(__fdiv_rn(total, (float)head_dim));
        unsigned int u = __float_as_uint(rms);
        uint8_t* dst = part_base + (size_t)t * PSV_PART_BYTES + 80 + 4 * h;
        dst[0] = (uint8_t)(u & 0xFF);
        dst[1] = (uint8_t)((u >> 8) & 0xFF);
        dst[2] = (uint8_t)((u >> 16) & 0xFF);
        dst[3] = (uint8_t)(u >> 24);
    }
}

// Returns 0 on launch, 1 when the geometry is not one the kernel holds (the
// caller must not read `out` then).
extern "C" int run_prov_sig_layer(
    const int64_t* q_ptrs,
    const uint16_t* place_of,
    const uint8_t* job_table,
    void* out,
    int n_jobs,
    int n_kv_head,
    int n_palette,
    int head_dim,
    int pairs,
    int singles,
    int tau_q,
    cudaStream_t stream
) {
    if (n_jobs <= 0 || n_kv_head != PSV_HEADS || n_palette != PSV_BANDS ||
        head_dim <= 0 || head_dim > PSV_MAX_HEAD_DIM || head_dim % (32 * PSV_BANDS) != 0 ||
        pairs <= 0 || singles < 0 || tau_q <= 0) {
        return 1;
    }
    const int sub = head_dim / n_palette;
    dim3 block(CHUNK_SIZE, n_kv_head * n_palette);
    prov_sig_layer_kernel<<<n_jobs, block, 0, stream>>>(
        q_ptrs, place_of, job_table, (uint8_t*)out, head_dim, sub, pairs, singles, tau_q);
    return 0;
}
