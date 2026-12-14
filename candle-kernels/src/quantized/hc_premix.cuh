#pragma once
// The hyper-connection pre-mix at decode width, in ONE cooperative launch.
//
//   xn    = grouped_rms(x) ⊙ gain                       x [M, HC, d] → q8a128 [M, HC·d]
//   proj  = xn · downᵀ                                  Q8_KO down [ND, HC·d] → [M, ND]
//   gate  = silu(proj[:, 0..R]) · upᵀ                   Q8_KO up [HC·d, R]  → [M, HC·d]
//   mixed = (1/HC) Σ_s xn[:, s, :] ⊙ sigmoid(gate[:, s, :])                    → [M, d]
//
// At up to 16 rows this is ~4.6 MB of weights against a few KB of activations, so the floor is
// the weights' DRAM time — about 5.5 µs on the 3090 — and the separate chain (norm, down, up,
// mix: four launches, each a grid-wide dependency on the one before) runs ~40 µs. Here the four
// become phases of one grid, joined by counters in global memory rather than kernel boundaries,
// and each block's weights are in flight before it waits on the phase before it.
//
// ROLES. Blocks [0, ND/8) are DOWN blocks: one 8-row tile of `down`, all of K, K split across
// the block's eight warps exactly as the narrow dense entry splits it (`dense_narrow.cuh`).
// Blocks [ND/8, ND/8 + d/64) are UP blocks: 64 columns of the mix, i.e. the rows
// `s·d + c0 .. +64` of `up` for every stream `s`, eight columns a warp.
//
// WEIGHTS go from global memory straight into the registers the MMA reads (`ChunkRegs`): the
// Q8_KO k1024 chunk is lane-major, so a lane's B fragments and row scales are three plain loads
// and no weight byte touches shared memory. Plain LDG.128 rather than cp.async, because GA102
// keeps about half as many cp.async bytes in flight an SM (measured ~7 GB/s an SM against ~12).
// A DOWN block issues its weights at entry, before the wait on the norm. An UP block issues its
// weights after its share of the norm: issued at entry they compete in the DRAM queue with the
// norm's loads and the down weights, which are the critical path, and they are not read until
// `down` is done.
//
// PHASES.
//   1. NORM, on the UP blocks (idle until `down` is done anyway): each stream-row of the M·HC
//      runs on one or more half-blocks of four warps — `gr_norm`'s 128-thread block, the same
//      accumulation order and the same reduction tree (`gr_math::group_sum`), so the same bits.
//      At few rows a row is replicated over up to four half-blocks (`norm_reps`): every replica
//      reduces the whole row, identically, and emits a share of its q8a128 tiles, which splits
//      the serial quantize at the head of the critical path up to four ways. A replica writes `rs`
//      (replica 0) and its tiles to `xn_q8`, then counts itself into NORM_DONE.
//   2. DOWN: each DOWN block waits for NORM_DONE == `norm_target`, then runs its K tiles against
//      the weights already in its registers, the activations a batch ahead of the MMAs. Warp 0
//      folds onto its running sum, the other warps onto −0 into per-tile slots in shared memory,
//      and warp 0 adds the slots in tile order — the narrow entry's chain `((0 + f₀) + f₁) + …`,
//      which is every int8 dense entry's, so `proj` is their bits. It counts itself into
//      DOWN_DONE.
//   3. UP + MIX: each UP block waits for DOWN_DONE == ND/8, quantizes `silu(proj[:, 0..R])`
//      into shared memory (`load_silu_f32_activations`' mapping and arithmetic, so the bytes
//      the fused-SiLU `up` loader makes), runs its chunks — two K tiles a row group, folded in
//      order onto zero, the dense entry's accumulator — and holds the raw gate in registers.
//      It recomputes `xn` for its columns from `x`, `rs` and the gain, loaded before the wait
//      (`gr_math::norm_scale`, the norm's own expression), and collapses the streams
//      (`gr_math::mix_column`).
//   4. EMIT (optional): the q8a128 operand of `mixed` for the block's own projections. A tile
//      is 128 columns, two UP blocks; the second to finish its half quantizes the tile from
//      `mixed` (through L2) with the one tile emitter.
//
// Tokens: the m16n8k32 MMA's two row halves carry tokens g and g+8, so one launch serves up to
// 16 rows; a token past M reads zeros and is never stored.
//
// The counters are zero at entry and returned to zero by the launch (the last block past each
// wait resets it), so back-to-back launches on a stream share one scratch. A cooperative launch
// guarantees every block is resident: the waits would deadlock otherwise.

#include "../simple/gr_hyper_math.cuh"

// The most tokens one launch carries: both halves of the m16 MMA.
#define HC_PREMIX_MAX_ROWS 16
// Warps of every block; the K split of a DOWN block and the eight 8-column groups of an UP block.
#define HC_PREMIX_WARPS 8
// Columns of the mix one UP block owns: eight per warp.
#define HC_PREMIX_UP_COLS (HC_PREMIX_WARPS * 8)
// The most 128-wide K tiles of `up` (the padded gate rank / 128) an UP block holds.
#define HC_PREMIX_MAX_UP_KT 4
// The sync words: four phase counters, then one per 128-column tile of `mixed`.
#define HC_PREMIX_SYNC_NORM_DONE 0
#define HC_PREMIX_SYNC_NORM_SEEN 1
#define HC_PREMIX_SYNC_DOWN_DONE 2
#define HC_PREMIX_SYNC_DOWN_SEEN 3
#define HC_PREMIX_SYNC_TILE0 4
#define HC_PREMIX_MAX_TILES 64
#define HC_PREMIX_SYNC_WORDS (HC_PREMIX_SYNC_TILE0 + HC_PREMIX_MAX_TILES)
// `float4`s a norm thread holds between its reduction and its quantize: `gr_norm`'s NORM_CACHE.
#define HC_PREMIX_NORM_CACHE 5
// The most half-blocks one norm row is spread over.
#define HC_PREMIX_NORM_MAX_REPS 4

struct HcPremixArgs {
    const float* x;          // [M, HC, d], the wide residual
    const float* gain;       // [HC·d], the grouped norm's gain
    const void* down_w;      // Q8_KO k1024 chunks of down [ND, HC·d]
    const void* up_w;        // Q8_KO k1024 chunks of up [HC·d, R]
    float* proj;             // [M, ND] out
    float* mixed;            // [M, d] out
    uint8_t* mixed_q8;       // q8a128 of `mixed`, or null
    uint8_t* xn_q8;          // scratch: q8a128 of xn [M, HC·d]
    float* rs;               // scratch: [M·HC] reciprocal RMS
    unsigned int* sync;      // scratch: HC_PREMIX_SYNC_WORDS, zero at entry and exit
    int m;                   // rows, 1..HC_PREMIX_MAX_ROWS
    int d;                   // stream width, a multiple of 128
    int nd;                  // down rows (gate, inject, padding), a multiple of 32
    int r;                   // gate columns (up's K), a multiple of 128
    int down_blocks;         // nd / 8
    int up_blocks;           // d / HC_PREMIX_UP_COLS
    float eps;
    int sum_norm;            // the operands' Σx convention (`SumScale::as_code`)
};

namespace grouped_tc {
namespace hc_premix {

using chunk_t = block_c_q8_KO_k1024;
constexpr int CB = (int)sizeof(chunk_t);
constexpr int WARPS = HC_PREMIX_WARPS;
constexpr int THREADS = WARPS * 32;
// A slot holds one lane's fold of one K tile: tokens g and g+8, two rows each.
constexpr int SLOT_BYTES = 32 * 16;
static_assert(CB == 1056, "ChunkRegs reads the Q8_KO k1024 chunk's lane-major layout");

// Named barrier over `count` threads — the half-block a norm row runs in.
__device__ __forceinline__ void named_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

// Thread 0 of the block waits until `*word` reaches `target`, then counts the block into `seen`;
// the block that completes `seen` returns both words to zero — every block that will ever wait
// on `word` has passed it. The barrier publishes the wait to the block; the fence on either side
// orders it against the writes before the signal and the reads after.
__device__ __forceinline__ void block_wait(unsigned int* word, unsigned int* seen,
                                           unsigned int target, unsigned int waiters) {
    if (threadIdx.x == 0) {
        volatile unsigned int* w = word;
        while (*w < target) {
        }
        __threadfence();
        if (atomicAdd(seen, 1u) == waiters - 1) {
            *seen = 0u;
            *word = 0u;
        }
    }
    __syncthreads();
}

// Token `tok`'s share of K tile `t` of a q8a128 operand for lane (g, q): the eight A-fragment
// words at `q·4 + 16·j` and the tile's (scale, Σ) — `load_narrow_act`, read through L2 because
// this launch wrote the operand. Zeros past the launch's rows.
__device__ __forceinline__ void load_act_cg(const uint8_t* __restrict__ abytes, int tok, int m,
                                            int k_tiles, int t, int q, uint32_t (&qa)[8],
                                            uint32_t& ds) {
    if (tok < m) {
        const int64_t flat = (int64_t)tok * k_tiles + t;
        const uint8_t* qs = abytes + q8a1024_qs_off(flat) + q * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qa[j] = __ldcg(reinterpret_cast<const unsigned int*>(qs + j * 16));
        }
        ds = __ldcg(reinterpret_cast<const unsigned int*>(abytes + q8a1024_ds_off(flat)));
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qa[j] = 0u;
        }
        ds = 0u;
    }
}

// The head of an UP block's shared memory: the quantized SiLU'd bottleneck, a row of `r` bytes
// per token padded by 16 so the eight tokens of an MMA fragment land on distinct banks, then each
// tile's (scale, Σ).
__host__ __device__ constexpr int up_lo_bytes(int r) {
    return HC_PREMIX_MAX_ROWS * (r + 16) +
           HC_PREMIX_MAX_ROWS * HC_PREMIX_MAX_UP_KT * (int)sizeof(half2);
}

// A lane's four values of one q8a128 tile, quantized and stored at flat tile `tile`.
__device__ __forceinline__ void emit_tile(uint8_t* obytes, int tile, int lane, float4 v,
                                       int sum_norm) {
    emit_q8a128_tile(obytes, tile, lane, v.x, v.y, v.z, v.w, sum_norm);
}

// SiLU of a lane's four values of one q8a128 tile, quantized: `load_silu_f32_activations`'
// arithmetic, into the tile's row of the block's shared operand.
__device__ __forceinline__ void silu_tile(float4 v, int sum_norm, int lane, uint8_t* qrow,
                                       half2* ds) {
    const Q8a128Lane tq = quantize_q8a128_tile(
        fast_exp::silu<float>(v.x), fast_exp::silu<float>(v.y), fast_exp::silu<float>(v.z),
        fast_exp::silu<float>(v.w), sum_norm);
    *reinterpret_cast<char4*>(qrow + lane * 4) = tq.q;
    if (lane == 0) *ds = tq.ds;
}

// One K tile's exact int32 dot product for tokens g (C[0], C[1]) and g+8 (C[2], C[3]): the
// narrow entry's four k32 sub-MMAs in its two accumulators, with the second row half live.
__device__ __forceinline__ void tile_dot(const uint32_t (&lo)[8], const uint32_t (&hi)[8],
                                         const uint32_t (&b_frags)[4][2], int32_t (&C)[4]) {
    int32_t C1[4] = {0, 0, 0, 0};
    C[0] = C[1] = C[2] = C[3] = 0;
    #pragma unroll
    for (int sub = 0; sub < 4; sub += 2) {
        const uint32_t a0f[4] = {lo[2 * sub], hi[2 * sub], lo[2 * sub + 1], hi[2 * sub + 1]};
        const uint32_t a1f[4] = {lo[2 * sub + 2], hi[2 * sub + 2], lo[2 * sub + 3],
                                 hi[2 * sub + 3]};
        fused_attn::mma_int8_m16n8k32(C, a0f, b_frags[sub], C);
        fused_attn::mma_int8_m16n8k32(C1, a1f, b_frags[sub + 1], C1);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) C[i] += C1[i];
}

// A warp's batch of up to STAGE chunks, loaded straight into the registers the MMA reads.
//
// The Q8_KO k1024 chunk is lane-major: lane L's B fragments are the 16 bytes at L·16 (every
// sub's b_frag[0]) and at 512 + L·16 (every sub's b_frag[1]), and its rows' (scale, min) are
// the 8 bytes at 1024 + rl·4 — the reads `dequant_all_subs_int8` and `blk->dm[rl]` make from a
// shared-memory copy. So the weights need no shared memory: three loads a chunk a lane, the
// fragments are the loaded words, and nothing waits on a copy landing.
//
// Plain loads, not cp.async: on GA102 an SM keeps far fewer cp.async bytes in flight than LDG
// bytes, so a block streaming a 67 KB share with cp.async lands it in ~9 µs against ~5.5 µs
// for the same bytes as LDG.128 — about 7 GB/s an SM against 12, half the DRAM's bandwidth
// against nearly all of it. `issue` puts the batch in flight and returns; the warp stalls only
// at a fragment's first use.
constexpr int STAGE = 8;

struct ChunkRegs {
    uint4 f0[STAGE];
    uint4 f1[STAGE];
    uint2 dm[STAGE];

    __device__ __forceinline__ void issue(const chunk_t* const (&src)[STAGE], int n, int lane,
                                          int rl) {
        #pragma unroll
        for (int i = 0; i < STAGE; ++i) {
            if (i < n) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(src[i]);
                f0[i] = __ldg(reinterpret_cast<const uint4*>(p + lane * 16));
                f1[i] = __ldg(reinterpret_cast<const uint4*>(p + 512 + lane * 16));
                dm[i] = __ldg(reinterpret_cast<const uint2*>(p + 1024 + rl * 4));
            }
        }
    }

    // Chunk i's (scale, min) for rows rl, rl+1 and its B fragments: the values
    // `dequant_all_subs_int8` and `blk->dm[rl]` read from a shared-memory copy.
    __device__ __forceinline__ void frags(int i, float2& d0, float2& d1,
                                          uint32_t (&b)[4][2]) const {
        d0 = __half22float2(*reinterpret_cast<const half2*>(&dm[i].x));
        d1 = __half22float2(*reinterpret_cast<const half2*>(&dm[i].y));
        b[0][0] = f0[i].x;
        b[1][0] = f0[i].y;
        b[2][0] = f0[i].z;
        b[3][0] = f0[i].w;
        b[0][1] = f1[i].x;
        b[1][1] = f1[i].y;
        b[2][1] = f1[i].z;
        b[3][1] = f1[i].w;
    }
};

// ── phase 1: one stream-row of the grouped norm, on 128 threads ───────────────────────────────
// `gr_norm_body<true>` for block `row`: the same per-thread accumulation over `float4`s
// `t, t+128, …`, the same tree, the same scale, and the same tile emit — so `rs` and the q8
// bytes are `gr_norm_q8`'s.
//
// A row can run on `reps` half-blocks at once, replica `rep` emitting the float4 groups
// k ≡ rep (mod reps) of each thread. Each replica reduces the whole row — the same loads in the
// same order, so the same `rs` — and the emit, four dependent quantizes a thread when one
// half-block carries the row, is split between them. Every replica counts itself into
// NORM_DONE, so the norm is done at `norm_rows(a) · reps` (`norm_target`).
template <int HC>
__device__ __forceinline__ int norm_rows(const HcPremixArgs& a) {
    return a.m * HC;
}

// The half-blocks a row runs on: as many as the UP blocks' halves give it, up to one per float4
// group a thread holds.
template <int HC>
__device__ __forceinline__ int norm_reps(const HcPremixArgs& a) {
    const int groups = min(HC_PREMIX_NORM_MAX_REPS, (a.d / 4 + 127) / 128);
    return max(1, min(groups, 2 * a.up_blocks / norm_rows<HC>(a)));
}

// NORM_DONE's count once every replica of every row is in.
template <int HC>
__device__ __forceinline__ unsigned norm_target(const HcPremixArgs& a) {
    return (unsigned)(norm_rows<HC>(a) * norm_reps<HC>(a));
}

template <int HC>
__device__ __forceinline__ void norm_row(const HcPremixArgs& a, int row, int rep, int reps, int t,
                                         int bar, float* red) {
    const int d = a.d;
    const int tok = row / HC;
    const int s = row - tok * HC;
    const long long base = ((long long)tok * HC + s) * d;
    const float4* x4 = reinterpret_cast<const float4*>(a.x + base);
    const float4* g4 = reinterpret_cast<const float4*>(a.gain + (long long)s * d);
    const int vec = d >> 2;
    // The gain is requested with `x`: issued after the reduction it would queue behind the
    // launch's weight stream and hold the row for the length of it.
    float4 held[HC_PREMIX_NORM_CACHE];
    float4 gain[HC_PREMIX_NORM_CACHE];
    #pragma unroll
    for (int k = 0; k < HC_PREMIX_NORM_CACHE; ++k) {
        const int i = t + k * 128;
        held[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        gain[k] = held[k];
        if (i < vec) {
            held[k] = __ldg(&x4[i]);
            if (k % reps == rep) gain[k] = __ldg(&g4[i]);
        }
    }
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < HC_PREMIX_NORM_CACHE; ++k) {
        if (t + k * 128 < vec) gr_math::accumulate_sumsq(acc, held[k]);
    }
    for (int i = t + HC_PREMIX_NORM_CACHE * 128; i < vec; i += 128) {
        gr_math::accumulate_sumsq(acc, __ldg(&x4[i]));
    }
    const float total = gr_math::group_sum<4>(acc, red, t, [bar] { named_sync(bar, 128); });
    const float rs = gr_math::norm_rsqrt(total, d, a.eps);
    if (t == 0 && rep == 0) a.rs[row] = rs;

    const int stream_tile0 = (int)(base >> 7);
    const int lane = t & 31;
    #pragma unroll
    for (int k = 0; k < HC_PREMIX_NORM_CACHE; ++k) {
        const int i = t + k * 128;
        if (i < vec && k % reps == rep) {
            emit_tile(a.xn_q8, stream_tile0 + (i >> 5), lane,
                      gr_math::norm_scale4(held[k], rs, gain[k]), a.sum_norm);
        }
    }
    for (int k = HC_PREMIX_NORM_CACHE; t + k * 128 < vec; ++k) {
        const int i = t + k * 128;
        if (k % reps == rep) {
            emit_tile(a.xn_q8, stream_tile0 + (i >> 5), lane,
                      gr_math::norm_scale4(__ldg(&x4[i]), rs, __ldg(&g4[i])), a.sum_norm);
        }
    }
    // Every thread's tiles and `rs` are visible device-wide before the row is counted, and the
    // half's `red` is free for its next row.
    __threadfence();
    named_sync(bar, 128);
    if (t == 0) atomicAdd(&a.sync[HC_PREMIX_SYNC_NORM_DONE], 1u);
}

// ── phase 2: a DOWN block ──────────────────────────────────────────────────────────────────────
template <int HC, bool HI>
__device__ __forceinline__ void down_block(const HcPremixArgs& a, uint8_t* smem) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int rl = q * 2;
    const int k_tiles = HC * a.d / 128;
    const int per = (k_tiles + WARPS - 1) / WARPS;
    const int k_lo = min(k_tiles, warp * per);
    const int k_hi = min(k_tiles, k_lo + per);
    const int mine = k_hi - k_lo;
    const int row_base = (int)blockIdx.x * 8;
    const chunk_t* __restrict__ weights = reinterpret_cast<const chunk_t*>(a.down_w);

    // The warp's chunks: chunk i is row tile `row_base` at K tile k_lo + i. The first batch is in
    // flight before the wait on the norm, so the weights stream while the norm runs; a geometry
    // past STAGE tiles a warp loads the rest a batch at a time below.
    auto issue = [&](ChunkRegs& w, int b) {
        const chunk_t* src[STAGE];
        #pragma unroll
        for (int i = 0; i < STAGE; ++i) {
            src[i] = weights + (int64_t)(k_lo + b + i) * (a.nd / 8) + row_base / 8;
        }
        w.issue(src, min(mine - b, STAGE), lane, rl);
    };
    ChunkRegs w;
    issue(w, 0);

    block_wait(&a.sync[HC_PREMIX_SYNC_NORM_DONE], &a.sync[HC_PREMIX_SYNC_NORM_SEEN],
               norm_target<HC>(a), (unsigned)a.down_blocks);

    // The activations run ACT_AHEAD tiles ahead of the MMAs — the whole batch below nine rows, so
    // it pays one L2 round trip rather than one a tile; half of it past eight, where tokens g+8
    // double each tile's fragments and the whole batch would not fit beside the weights. Below
    // nine rows the g+8 fragments are zero and are never loaded.
    constexpr int ACT_AHEAD = HI ? STAGE / 2 : STAGE;
    const uint8_t* abytes = a.xn_q8;
    const float sum_a = a.sum_norm ? 127.f : 0.f;
    const float sum_b = a.sum_norm ? 0.f : 1.f;
    const uint32_t none[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float run[4] = {0.f, 0.f, 0.f, 0.f};

    for (int b = 0; b < mine; b += STAGE) {
        const int n = min(mine - b, STAGE);
        if (b > 0) issue(w, b);
        uint32_t qlo[STAGE][8], dlo[STAGE];
        uint32_t qhi[HI ? STAGE : 1][8], dhi[HI ? STAGE : 1];
        auto load = [&](int i) {
            if (i < n) {
                load_act_cg(abytes, g, a.m, k_tiles, k_lo + b + i, q, qlo[i], dlo[i]);
                if constexpr (HI) {
                    load_act_cg(abytes, g + 8, a.m, k_tiles, k_lo + b + i, q, qhi[i], dhi[i]);
                }
            }
        };
        #pragma unroll
        for (int i = 0; i < ACT_AHEAD; ++i) load(i);
        #pragma unroll
        for (int i = 0; i < STAGE; ++i) {
            if (i + ACT_AHEAD < STAGE) load(i + ACT_AHEAD);
            if (i < n) {
                const int ti = b + i;
                float2 d0, d1;
                uint32_t b_frags[4][2];
                w.frags(i, d0, d1, b_frags);
                int32_t C[4];
                float2 ahi = make_float2(0.f, 0.f);
                if constexpr (HI) {
                    tile_dot(qlo[i], qhi[i], b_frags, C);
                    ahi = __half22float2(*reinterpret_cast<const half2*>(&dhi[i]));
                } else {
                    tile_dot(qlo[i], none, b_frags, C);
                }
                const float2 alo = __half22float2(*reinterpret_cast<const half2*>(&dlo[i]));
                float f[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) f[k] = warp == 0 ? run[k] : -0.f;
                ko_affine_fold(f, C, d0, d1, alo, ahi, sum_a, sum_b);
                if (warp == 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) run[k] = f[k];
                } else {
                    *reinterpret_cast<float4*>(smem + (k_lo + ti) * SLOT_BYTES + lane * 16) =
                        make_float4(f[0], f[1], f[2], f[3]);
                }
            }
        }
    }

    __syncthreads();   // every slotted fold is visible to warp 0
    if (warp == 0) {
        // The tiles past warp 0's range, in tile order, eight loads ahead of their adds.
        constexpr int BATCH = 8;
        int t = per;
        for (; t + BATCH <= k_tiles; t += BATCH) {
            float4 v[BATCH];
            #pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                v[j] = *reinterpret_cast<const float4*>(smem + (t + j) * SLOT_BYTES + lane * 16);
            }
            #pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                run[0] += v[j].x;
                run[1] += v[j].y;
                run[2] += v[j].z;
                run[3] += v[j].w;
            }
        }
        for (; t < k_tiles; ++t) {
            const float4 v = *reinterpret_cast<const float4*>(smem + t * SLOT_BYTES + lane * 16);
            run[0] += v.x;
            run[1] += v.y;
            run[2] += v.z;
            run[3] += v.w;
        }
        store_tile_output<float>(a.proj, run, a.nd, row_base, 0, a.m, lane);
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(&a.sync[HC_PREMIX_SYNC_DOWN_DONE], 1u);
    }
}

// ── phases 1, 3, 4: an UP block ────────────────────────────────────────────────────────────────
template <int HC>
__device__ __forceinline__ void up_block(const HcPremixArgs& a, uint8_t* smem) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int rl = q * 2;
    const int d = a.d;
    const int hd = HC * d;
    const int kt_up = a.r / 128;
    const int ub = (int)blockIdx.x - a.down_blocks;
    const int c0 = ub * HC_PREMIX_UP_COLS;
    const int wcol = c0 + warp * 8;   // this warp's 8 columns of every stream
    const chunk_t* __restrict__ weights = reinterpret_cast<const chunk_t*>(a.up_w);
    const int chunks = HC * kt_up;
    // The SiLU'd bottleneck, quantized: a row of `r` bytes per token, padded by 16 so the eight
    // tokens of an MMA fragment land on distinct banks; then each tile's (scale, Σ).
    const int lo_stride = a.r + 16;
    uint8_t* lo = smem;
    half2* lo_ds = reinterpret_cast<half2*>(lo + HC_PREMIX_MAX_ROWS * lo_stride);

    // The warp's chunks in the order they are consumed, K tile major: chunk kt·HC + s is the
    // warp's eight rows of stream s at K tile kt. The first batch streams while the norm and
    // `down` run; a rank past STAGE/HC K tiles loads the rest a batch at a time below.
    static_assert(STAGE % HC == 0, "a batch holds whole K tiles");
    auto issue = [&](ChunkRegs& w, int b) {
        const chunk_t* src[STAGE];
        #pragma unroll
        for (int i = 0; i < STAGE; ++i) {
            const int kt = (b + i) / HC;
            const int s = (b + i) - kt * HC;
            src[i] = weights + (int64_t)kt * (hd / 8) + (s * d + wcol) / 8;
        }
        w.issue(src, min(chunks - b, STAGE), lane, rl);
    };
    // Phase 1: this block's (row, replica) units of the norm, one per half-block, before its
    // weights go out: the up weights are not read until `down` is done, and held back they leave
    // the DRAM queue to the norm's loads and the down weights, which the critical path waits on.
    __shared__ float red[2][4];
    {
        const int half = warp >> 2;
        const int reps = norm_reps<HC>(a);
        const int units = norm_rows<HC>(a) * reps;
        for (int u = ub * 2 + half; u < units; u += 2 * a.up_blocks) {
            norm_row<HC>(a, u / reps, u % reps, reps, (int)threadIdx.x & 127, 1 + half,
                         red[half]);
        }
    }
    ChunkRegs w;
    issue(w, 0);

    // The mix's inputs that do not depend on `down`, loaded while it runs: x and the gain at this
    // lane's two columns, for its two tokens.
    const int col = wcol + rl;
    const int tok0 = g;
    const int tok1 = g + 8;
    float2 xv[2][HC];
    float2 gv[HC];
    #pragma unroll
    for (int s = 0; s < HC; ++s) {
        gv[s] = __ldg(reinterpret_cast<const float2*>(a.gain + (long long)s * d + col));
        xv[0][s] = tok0 < a.m ? __ldg(reinterpret_cast<const float2*>(
                                    a.x + ((long long)tok0 * HC + s) * d + col))
                              : make_float2(0.f, 0.f);
        xv[1][s] = tok1 < a.m ? __ldg(reinterpret_cast<const float2*>(
                                    a.x + ((long long)tok1 * HC + s) * d + col))
                              : make_float2(0.f, 0.f);
    }

    block_wait(&a.sync[HC_PREMIX_SYNC_DOWN_DONE], &a.sync[HC_PREMIX_SYNC_DOWN_SEEN],
               (unsigned)a.down_blocks, (unsigned)a.up_blocks);

    // Phase 3a: silu(proj[:, 0..r]) quantized into shared memory, a warp per (token, K tile).
    // The reciprocal RMS the collapse needs is requested first, so its round trip runs under
    // the quantize's.
    float rsv[2][HC];
    #pragma unroll
    for (int s = 0; s < HC; ++s) {
        rsv[0][s] = tok0 < a.m ? __ldcg(&a.rs[tok0 * HC + s]) : 0.f;
        rsv[1][s] = tok1 < a.m ? __ldcg(&a.rs[tok1 * HC + s]) : 0.f;
    }
    // Every (token, tile) of the warp is requested before the first is quantized: one L2 round
    // trip, not one a tile.
    {
        const int pairs = a.m * kt_up;
        constexpr int PER_WARP = HC_PREMIX_MAX_ROWS * HC_PREMIX_MAX_UP_KT / WARPS;
        float4 v[PER_WARP];
        #pragma unroll
        for (int k = 0; k < PER_WARP; ++k) {
            const int idx = warp + k * WARPS;
            if (idx < pairs) {
                const int tok = idx / kt_up;
                const int j = idx - tok * kt_up;
                v[k] = __ldcg(reinterpret_cast<const float4*>(
                    a.proj + (long long)tok * a.nd + j * 128 + lane * 4));
            }
        }
        #pragma unroll
        for (int k = 0; k < PER_WARP; ++k) {
            const int idx = warp + k * WARPS;
            if (idx < pairs) {
                const int tok = idx / kt_up;
                const int j = idx - tok * kt_up;
                silu_tile(v[k], a.sum_norm, lane, lo + tok * lo_stride + j * 128,
                          &lo_ds[tok * HC_PREMIX_MAX_UP_KT + j]);
            }
        }
    }
    __syncthreads();

    // Phase 3b: the raw gate for this lane's two columns of every stream, two tokens.
    const float sum_a = a.sum_norm ? 127.f : 0.f;
    const float sum_b = a.sum_norm ? 0.f : 1.f;
    float gate[HC][4];
    #pragma unroll
    for (int s = 0; s < HC; ++s) {
        gate[s][0] = gate[s][1] = gate[s][2] = gate[s][3] = 0.f;
    }
    for (int b = 0; b < chunks; b += STAGE) {
        const int n = min(chunks - b, STAGE);
        if (b > 0) issue(w, b);
        uint32_t qlo[8], qhi[8];
        float2 alo, ahi;
        #pragma unroll
        for (int i = 0; i < STAGE; ++i) {
            if (i < n) {
                if (i % HC == 0) {
                    // A new K tile: its activation fragments for both tokens.
                    const int kt = (b + i) / HC;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        qlo[j] = tok0 < a.m ? *reinterpret_cast<const uint32_t*>(
                                                  lo + tok0 * lo_stride + kt * 128 + q * 4 + j * 16)
                                            : 0u;
                        qhi[j] = tok1 < a.m ? *reinterpret_cast<const uint32_t*>(
                                                  lo + tok1 * lo_stride + kt * 128 + q * 4 + j * 16)
                                            : 0u;
                    }
                    const half2 h0 = tok0 < a.m ? lo_ds[tok0 * HC_PREMIX_MAX_UP_KT + kt]
                                                : make_half2(__float2half(0.f), __float2half(0.f));
                    const half2 h1 = tok1 < a.m ? lo_ds[tok1 * HC_PREMIX_MAX_UP_KT + kt]
                                                : make_half2(__float2half(0.f), __float2half(0.f));
                    alo = __half22float2(h0);
                    ahi = __half22float2(h1);
                }
                float2 d0, d1;
                uint32_t b_frags[4][2];
                w.frags(i, d0, d1, b_frags);
                int32_t C[4];
                tile_dot(qlo, qhi, b_frags, C);
                ko_affine_fold(gate[i % HC], C, d0, d1, alo, ahi, sum_a, sum_b);
            }
        }
    }

    // Phase 3c: the collapse, from xn recomputed with the norm's own expression.
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int tok = h == 0 ? tok0 : tok1;
        if (tok < a.m) {
            float xn0[HC], xn1[HC], g0[HC], g1[HC];
            #pragma unroll
            for (int s = 0; s < HC; ++s) {
                xn0[s] = gr_math::norm_scale(xv[h][s].x, rsv[h][s], gv[s].x);
                xn1[s] = gr_math::norm_scale(xv[h][s].y, rsv[h][s], gv[s].y);
                g0[s] = gate[s][2 * h];
                g1[s] = gate[s][2 * h + 1];
            }
            *reinterpret_cast<float2*>(a.mixed + (long long)tok * d + col) =
                make_float2(gr_math::mix_column<HC>(xn0, g0), gr_math::mix_column<HC>(xn1, g1));
        }
    }

    // Phase 4: the second block of a 128-column tile to finish emits its q8a128.
    if (a.mixed_q8 != nullptr) {
        __shared__ int emit;
        __threadfence();
        __syncthreads();
        const int tile = c0 >> 7;
        if (threadIdx.x == 0) {
            unsigned int* ctr = &a.sync[HC_PREMIX_SYNC_TILE0 + tile];
            const unsigned int old = atomicAdd(ctr, 1u);
            emit = old == (unsigned)(128 / HC_PREMIX_UP_COLS) - 1u;
            if (emit) *ctr = 0u;
        }
        __syncthreads();
        if (emit) {
            __threadfence();
            // Both of a warp's rows are requested before either is quantized.
            constexpr int PER_WARP = HC_PREMIX_MAX_ROWS / WARPS;
            float4 v[PER_WARP];
            #pragma unroll
            for (int k = 0; k < PER_WARP; ++k) {
                const int tok = warp + k * WARPS;
                if (tok < a.m) {
                    v[k] = __ldcg(reinterpret_cast<const float4*>(
                        a.mixed + (long long)tok * d + tile * 128 + lane * 4));
                }
            }
            #pragma unroll
            for (int k = 0; k < PER_WARP; ++k) {
                const int tok = warp + k * WARPS;
                if (tok < a.m) {
                    emit_tile(a.mixed_q8, tok * (d >> 7) + tile, lane, v[k], a.sum_norm);
                }
            }
        }
    }
}

template <int HC>
__device__ __forceinline__ void premix(const HcPremixArgs& a) {
    extern __shared__ __align__(16) uint8_t hc_premix_smem[];
    if ((int)blockIdx.x < a.down_blocks) {
        if (a.m > 8) {
            down_block<HC, true>(a, hc_premix_smem);
        } else {
            down_block<HC, false>(a, hc_premix_smem);
        }
    } else {
        up_block<HC>(a, hc_premix_smem);
    }
}

// Dynamic shared memory of the launch: the larger role's.
// A DOWN block's: one fold slot per K tile.
__host__ __device__ constexpr int down_smem_bytes(int hc, int d) {
    return (hc * d / 128) * SLOT_BYTES;
}
// An UP block's: the quantized SiLU'd bottleneck of every row and its tiles' (scale, Σ).
__host__ __device__ constexpr int up_smem_bytes(int r) {
    return up_lo_bytes(r);
}

} // namespace hc_premix
} // namespace grouped_tc
