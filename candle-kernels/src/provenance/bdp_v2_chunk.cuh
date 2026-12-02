// The version-2 scan's shared machinery (docs/provenance_selection_v2.md
// §9.3): a CTA chunk's staging and case ranking, the gallery operand's
// expansion, the probe operand's fragment image. Every v2 accumulate kernel —
// the shape readings (`bdp_v2.cu`) and the per-head ones (`bdp_v2_heads.cu`)
// — runs the same chunk through these, and differs only in its epilogue.
//
// A gallery token's page holds, per launch group (signed layer), at
// `page_ptr[page * n_groups + g]`: its 32 slots' signs (64 bytes each: head
// 0's 32, head 1's 32), then their level bits (16 bytes each) at +32·64. Its
// header strip (16 bytes a slot: e_G, then e_{l,h}) is at `page_head[page]`.
#pragma once

#include <climits>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
#define BDP2_DEVICE_OK 1
#else
#define BDP2_DEVICE_OK 0
#endif

#define V2_TC 128               // gallery tokens a CTA chunk
#define V2_CHUNK_ENTRIES 4      // pages a chunk spans
#define V2_QT 32                // probe tokens a tile
#define V2_K 512                // a layer's dims: two heads of 256
#define V2_KSTEPS 16            // V2_K / 32
#define V2_HEAD_KSTEPS 8        // a head's K-steps
#define V2_PAGE_TOKENS 32
#define V2_SIGN_BYTES 64        // a token's signs at one layer
#define V2_LEVEL_BYTES 16       // a token's level bits at one layer
#define V2_HEAD_BYTES 16        // a token's header
// Row strides of the staged chunk, in u32: whole 16-byte units, as the
// asynchronous copies need, and spread so the 8 rows a warp's lanes read at
// once fall in 8 different banks (20·r and 4·r mod 32, r < 8, are distinct).
#define V2_SIGN_WORDS 20        // 16 + 4 pad
#define V2_LEVEL_WORDS 4
#define V2_RANK_INVALID 0xFFFFu
#define V2_RANK_CAP 32
#define V2_ACC_STRIDE (V2_RANK_CAP + 1)
// The probe's fragment image: for each layer and 32-row tile, the A
// fragments every lane hands the MMA, `[layer][tile][qb][ks][lane]` uint4 —
// a tile is 1024 uint4, 16 KB, contiguous. Built once a launch
// (`bdp_v2_swizzle_kernel`), so a CTA copies a tile with 16-byte loads.
#define V2_TILE_FRAGS (2 * V2_KSTEPS * 32)

// The order-preserving unsigned word of a signed reading.
__host__ __device__ __forceinline__ unsigned int bdp2_enc(int x) {
    return (unsigned int)x ^ 0x80000000u;
}
__host__ __device__ __forceinline__ int bdp2_dec(unsigned int u) {
    return (int)(u ^ 0x80000000u);
}

// The order-preserving unsigned word of a float (never 0 for a finite value).
__host__ __device__ __forceinline__ unsigned int bdp2_fenc(float f) {
    unsigned int u;
    memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__host__ __device__ __forceinline__ float bdp2_fdec(unsigned int e) {
    const unsigned int u = (e & 0x80000000u) ? (e & 0x7FFFFFFFu) : ~e;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// A scale byte's magnitude: 2^((e − 128) / 16).
__device__ __forceinline__ float bdp2_scale(unsigned int e) {
    return exp2f(((float)e - 128.0f) * 0.0625f);
}

// One CTA chunk's staged gallery, its case ranking, and the stored-value
// table the expansion reads: entry `s | l << 4` is four places' s8 values
// for sign nibble `s` and level nibble `l` (bit i → byte i).
struct V2Chunk {
    unsigned int vlut[256];
    unsigned int sign[V2_TC * V2_SIGN_WORDS];
    unsigned int lvl[V2_TC * V2_LEVEL_WORDS];
    unsigned int scase[V2_TC];
    unsigned short rank[V2_TC];
    unsigned int rank_case[V2_TC];
    unsigned int chg[V2_TC / 32];
    int nranks;
    const unsigned char *entry_strip[V2_CHUNK_ENTRIES];
    const unsigned char *entry_head[V2_CHUNK_ENTRIES];
    unsigned int entry_slots[V2_CHUNK_ENTRIES];
    unsigned int entry_case[V2_CHUNK_ENTRIES];
};

#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
// Four bits → four bytes of 0/1 (bit i → byte i).
__device__ __forceinline__ unsigned int bdp2_expand4(unsigned int nib) {
    return (nib * 0x00204081u) & 0x01010101u;
}

// Four places' stored values as s8 bytes: magnitude 1 + level, negated where
// the sign bit is clear.
__device__ __forceinline__ unsigned int bdp2_values(unsigned int sign4, unsigned int mag) {
    const unsigned int neg = bdp2_expand4(~sign4 & 0xFu) * 0xFFu;
    return __vsub4(mag ^ neg, neg);
}

// The level nibble of four consecutive places at in-head place
// `kk · 32 + off` (`off` a multiple of 4, below 32), from the token's 4 level
// words. Rotary pairs (kk 0, 1) are groups `place mod 32` of word 0; singles
// (kk 2, 3) groups 32 + (place − 64), words 1 and 2; fours (kk ≥ 4) one bit
// of word 3 for all four places.
__device__ __forceinline__ unsigned int bdp2_level4(const unsigned int (&lvl)[4], int kk, int off) {
    if (kk < 2) {
        return (lvl[0] >> off) & 0xFu;
    }
    if (kk < 4) {
        return (lvl[kk - 1] >> off) & 0xFu;
    }
    return (0u - ((lvl[3] >> ((kk - 4) * 8 + (off >> 2))) & 1u)) & 0xFu;
}

// Fill the stored-value table: magnitude 1 + level, negated where the sign
// bit is clear. `C` is any staging with `vlut`, `sign` and `lvl` as
// `V2Chunk` lays them.
template <typename C>
__device__ __forceinline__ void v2_fill_vlut(C &c) {
    for (int e = threadIdx.x; e < 256; e += blockDim.x) {
        c.vlut[e] = bdp2_values((unsigned int)e & 0xFu,
                                0x01010101u + bdp2_expand4((unsigned int)e >> 4));
    }
}

// Stage chunk `j0` of group `g` and rank its cases. Every thread returns the
// chunk's rank count; 0 means the chunk is past the token end.
__device__ __forceinline__ int v2_stage_chunk(
    V2Chunk &c, int j0, int g, int n_slots, int n_groups,
    const unsigned int *__restrict__ gallery_case,
    const unsigned long long *__restrict__ page_ptr,
    const unsigned long long *__restrict__ page_head,
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots)
{
    const int tid = threadIdx.x;
    v2_fill_vlut(c);
    if (tid < V2_CHUNK_ENTRIES) {
        const int e = (j0 >> 5) + tid;
        const bool live = e * V2_PAGE_TOKENS < n_slots;
        const unsigned int page = live ? entry_page[e] : 0u;
        c.entry_strip[tid] =
            live ? (const unsigned char *)page_ptr[(size_t)page * n_groups + g] : nullptr;
        c.entry_head[tid] =
            (live && page_head) ? (const unsigned char *)page_head[page] : nullptr;
        c.entry_slots[tid] = live ? entry_slots[e] : 0u;
        c.entry_case[tid] = live ? gallery_case[e] : 0xFFFFFFFFu;
    }
    __syncthreads();
    // Every 16-byte piece is an asynchronous copy, all in flight at once and
    // waited for once: a loop of loads each stored before the next was issued
    // waited a DRAM round trip per piece. An unscanned slot's copy reads
    // nothing and fills zeros (source size 0, from a valid address).
    for (int idx = tid; idx < V2_TC * 5; idx += blockDim.x) {
        const int t = idx / 5;
        const int h = idx % 5;
        const int ce = t >> 5;
        const int sl = t & (V2_PAGE_TOKENS - 1);
        const bool live = (c.entry_slots[ce] >> sl) & 1u;
        const unsigned char *strip = live ? c.entry_strip[ce] : (const unsigned char *)page_ptr;
        const unsigned char *src = !live ? strip
            : h < 4 ? strip + (size_t)sl * V2_SIGN_BYTES + 16 * h
                    : strip + (size_t)V2_PAGE_TOKENS * V2_SIGN_BYTES + (size_t)sl * V2_LEVEL_BYTES;
        unsigned int *dst = h < 4 ? &c.sign[t * V2_SIGN_WORDS + 4 * h] : &c.lvl[t * V2_LEVEL_WORDS];
        const unsigned int saddr = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(src),
                     "r"(live ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
    for (int t = tid; t < V2_TC; t += blockDim.x) {
        const int ce = t >> 5;
        c.scase[t] = ((c.entry_slots[ce] >> (t & 31)) & 1u) ? c.entry_case[ce] : 0xFFFFFFFFu;
    }
    __syncthreads();
    if (tid < V2_TC) {
        const unsigned int cs = c.scase[tid];
        const bool changed = cs != 0xFFFFFFFFu && (tid == 0 || cs != c.scase[tid - 1]);
        const unsigned int m = __ballot_sync(0xFFFFFFFFu, changed);
        if ((tid & 31) == 0) {
            c.chg[tid >> 5] = m;
        }
    }
    __syncthreads();
    if (tid < V2_TC) {
        const unsigned int cs = c.scase[tid];
        if (cs == 0xFFFFFFFFu) {
            c.rank[tid] = V2_RANK_INVALID;
        } else {
            int r = -1;
            for (int w = 0; w < (tid >> 5); w++) {
                r += (int)__popc(c.chg[w]);
            }
            r += (int)__popc(c.chg[tid >> 5] & (0xFFFFFFFFu >> (31 - (tid & 31))));
            c.rank[tid] = (unsigned short)r;
            if (tid == 0 || cs != c.scase[tid - 1]) {
                c.rank_case[r] = cs;
            }
        }
        if (tid == 0) {
            int n = 0;
#pragma unroll
            for (int w = 0; w < V2_TC / 32; w++) {
                n += (int)__popc(c.chg[w]);
            }
            c.nranks = n;
        }
    }
    __syncthreads();
    return c.nranks;
}

// Expand warp `tq`'s `NT × 8` gallery tokens into B fragments: b0 = (klo, n),
// b1 = (khi, n), klo = ks·32 + tig·4, khi = klo + 16, place = klo mod 256.
// Each fragment is one table read, indexed by the four places' sign and
// level nibbles. (Built from the nibbles in registers it was a dozen
// instructions a word, `__vsub4` emulated among them, and the expansion was
// a third of the scan's instructions.)
template <int NT, typename C>
__device__ __forceinline__ void v2_expand_b(const C &c, int tq, int grp, int tig,
                                            unsigned int (&bfrag)[NT][V2_KSTEPS][2]) {
#pragma unroll
    for (int tile = 0; tile < NT; tile++) {
        const int t = tq * (NT * 8) + tile * 8 + grp;
        const unsigned int *sw = &c.sign[t * V2_SIGN_WORDS];
        const uint4 lv = *reinterpret_cast<const uint4 *>(&c.lvl[t * V2_LEVEL_WORDS]);
        const unsigned int lw[4] = {lv.x, lv.y, lv.z, lv.w};
#pragma unroll
        for (int ks = 0; ks < V2_KSTEPS; ks++) {
            const int head = ks >> 3;
            const int kk = ks & 7;
            const unsigned int word = sw[head * 8 + kk];
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const int off = tig * 4 + 16 * half;
                bfrag[tile][ks][half] =
                    c.vlut[((word >> off) & 0xFu) | (bdp2_level4(lw, kk, off) << 4)];
            }
        }
    }
}

// The tile's A fragments from the int8 rows at `layer`: a0 = (grp, klo),
// a1 = (grp + 8, klo), a2 = (grp, khi), a3 = (grp + 8, khi).
__device__ __forceinline__ void v2_stage_a(uint4 *afrag, const signed char *__restrict__ rows,
                                           int layer, int q0, int nmb, int n_probe_tokens,
                                           int row_stride) {
    for (int e = threadIdx.x; e < nmb * V2_KSTEPS * 32; e += blockDim.x) {
        const int eb = e >> 9;
        const int ks = (e >> 5) & 15;
        const int el = e & 31;
        const int r0 = q0 + eb * 16 + (el >> 2);
        const int r1 = r0 + 8;
        const int k = ks * 32 + (el & 3) * 4;
        const unsigned int *row0 = reinterpret_cast<const unsigned int *>(
            rows + (size_t)r0 * row_stride + (size_t)layer * V2_K);
        const unsigned int *row1 = reinterpret_cast<const unsigned int *>(
            rows + (size_t)r1 * row_stride + (size_t)layer * V2_K);
        const bool ok0 = r0 < n_probe_tokens;
        const bool ok1 = r1 < n_probe_tokens;
        afrag[e] = make_uint4(ok0 ? row0[k >> 2] : 0u, ok1 ? row1[k >> 2] : 0u,
                              ok0 ? row0[(k + 16) >> 2] : 0u, ok1 ? row1[(k + 16) >> 2] : 0u);
    }
}

// The MMAs of one query block against one 8-token tile, K-steps [k0, k1).
__device__ __forceinline__ void v2_mma(const uint4 *afrag, int lane,
                                       const unsigned int (&b)[V2_KSTEPS][2], int k0, int k1,
                                       int (&c)[4]) {
    int c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
#pragma unroll
    for (int ks = 0; ks < V2_KSTEPS; ks++) {
        if (ks < k0 || ks >= k1) {
            continue;
        }
        const uint4 a = afrag[ks * 32 + lane];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[ks][0]), "r"(b[ks][1]));
    }
    c[0] = c0;
    c[1] = c1;
    c[2] = c2;
    c[3] = c3;
}
#endif
