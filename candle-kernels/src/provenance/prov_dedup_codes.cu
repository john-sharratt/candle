// The gallery dedup codebook's naming on the card (docs/gallery_dedup.md §1):
// every token's code, its nearest coarse code's slot × fanout plus its nearest
// fine code within it, under Hamming distance over the token's sign words.
//
// **The popcount pipe is the bound.** A token is compared with every coarse
// code and every fine code of the coarse code it chose — 128 codes of 24 words,
// 6,144 32-bit popcounts — and sm_120 has no 1-bit tensor-core instruction to
// take them (docs/provenance_signature_v2.md §14), so the work is the CUDA
// cores' XOR, POPC and add. Everything else is arranged so that nothing but the
// POPC pipe waits:
//
// 1. `dc_coarse`: a token's nearest coarse code. The coarse codes (at most
//    64 × 24 words, 12 KB) are in shared memory and every lane of a warp reads
//    the same code at once, so each 16-byte read is a broadcast. Each block
//    counts its tokens per coarse code in shared memory and adds the counts to
//    the launch's once.
// 2. `dc_plan`: one block of 64 threads scans the counts into each coarse
//    code's first place in the token order, and cuts each coarse code's tokens
//    into tiles of `DC_TILE` — a tile is one coarse code's tokens only.
// 3. `dc_scatter`: each token's index into its coarse code's run of the order,
//    places reserved a warp and then a block at a time.
// 4. `dc_fine`: one block a tile. The tile's coarse code's fine codes (at most
//    64 × 24 words) go into shared memory, and every token of the tile is
//    compared with them as broadcasts. Read straight from global memory instead,
//    each lane would read its own coarse code's 12 KB of fine codes — 250 GB of
//    L2 traffic for 20 M tokens, where these passes read the codes once a block.
//
// `LANES` lanes take a token, each holding `DC_WIDTH / LANES` of its sign words
// in registers and adding its partial distance to the others' by shuffle: fewer
// registers a thread, more warps resident, the same arithmetic.
//
// **Exactly the host's naming** (`dedup/codebook.rs`): distances are integer
// popcounts, the nearest is the first on a tie (only a strictly smaller distance
// replaces it), and a coarse code with no fine codes names its tokens fine
// code 0. The order the scatter writes is the atomics' and differs launch to
// launch; each token's code does not.

#include <cstdint>
#include <cuda_runtime.h>

#define DC_WIDTH 24        // sign words a token
#define DC_MAX_CODES 64    // coarse codes, and fine codes a coarse code, at most
#define DC_THREADS 256
#define DC_TILE 256        // tokens a fine block names, at most
#define DC_SCATTER_THREADS 1024

// A carry-save adder: `a + b + c`, bit by bit, as a sum bit `lo` and a carry
// bit `hi` of twice the weight — two three-input logic ops.
__device__ __forceinline__ void dc_csa(unsigned long long &hi, unsigned long long &lo,
                                       unsigned long long a, unsigned long long b,
                                       unsigned long long c) {
    const unsigned long long u = a ^ b;
    hi = (a & b) | (u & c);
    lo = u ^ c;
}

// The popcount of six words' XOR with a code's, folded first (Harley–Seal):
// two carry-save adders take the six words to two sums and two carries, a half
// adder the sums to one and a third carry, and a third adder the carries to
// one of weight two and one of weight four — three popcounts where six were.
__device__ __forceinline__ unsigned int dc_six(const unsigned long long *p, ulonglong2 c0,
                                               ulonglong2 c1, ulonglong2 c2) {
    unsigned long long h0, s0, h1, s1, hh, t;
    dc_csa(h0, s0, p[0] ^ c0.x, p[1] ^ c0.y, p[2] ^ c1.x);
    dc_csa(h1, s1, p[3] ^ c1.y, p[4] ^ c2.x, p[5] ^ c2.y);
    const unsigned long long s = s0 ^ s1, h2 = s0 & s1;
    dc_csa(hh, t, h0, h1, h2);
    return __popcll(s) + 2 * __popcll(t) + 4 * __popcll(hh);
}

// A token's partial distance to one code: this lane's `DC_WIDTH / LANES` words
// against the code's, read from shared memory 16 bytes at a time. The first
// `FOLDS` groups of six words are folded to three popcounts (`dc_six`, on the
// logic pipe), the rest take a popcount a word (on the XU pipe), so the two
// pipes share the work rather than one of them carrying it.
template <int LANES, int FOLDS>
__device__ __forceinline__ unsigned int dc_partial(const unsigned long long (&p)[DC_WIDTH / LANES],
                                                   const unsigned long long *code, int part) {
    static_assert(FOLDS * 6 <= DC_WIDTH / LANES, "more folded groups than a lane holds");
    const ulonglong2 *c = reinterpret_cast<const ulonglong2 *>(code + part * (DC_WIDTH / LANES));
    unsigned int d = 0;
#pragma unroll
    for (int g = 0; g < FOLDS; g++) {
        d += dc_six(p + 6 * g, c[3 * g], c[3 * g + 1], c[3 * g + 2]);
    }
#pragma unroll
    for (int w = 3 * FOLDS; w < DC_WIDTH / LANES / 2; w++) {
        const ulonglong2 v = c[w];
        d += __popcll(p[2 * w] ^ v.x) + __popcll(p[2 * w + 1] ^ v.y);
    }
    return d;
}

// The nearest of `n` codes in shared memory to the token whose words this lane
// holds, the first on a tie.
template <int LANES, int FOLDS>
__device__ __forceinline__ int dc_nearest(const unsigned long long (&p)[DC_WIDTH / LANES],
                                          const unsigned long long *codes, int n, int part) {
    unsigned int best = 0xFFFFFFFFu;
    int at = 0;
    for (int k = 0; k < n; k++) {
        unsigned int d = dc_partial<LANES, FOLDS>(p, codes + k * DC_WIDTH, part);
#pragma unroll
        for (int o = 1; o < LANES; o <<= 1) {
            d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
        }
        if (d < best) {
            best = d;
            at = k;
        }
    }
    return at;
}

// This lane's words of token `t`, from its record.
template <int LANES>
__device__ __forceinline__ void dc_load(unsigned long long (&p)[DC_WIDTH / LANES],
                                        const unsigned long long *records, int record_words,
                                        int signs_at, int t, int part) {
    const ulonglong2 *rec = reinterpret_cast<const ulonglong2 *>(
        records + (size_t)t * record_words + signs_at + part * (DC_WIDTH / LANES));
#pragma unroll
    for (int w = 0; w < DC_WIDTH / LANES / 2; w++) {
        const ulonglong2 v = rec[w];
        p[2 * w] = v.x;
        p[2 * w + 1] = v.y;
    }
}

// Copy `n` codes into shared memory, 16 bytes a thread a step.
__device__ __forceinline__ void dc_stage(unsigned long long *dst, const unsigned long long *src,
                                         int n) {
    const ulonglong2 *s = reinterpret_cast<const ulonglong2 *>(src);
    ulonglong2 *d = reinterpret_cast<ulonglong2 *>(dst);
    for (int i = threadIdx.x; i < n * DC_WIDTH / 2; i += blockDim.x) {
        d[i] = s[i];
    }
}

template <int LANES, int FOLDS>
__global__ void __launch_bounds__(DC_THREADS) dc_coarse(
    const unsigned long long *__restrict__ records, int record_words, int signs_at, int n_tokens,
    const unsigned long long *__restrict__ coarse, int n_coarse,
    unsigned char *__restrict__ coarse_of, unsigned int *__restrict__ counts) {
    __shared__ __align__(16) unsigned long long sc[DC_MAX_CODES * DC_WIDTH];
    __shared__ unsigned int hist[DC_MAX_CODES];
    dc_stage(sc, coarse, n_coarse);
    if (threadIdx.x < DC_MAX_CODES) {
        hist[threadIdx.x] = 0;
    }
    __syncthreads();
    const int part = threadIdx.x % LANES;
    const int t = (blockIdx.x * blockDim.x + threadIdx.x) / LANES;
    // A token past the end is named as the last one so its lanes stay in the
    // shuffles, and counted by none.
    const bool live = t < n_tokens;
    unsigned long long p[DC_WIDTH / LANES];
    dc_load<LANES>(p, records, record_words, signs_at, live ? t : n_tokens - 1, part);
    const int c = dc_nearest<LANES, FOLDS>(p, sc, n_coarse, part);
    if (live && part == 0) {
        coarse_of[t] = (unsigned char)c;
        atomicAdd(&hist[c], 1u);
    }
    __syncthreads();
    if (threadIdx.x < n_coarse && hist[threadIdx.x] != 0) {
        atomicAdd(&counts[threadIdx.x], hist[threadIdx.x]);
    }
}

// One block of DC_MAX_CODES threads: each coarse code's first place in the
// order (`cursor`, which the scatter advances) and its tiles (`tile_code`,
// `tile_first`, `tile_len`, `n_tiles[0]` of them).
__global__ void dc_plan(const unsigned int *__restrict__ counts, int n_coarse,
                        unsigned int *__restrict__ cursor, int *__restrict__ tile_code,
                        unsigned int *__restrict__ tile_first, int *__restrict__ tile_len,
                        int *__restrict__ n_tiles) {
    __shared__ unsigned int start[DC_MAX_CODES + 1];
    __shared__ int tiles[DC_MAX_CODES + 1];
    if (threadIdx.x == 0) {
        unsigned int s = 0;
        int k = 0;
        for (int c = 0; c < n_coarse; c++) {
            start[c] = s;
            tiles[c] = k;
            s += counts[c];
            k += (int)((counts[c] + DC_TILE - 1) / DC_TILE);
        }
        tiles[n_coarse] = k;
        n_tiles[0] = k;
    }
    __syncthreads();
    const int c = threadIdx.x;
    if (c < n_coarse) {
        cursor[c] = start[c];
        for (int i = 0; i < tiles[c + 1] - tiles[c]; i++) {
            const int k = tiles[c] + i;
            tile_code[k] = c;
            tile_first[k] = start[c] + (unsigned int)(i * DC_TILE);
            tile_len[k] = min(DC_TILE, (int)counts[c] - i * DC_TILE);
        }
    }
}

// Each token's place in its coarse code's run, reserved a block at a time: the
// lanes of a warp naming one code take consecutive places from one shared
// counter add by their leader, and the block takes its run of each code from
// the launch's cursor with one add a code — 64 global adds a block, where a
// token apiece serialised two million adds on 64 words.
__global__ void __launch_bounds__(DC_SCATTER_THREADS) dc_scatter(
    const unsigned char *__restrict__ coarse_of, int n_tokens, unsigned int *__restrict__ cursor,
    unsigned int *__restrict__ order) {
    __shared__ unsigned int taken[DC_MAX_CODES];
    __shared__ unsigned int base[DC_MAX_CODES];
    if (threadIdx.x < DC_MAX_CODES) {
        taken[threadIdx.x] = 0;
    }
    __syncthreads();
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = t < n_tokens;
    const int c = live ? coarse_of[t] : DC_MAX_CODES;  // past the end: no code
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int same = __match_any_sync(0xFFFFFFFFu, c);
    const int leader = __ffs(same) - 1;
    unsigned int first = 0;
    if (live && (int)lane == leader) {
        first = atomicAdd(&taken[c], (unsigned int)__popc(same));
    }
    first = __shfl_sync(0xFFFFFFFFu, first, leader);
    const unsigned int rank = first + __popc(same & ((1u << lane) - 1u));
    __syncthreads();
    if (threadIdx.x < DC_MAX_CODES && taken[threadIdx.x] != 0) {
        base[threadIdx.x] = atomicAdd(&cursor[threadIdx.x], taken[threadIdx.x]);
    }
    __syncthreads();
    if (live) {
        order[base[c] + rank] = (unsigned int)t;
    }
}

template <int LANES, int FOLDS>
__global__ void __launch_bounds__(DC_TILE * LANES) dc_fine(
    const unsigned long long *__restrict__ records, int record_words, int signs_at,
    const unsigned long long *__restrict__ fine, const int *__restrict__ fine_start, int fanout,
    const unsigned int *__restrict__ order, const int *__restrict__ tile_code,
    const unsigned int *__restrict__ tile_first, const int *__restrict__ tile_len,
    const int *__restrict__ n_tiles, unsigned int *__restrict__ out) {
    __shared__ __align__(16) unsigned long long sf[DC_MAX_CODES * DC_WIDTH];
    const int tile = blockIdx.x;
    if (tile >= n_tiles[0]) {
        return;
    }
    const int c = tile_code[tile];
    const int lo = fine_start[c];
    const int nf = fine_start[c + 1] - lo;
    dc_stage(sf, fine + (size_t)lo * DC_WIDTH, nf);
    __syncthreads();
    const int part = threadIdx.x % LANES;
    const int i = threadIdx.x / LANES;
    const int len = tile_len[tile];
    const bool live = i < len;
    const unsigned int t = order[tile_first[tile] + (live ? i : len - 1)];
    unsigned long long p[DC_WIDTH / LANES];
    dc_load<LANES>(p, records, record_words, signs_at, (int)t, part);
    const int f = nf == 0 ? 0 : dc_nearest<LANES, FOLDS>(p, sf, nf, part);
    if (live && part == 0) {
        out[t] = (unsigned int)(c * fanout + f);
    }
}

// Lanes a token takes in production, and the groups of six words a lane folds
// before their popcounts: measured in `microbench/dedup_codes_bench.cu`.
#define DC_LANES 2
#define DC_FOLDS 1

// Scratch the launcher needs for `n_tokens` tokens, in bytes (see `api.rs`).
extern "C" size_t prov_dedup_codes_scratch(int n_tokens) {
    const size_t n = n_tokens > 0 ? (size_t)n_tokens : 0;
    const size_t max_tiles = n / DC_TILE + DC_MAX_CODES;
    auto up = [](size_t b) { return (b + 255) & ~(size_t)255; };
    return up(n) +                                  // coarse_of
           up(n * 4) +                              // order
           up(DC_MAX_CODES * 4) * 2 +               // counts, cursor
           up(max_tiles * 4) * 3 +                  // tile_code, tile_first, tile_len
           up(4);                                   // n_tiles
}

// The four launches at `LANES` lanes a token, `FOLDS` groups of six words a
// lane folded.
template <int LANES, int FOLDS>
static int dc_run(const unsigned long long *records, int record_words, int signs_at, int n_tokens,
                  const unsigned long long *coarse, int n_coarse,
                  const unsigned long long *fine, const int *fine_start, int fanout,
                  void *scratch, unsigned int *out, void *stream) {
    if (records == nullptr || coarse == nullptr || fine == nullptr || fine_start == nullptr ||
        scratch == nullptr || out == nullptr || n_tokens <= 0 || n_coarse <= 0 ||
        n_coarse > DC_MAX_CODES || fanout <= 0 || signs_at < 0 || signs_at % 2 != 0 ||
        record_words % 2 != 0 || record_words < signs_at + DC_WIDTH) {
        return 1;
    }
    const size_t n = (size_t)n_tokens;
    const size_t max_tiles = n / DC_TILE + DC_MAX_CODES;
    auto up = [](size_t b) { return (b + 255) & ~(size_t)255; };
    char *s = static_cast<char *>(scratch);
    unsigned char *coarse_of = reinterpret_cast<unsigned char *>(s);
    s += up(n);
    unsigned int *order = reinterpret_cast<unsigned int *>(s);
    s += up(n * 4);
    unsigned int *counts = reinterpret_cast<unsigned int *>(s);
    s += up(DC_MAX_CODES * 4);
    unsigned int *cursor = reinterpret_cast<unsigned int *>(s);
    s += up(DC_MAX_CODES * 4);
    int *tile_code = reinterpret_cast<int *>(s);
    s += up(max_tiles * 4);
    unsigned int *tile_first = reinterpret_cast<unsigned int *>(s);
    s += up(max_tiles * 4);
    int *tile_len = reinterpret_cast<int *>(s);
    s += up(max_tiles * 4);
    int *n_tiles = reinterpret_cast<int *>(s);

    cudaStream_t st = (cudaStream_t)stream;
    (void)cudaGetLastError();
    // The counts are atomic accumulators: the one buffer here read before it
    // is written.
    cudaError_t err = cudaMemsetAsync(counts, 0, DC_MAX_CODES * 4, st);
    if (err != cudaSuccess) {
        return -(int)err;
    }
    const int per_block = DC_THREADS / LANES;
    dc_coarse<LANES, FOLDS><<<(n_tokens + per_block - 1) / per_block, DC_THREADS, 0, st>>>(
        records, record_words, signs_at, n_tokens, coarse, n_coarse, coarse_of, counts);
    dc_plan<<<1, DC_MAX_CODES, 0, st>>>(counts, n_coarse, cursor, tile_code, tile_first,
                                        tile_len, n_tiles);
    dc_scatter<<<(n_tokens + DC_SCATTER_THREADS - 1) / DC_SCATTER_THREADS, DC_SCATTER_THREADS, 0,
                 st>>>(coarse_of, n_tokens, cursor, order);
    dc_fine<LANES, FOLDS><<<(unsigned int)max_tiles, DC_TILE * LANES, 0, st>>>(
        records, record_words, signs_at, fine, fine_start, fanout, order, tile_code, tile_first,
        tile_len, n_tiles, out);
    err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -(int)err;
}

// The launcher (see `api.rs`): 0 on launch, 1 when the shape cannot run, or the
// negated cudaError of the launch.
extern "C" int run_prov_dedup_codes(
    const unsigned long long *records,
    int record_words,
    int signs_at,
    int n_tokens,
    const unsigned long long *coarse,
    int n_coarse,
    const unsigned long long *fine,
    const int *fine_start,
    int fanout,
    void *scratch,
    unsigned int *out,
    void *stream)
{
    return dc_run<DC_LANES, DC_FOLDS>(records, record_words, signs_at, n_tokens, coarse, n_coarse, fine,
                            fine_start, fanout, scratch, out, stream);
}
