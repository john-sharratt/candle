// Micro harness for the gallery dedup naming (docs/gallery_dedup.md §1,
// `src/provenance/prov_dedup_codes.cu`): the four-pass pipeline timed at one,
// two and four lanes a token, a popcount a word and six words folded to three
// (Harley–Seal), beside the one-pass kernel that reads every fine
// code from global memory, on tokens shaped as production names them — the
// 24 sign words a token alone — against a 64 × 64 codebook
// whose tokens sit about 22% of their bits from their code, as the corpus's do.
// A sample of every variant's codes is checked against a host reference, and
// every variant against the production pipeline, so an optimisation that
// breaks the naming shows at once.
//
// It compiles the kernel's own source, so what it times is what ships:
//
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas -v ^
//        -o target/microbench/dedup_codes_bench.exe candle-kernels/microbench/dedup_codes_bench.cu
//   target/microbench/dedup_codes_bench.exe [tokens] [iters]
//
// The popcount floor it prints is 6,144 32-bit popcounts a token at 16 a clock
// an SM. `gallery_arena::dedup::card_naming` holds the launcher to the host's
// codebook; run it after every change made here.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/provenance/prov_dedup_codes.cu"

#define CHECK(x)                                                                         \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

// A word with each bit set with probability about `p` / 64.
static uint64_t sparse(int p) {
    uint64_t w = 0;
    for (int b = 0; b < 64; b++) {
        if ((int)(rnd() % 64) < p) {
            w |= 1ull << b;
        }
    }
    return w;
}

// The arena sends each token's 24 sign words alone (`dedup/card_naming.rs`).
static const int RECORD_WORDS = 24, SIGNS_AT = 0, COARSE = 64, FINE = 64;

// The one-pass kernel: a thread a token, the fine codes read from global memory.
__global__ void __launch_bounds__(256) one_pass(const unsigned long long *__restrict__ records,
                                                int n, const unsigned long long *__restrict__ coarse,
                                                const unsigned long long *__restrict__ fine,
                                                const int *__restrict__ fine_start,
                                                unsigned int *__restrict__ out) {
    __shared__ unsigned long long sc[COARSE * DC_WIDTH];
    for (int i = threadIdx.x; i < COARSE * DC_WIDTH; i += blockDim.x) {
        sc[i] = coarse[i];
    }
    __syncthreads();
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) {
        return;
    }
    unsigned long long p[DC_WIDTH];
    for (int w = 0; w < DC_WIDTH; w++) {
        p[w] = records[(size_t)t * RECORD_WORDS + SIGNS_AT + w];
    }
    unsigned int best = 0xFFFFFFFFu;
    int c = 0;
    for (int k = 0; k < COARSE; k++) {
        unsigned int d = 0;
#pragma unroll
        for (int w = 0; w < DC_WIDTH; w++) {
            d += __popcll(p[w] ^ sc[k * DC_WIDTH + w]);
        }
        if (d < best) {
            best = d;
            c = k;
        }
    }
    const int lo = fine_start[c], hi = fine_start[c + 1];
    int f = 0;
    best = 0xFFFFFFFFu;
    for (int j = 0; j < hi - lo; j++) {
        unsigned int d = 0;
#pragma unroll
        for (int w = 0; w < DC_WIDTH; w++) {
            d += __popcll(p[w] ^ fine[(size_t)(lo + j) * DC_WIDTH + w]);
        }
        if (d < best) {
            best = d;
            f = j;
        }
    }
    out[t] = (unsigned int)(c * FINE + f);
}

static unsigned host_popcount(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (unsigned)((x * 0x0101010101010101ull) >> 56);
}

static int host_nearest(const uint64_t *p, const uint64_t *codes, int n) {
    unsigned best = ~0u;
    int at = 0;
    for (int k = 0; k < n; k++) {
        unsigned d = 0;
        for (int w = 0; w < DC_WIDTH; w++) {
            d += host_popcount(p[w] ^ codes[k * DC_WIDTH + w]);
        }
        if (d < best) {
            best = d;
            at = k;
        }
    }
    return at;
}

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 2000000;
    const int iters = argc > 2 ? atoi(argv[2]) : 10;

    // The codebook: 64 coarse codes, each with up to 64 fine codes near it
    // (some coarse codes with fewer, one with none, as training leaves them).
    std::vector<uint64_t> coarse(COARSE * DC_WIDTH);
    for (auto &w : coarse) {
        w = rnd();
    }
    std::vector<uint64_t> fine;
    std::vector<int> fine_start(1, 0);
    for (int c = 0; c < COARSE; c++) {
        const int nf = c == 5 ? 0 : (c % 7 == 0 ? 40 : FINE);
        for (int j = 0; j < nf; j++) {
            for (int w = 0; w < DC_WIDTH; w++) {
                fine.push_back(coarse[c * DC_WIDTH + w] ^ sparse(6));
            }
        }
        fine_start.push_back((int)(fine.size() / DC_WIDTH));
    }
    // Tokens about 22% of their bits from a random coarse code, other bytes
    // noise.
    std::vector<uint64_t> records((size_t)n * RECORD_WORDS);
    for (int t = 0; t < n; t++) {
        const int c = (int)(rnd() % COARSE);
        for (int w = 0; w < RECORD_WORDS; w++) {
            records[(size_t)t * RECORD_WORDS + w] =
                w >= SIGNS_AT && w < SIGNS_AT + DC_WIDTH
                    ? coarse[c * DC_WIDTH + w - SIGNS_AT] ^ sparse(14)
                    : rnd();
        }
    }
    // Every 101st token a copy of an earlier one, so equal distances are met.
    for (int t = 101; t < n; t += 101) {
        memcpy(&records[(size_t)t * RECORD_WORDS], &records[(size_t)(t - 50) * RECORD_WORDS],
               RECORD_WORDS * 8);
    }

    unsigned long long *d_rec, *d_coarse, *d_fine;
    int *d_start;
    unsigned int *d_out, *d_ref;
    CHECK(cudaMalloc(&d_rec, records.size() * 8));
    CHECK(cudaMalloc(&d_coarse, coarse.size() * 8));
    CHECK(cudaMalloc(&d_fine, fine.size() * 8));
    CHECK(cudaMalloc(&d_start, fine_start.size() * 4));
    CHECK(cudaMalloc(&d_out, (size_t)n * 4));
    CHECK(cudaMalloc(&d_ref, (size_t)n * 4));
    CHECK(cudaMemcpy(d_rec, records.data(), records.size() * 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_coarse, coarse.data(), coarse.size() * 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fine, fine.data(), fine.size() * 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_start, fine_start.data(), fine_start.size() * 4, cudaMemcpyHostToDevice));
    void *d_scratch;
    CHECK(cudaMalloc(&d_scratch, prov_dedup_codes_scratch(n)));

    int dev = 0, sms = 0, clock_khz = 0;
    CHECK(cudaGetDevice(&dev));
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
    const double floor_ms = (double)n * 6144.0 / (16.0 * sms) / (clock_khz * 1e3) * 1e3;
    printf("%d tokens, %d SMs at %.2f GHz: popcount floor %.3f ms (%.1f ns a token)\n", n, sms,
           clock_khz / 1e6, floor_ms, floor_ms * 1e6 / n);

    // The production pipeline's codes, the reference the variants are held to.
    if (run_prov_dedup_codes(d_rec, RECORD_WORDS, SIGNS_AT, n, d_coarse, COARSE, d_fine, d_start,
                             FINE, d_scratch, d_ref, nullptr) != 0) {
        fprintf(stderr, "production launch refused\n");
        return 1;
    }
    CHECK(cudaDeviceSynchronize());
    std::vector<unsigned int> ref(n);
    CHECK(cudaMemcpy(ref.data(), d_ref, (size_t)n * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int t = 0; t < n; t += std::max(1, n / 20000)) {
        const uint64_t *p = &records[(size_t)t * RECORD_WORDS + SIGNS_AT];
        const int c = host_nearest(p, coarse.data(), COARSE);
        const int nf = fine_start[c + 1] - fine_start[c];
        const int f = nf == 0 ? 0 : host_nearest(p, &fine[(size_t)fine_start[c] * DC_WIDTH], nf);
        if (ref[t] != (unsigned)(c * FINE + f) && bad++ < 5) {
            fprintf(stderr, "token %d: card %u, host %d\n", t, ref[t], c * FINE + f);
        }
    }
    printf("host check: %s\n", bad ? "FAILED" : "ok");

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    auto time = [&](const char *name, auto launch) {
        CHECK(cudaMemset(d_out, 0xFF, (size_t)n * 4));
        launch();
        CHECK(cudaDeviceSynchronize());
        std::vector<unsigned int> got(n);
        CHECK(cudaMemcpy(got.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost));
        const bool same = got == ref;
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < iters; i++) {
            launch();
        }
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        ms /= iters;
        printf("%-24s %8.3f ms  %6.2f ns a token  %5.1f%% of the floor  %s\n", name, ms,
               ms * 1e6 / n, 100.0 * floor_ms / ms, same ? "same codes" : "DIFFERENT CODES");
    };
    time("one pass (global fine)", [&] {
        one_pass<<<(n + 255) / 256, 256>>>(d_rec, n, d_coarse, d_fine, d_start, d_out);
    });
#define VARIANT(name, lanes, fold)                                                        \
    time(name, [&] {                                                                      \
        dc_run<lanes, fold>(d_rec, RECORD_WORDS, SIGNS_AT, n, d_coarse, COARSE, d_fine,    \
                            d_start, FINE, d_scratch, d_out, nullptr);                    \
    })
    VARIANT("1 lane, 0 of 4 folded", 1, 0);
    VARIANT("1 lane, 1 of 4 folded", 1, 1);
    VARIANT("1 lane, 2 of 4 folded", 1, 2);
    VARIANT("1 lane, 3 of 4 folded", 1, 3);
    VARIANT("1 lane, 4 of 4 folded", 1, 4);
    VARIANT("2 lanes, 0 of 2 folded", 2, 0);
    VARIANT("2 lanes, 1 of 2 folded", 2, 1);
    VARIANT("2 lanes, 2 of 2 folded", 2, 2);
    VARIANT("4 lanes, 0 of 1 folded", 4, 0);
    VARIANT("4 lanes, 1 of 1 folded", 4, 1);
    return bad ? 1 : 0;
}
