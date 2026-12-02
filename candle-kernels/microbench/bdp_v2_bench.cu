// Micro harness for the version-2 provenance scan (docs/provenance_selection_v2.md
// §9.3): `bdp_v2_accum_kernel` timed against today's IMMA scan
// (`bdp_imma_accum_kernel`) on the same synthetic gallery — the same slots,
// pages, cases and probe tokens — with each kernel's registers, local memory
// (spills), shared memory and occupancy.
//
// It compiles the kernels' own sources, so what it times is what ships:
//
//   nvcc -O3 -std=c++17 --use_fast_math -arch=sm_120 -Xptxas -v ^
//        -o target/microbench/bdp_v2_bench.exe candle-kernels/microbench/bdp_v2_bench.cu
//   target/microbench/bdp_v2_bench.exe [slots] [probe_tokens] [iters]
//
// Exactness is not this harness's job: `sig_v2::gpu_scan_tests` holds the
// kernel to its CPU reference, and is run after every change made here.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/grow_scratch.cuh"

// The launchers' scratch hook, unset: they allocate from the CUDA pool, as
// they do when no allocator is installed (`paged-decode/kernel_scratch.cu`).
extern "C" candle_kernel_scratch_fn g_candle_kernel_scratch = nullptr;
extern "C" candle_kernel_scratch_release_fn g_candle_kernel_scratch_release = nullptr;
extern "C" unsigned long long g_candle_kernel_scratch_epoch = 0;

#include "../src/provenance/bdp_bmma.cu"
#include "../src/provenance/bdp_imma.cu"
#include "../src/provenance/bdp_v2.cu"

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

template <typename T> static T *upload(const std::vector<T> &v) {
    T *d = nullptr;
    CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static void report(const char *name, const void *fn, int threads) {
    cudaFuncAttributes a;
    CHECK(cudaFuncGetAttributes(&a, fn));
    int blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, 0));
    int dev = 0, warps_sm = 0;
    CHECK(cudaGetDevice(&dev));
    CHECK(cudaDeviceGetAttribute(&warps_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    warps_sm /= 32;
    printf("%-22s regs %3d  local %4zu B  shared %6zu B  blocks/SM %d  occupancy %3.0f%%\n", name,
           a.numRegs, a.localSizeBytes, a.sharedSizeBytes, blocks,
           100.0 * blocks * (threads / 32) / warps_sm);
}

// The fastest run: on a card another process is using, the runs its work
// overlapped are slower, never faster, so the minimum is the kernel's own time.
static float fastest(const std::vector<float> &v) {
    return *std::min_element(v.begin(), v.end());
}

int main(int argc, char **argv) {
    const int slots_want = argc > 1 ? atoi(argv[1]) : 1 << 20;
    const int n_probe = argc > 2 ? atoi(argv[2]) : 256;
    const int iters = argc > 3 ? atoi(argv[3]) : 20;
    const int n_groups = 3;
    const int page_tokens = 32;

    // Cases of 2–12 pages (a section is ~180 tokens on average); the last page
    // of a case is partial.
    std::vector<unsigned int> entry_case, entry_slots;
    int n_cases = 0;
    while ((int)entry_case.size() * page_tokens < slots_want) {
        const int pages = 2 + (int)(rnd() % 11);
        const int tail = 1 + (int)(rnd() % 32);
        for (int p = 0; p < pages; p++) {
            entry_case.push_back((unsigned int)n_cases);
            entry_slots.push_back(p + 1 < pages ? 0xFFFFFFFFu
                                                : (tail == 32 ? 0xFFFFFFFFu : (1u << tail) - 1));
        }
        n_cases++;
    }
    const int n_entries = (int)entry_case.size();
    const int n_slots = n_entries * page_tokens;
    printf("gallery: %d slots in %d pages, %d cases; %d probe tokens; %d groups\n", n_slots,
           n_entries, n_cases, n_probe, n_groups);

    // v2 pages: per group, 32 slots' signs (64 B) then levels (16 B).
    const size_t region = (size_t)page_tokens * (V2_SIGN_BYTES + V2_LEVEL_BYTES);
    std::vector<unsigned char> v2_pages((size_t)n_entries * n_groups * region);
    for (auto &b : v2_pages) {
        b = (unsigned char)rnd();
    }
    // Level bytes: about one bit in five set.
    for (int e = 0; e < n_entries; e++) {
        for (int g = 0; g < n_groups; g++) {
            unsigned char *lv = &v2_pages[((size_t)e * n_groups + g) * region + page_tokens * V2_SIGN_BYTES];
            for (int i = 0; i < page_tokens * V2_LEVEL_BYTES; i++) {
                lv[i] = (unsigned char)(rnd() & rnd() & rnd() & 0xFF);
            }
        }
    }
    // v1 pages: per group, 32 slots' 512 sign bits.
    const size_t region1 = (size_t)page_tokens * 64;
    std::vector<unsigned char> v1_pages((size_t)n_entries * n_groups * region1);
    for (auto &b : v1_pages) {
        b = (unsigned char)rnd();
    }
    std::vector<signed char> rows((size_t)n_probe * 3 * V2_K);
    for (auto &r : rows) {
        r = (signed char)((int)(rnd() % 255) - 127);
    }
    std::vector<unsigned long long> words((size_t)n_probe * n_groups * 8);
    for (auto &w : words) {
        w = rnd();
    }

    unsigned char *d_v2 = upload(v2_pages);
    unsigned char *d_v1 = upload(v1_pages);
    std::vector<unsigned long long> ptr2(n_entries * n_groups), ptr1(n_entries * n_groups);
    for (int e = 0; e < n_entries; e++) {
        for (int g = 0; g < n_groups; g++) {
            ptr2[e * n_groups + g] = (unsigned long long)(d_v2 + ((size_t)e * n_groups + g) * region);
            ptr1[e * n_groups + g] = (unsigned long long)(d_v1 + ((size_t)e * n_groups + g) * region1);
        }
    }
    std::vector<unsigned int> entry_page(n_entries);
    for (int e = 0; e < n_entries; e++) {
        entry_page[e] = (unsigned int)e;
    }
    std::vector<int> group_layer = {0, 1, 2};
    unsigned long long *d_ptr2 = upload(ptr2), *d_ptr1 = upload(ptr1);
    unsigned int *d_case = upload(entry_case), *d_slots = upload(entry_slots),
                 *d_page = upload(entry_page);
    signed char *d_rows = upload(rows);
    unsigned long long *d_words = upload(words);
    int *d_layer = upload(group_layer);

    const size_t nc = (size_t)n_probe * n_groups * n_cases;
    unsigned int *d_max;
    unsigned long long *d_sum, *d_sq;
    CHECK(cudaMalloc(&d_max, nc * 4));
    CHECK(cudaMalloc(&d_sum, nc * 8));
    CHECK(cudaMalloc(&d_sq, nc * 8));

    report("bdp_imma_accum (v1)", (const void *)bdp_imma_accum_kernel, 256);
    report("bdp_v2_accum (v2)", (const void *)bdp_v2_accum_kernel, V2_SHAPE_THREADS);

    // The probe's fragment image, built once as the launcher builds it.
    const int frag_tiles = (n_probe + V2_QT - 1) / V2_QT;
    uint4 *d_frag;
    CHECK(cudaMalloc(&d_frag, (size_t)3 * frag_tiles * V2_TILE_FRAGS * sizeof(uint4)));

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    const dim3 grid((n_slots + 127) / 128, n_groups);
    auto time_kernel = [&](int which) {
        std::vector<float> ms;
        for (int it = 0; it < iters + 2; it++) {
            CHECK(cudaMemset(d_max, 0, nc * 4));
            CHECK(cudaMemset(d_sum, 0, nc * 8));
            CHECK(cudaMemset(d_sq, 0, nc * 8));
            CHECK(cudaEventRecord(a));
            if (which == 2) {
                bdp_v2_swizzle_kernel<<<256, 256>>>(d_rows, 3 * V2_K, n_probe, frag_tiles, d_frag);
            } else if (which == 1) {
                bdp_v2_accum_kernel<<<grid, V2_SHAPE_THREADS>>>(
                    d_case, d_frag, d_layer, d_ptr2, d_page, d_slots, n_slots, n_probe, n_groups,
                    n_cases, frag_tiles, 0, d_max, d_sum, d_sq);
            } else {
                bdp_imma_accum_kernel<<<grid, 256>>>(d_case, d_words, d_ptr1, d_page, d_slots,
                                                     n_slots, n_probe, n_groups, n_cases,
                                                     n_groups * 8, d_max, d_sum, d_sq);
            }
            CHECK(cudaEventRecord(b));
            CHECK(cudaEventSynchronize(b));
            CHECK(cudaGetLastError());
            float t = 0.0f;
            CHECK(cudaEventElapsedTime(&t, a, b));
            if (it >= 2) {
                ms.push_back(t);
            }
        }
        return fastest(ms);
    };
    const float ts = time_kernel(2);
    const float t1 = time_kernel(0);
    const float t2 = time_kernel(1);
    const double pairs = (double)n_slots * n_probe * n_groups;
    printf("accum v1 (IMMA, 1-bit)  %8.3f ms   %6.1f Gpair/s\n", t1, pairs / t1 / 1e6);
    printf("accum v2 (IMMA, int8)   %8.3f ms   %6.1f Gpair/s   v2/v1 %.2fx\n", t2,
           pairs / t2 / 1e6, t2 / t1);
    printf("v2 probe swizzle        %8.3f ms (once a launch)\n", ts);
    printf("full-kind estimate (3.4M slots): v1 %.1f ms, v2 %.1f ms\n",
           t1 * 3.4e6 / n_slots, t2 * 3.4e6 / n_slots);
    return 0;
}
