// Micro harness for phase 3 on Q2_K K pages (docs/provenance_selection_v2.md
// §9.11): `run_prov_forward_q2k` timed on synthetic K pages and queries shaped as
// production reads them — questions of `rows` query rows, each against
// `sections` sections of `tokens` tokens — with a sample of results checked
// against a host reference, so an optimisation that breaks the arithmetic shows
// at once.
//
// It compiles the kernel's own source, so what it times is what ships:
//
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas -v ^
//        -o target/microbench/prov_forward_bench.exe candle-kernels/microbench/prov_forward_bench.cu
//   target/microbench/prov_forward_bench.exe [questions] [rows] [sections] [tokens] [iters]
//
// `gallery_arena::tests_forward` holds the kernel to its reference on the
// gallery's own pages; run it after every change made here.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/provenance/prov_forward_q2k.cu"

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
static float frnd() { return (float)((rnd() >> 11) % 2001) / 1000.0f - 1.0f; }

template <typename T> static T *upload(const std::vector<T> &v) {
    T *d = nullptr;
    CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static uint16_t f16_bits(float f) {
    __half h = __float2half(f);
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
static float f16_val(const unsigned char *p) {
    uint16_t b = (uint16_t)(p[0] | (p[1] << 8));
    __half h;
    memcpy(&h, &b, 2);
    return __half2float(h);
}

// One block's 256 values, as ggml's dequantize_row_q2_K reads them.
static void dequant(const unsigned char *b, float *out) {
    const float d = f16_val(b + 80), dmin = f16_val(b + 82);
    for (int e = 0; e < 256; e++) {
        const int n = e / 128, r = e % 128, j = r / 32, w = (r % 32) / 16, l = r % 16;
        const unsigned char sc = b[n * 8 + j * 2 + w];
        const int code = (b[16 + n * 32 + l + 16 * w] >> (2 * j)) & 3;
        out[e] = d * (float)(sc & 15) * (float)code - dmin * (float)(sc >> 4);
    }
}

int main(int argc, char **argv) {
    const int questions = argc > 1 ? atoi(argv[1]) : 16;
    const int rows = argc > 2 ? atoi(argv[2]) : 40;
    const int sections = argc > 3 ? atoi(argv[3]) : 50;
    const int tokens = argc > 4 ? atoi(argv[4]) : 8192;
    const int iters = argc > 5 ? atoi(argv[5]) : 20;
    const int heads = 2, page = 5376, seg_pages = 32;
    const int pages = (tokens + 31) / 32;

    // Each question reads its own `sections` sections, distinct from the rest.
    const int n_sec = questions * sections;
    std::vector<unsigned char> host_pages((size_t)n_sec * pages * page, 0);
    for (size_t p = 0; p < (size_t)n_sec * pages; p++) {
        for (int h = 0; h < heads; h++) {
            for (int t = 0; t < 32; t++) {
                unsigned char *b = &host_pages[p * page + (h * 32 + t) * 84];
                for (int i = 0; i < 80; i++) {
                    b[i] = (unsigned char)rnd();
                }
                const uint16_t d = f16_bits(0.01f + 0.05f * (float)((rnd() >> 7) % 100) / 100.0f);
                const uint16_t dm = f16_bits(0.005f + 0.02f * (float)((rnd() >> 9) % 100) / 100.0f);
                b[80] = d & 255;
                b[81] = d >> 8;
                b[82] = dm & 255;
                b[83] = dm >> 8;
            }
        }
    }
    unsigned char *d_pages = upload(host_pages);
    std::vector<unsigned long long> table((size_t)n_sec * pages);
    for (size_t p = 0; p < table.size(); p++) {
        table[p] = (unsigned long long)(d_pages + p * page);
    }
    std::vector<float> queries((size_t)questions * rows * heads * 256);
    for (auto &q : queries) {
        q = frnd() * 4.0f;
    }
    std::vector<int> q_row0(questions), q_rows(questions, rows);
    for (int q = 0; q < questions; q++) {
        q_row0[q] = q * rows;
    }
    std::vector<int> seg_q, seg_page0, seg_pages_v, seg_tokens;
    for (int q = 0; q < questions; q++) {
        for (int s = 0; s < sections; s++) {
            const int sec = q * sections + s;
            for (int f = 0; f < pages; f += seg_pages) {
                const int n = std::min(seg_pages, pages - f);
                seg_q.push_back(q);
                seg_page0.push_back(sec * pages + f);
                seg_pages_v.push_back(n);
                seg_tokens.push_back(std::min(tokens, (f + n) * 32) - f * 32);
            }
        }
    }
    const int n_segs = (int)seg_q.size();
    unsigned long long *d_table = upload(table);
    float *d_q = upload(queries);
    int *d_row0 = upload(q_row0), *d_rows = upload(q_rows);
    int *d_sq = upload(seg_q), *d_sp0 = upload(seg_page0), *d_spg = upload(seg_pages_v),
        *d_stk = upload(seg_tokens);
    const size_t out_n = (size_t)n_segs * heads * FQ_QMAX * (1 + FQ_TEMPS);
    float *d_out = nullptr;
    CHECK(cudaMalloc(&d_out, out_n * sizeof(float)));
    const float temps[5] = {1, 2, 4, 8, 16};

    cudaFuncAttributes a;
    CHECK(cudaFuncGetAttributes(&a, prov_fq_kernel));
    printf("prov_fq_kernel: %d registers, %zu B local, %zu B static shared\n", a.numRegs,
           a.localSizeBytes, a.sharedSizeBytes);

    auto launch = [&]() {
        const int rc = run_prov_forward_q2k(d_table, d_q, heads * 256, d_row0, d_rows, rows, d_sq,
                                            d_sp0, d_spg, d_stk, n_segs, heads, 1.0f / 16.0f,
                                            d_out, nullptr);
        if (rc != 0) {
            fprintf(stderr, "launch returned %d\n", rc);
            exit(1);
        }
    };
    launch();
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0));
    CHECK(cudaEventCreate(&e1));
    float best = 1e30f;
    for (int i = 0; i < iters; i++) {
        CHECK(cudaEventRecord(e0));
        launch();
        CHECK(cudaEventRecord(e1));
        CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, ms);
    }
    const double pair_tokens = (double)questions * sections * tokens;
    printf("%d questions × %d rows, %d sections each of %d tokens: %d segments\n", questions, rows,
           sections, tokens, n_segs);
    printf("best of %d: %.3f ms; %.2f G pair-tokens/s, %.1f T MAC/s, K read %.1f GB/s\n", iters,
           best, pair_tokens / best / 1e6, pair_tokens * rows * heads * 256 / best / 1e9,
           pair_tokens * heads * 84 / best / 1e6);

    // A sample of (segment, head, row) partials against the host, in what a
    // ranking reads: the largest logit, and each temperature's log-sum-exp
    // `m + ln(Σ) / T` — both in logit units. The query goes in at half
    // precision, an error of order 10⁻³ logits at these magnitudes (|q| ≤ 4, so
    // |q · k| / 16 reaches ±40).
    std::vector<float> out(out_n);
    CHECK(cudaMemcpy(out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int k = 0; k < 24; k++) {
        const int s = (int)(rnd() % n_segs), h = (int)(rnd() % heads), r = (int)(rnd() % rows);
        const int q = seg_q[s];
        const float *qv = &queries[((size_t)(q_row0[q] + r) * heads + h) * 256];
        std::vector<float> xs;
        float kv[256];
        for (int p = 0; p < seg_pages_v[s]; p++) {
            const unsigned char *pg = &host_pages[(size_t)(seg_page0[s] + p) * page];
            for (int t = 0; t < 32 && p * 32 + t < seg_tokens[s]; t++) {
                dequant(pg + (h * 32 + t) * 84, kv);
                float x = 0;
                for (int d = 0; d < 256; d++) {
                    x += qv[d] * kv[d];
                }
                xs.push_back(x / 16.0f);
            }
        }
        float m = -INFINITY;
        for (float x : xs) {
            m = std::max(m, x);
        }
        const float *o = &out[(((size_t)s * heads + h) * FQ_QMAX + r) * (1 + FQ_TEMPS)];
        worst = std::max(worst, (double)fabsf(o[0] - m));
        for (int t = 0; t < 5; t++) {
            double want = 0;
            for (float x : xs) {
                want += exp((double)temps[t] * (x - m));
            }
            const double have_lse = o[0] + log((double)o[1 + t]) / temps[t];
            const double want_lse = m + log(want) / temps[t];
            worst = std::max(worst, fabs(have_lse - want_lse));
        }
    }
    printf("sampled partials: worst logit difference %.2e %s\n", worst,
           worst < 5e-3 ? "(ok)" : "(WRONG)");
    return worst < 5e-3 ? 0 : 2;
}
