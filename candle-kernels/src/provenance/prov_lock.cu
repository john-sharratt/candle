// Phase locks, passes 3 and 4: the filter, the threshold and the runs
// (docs/provenance_selection_v2.md §5.3–§5.6), over the pair matrix
// `bdp_v2_pairs` wrote: `z[slot · n_q + i]`, a section `s` the slots
// `[sec_slot[s], sec_slot[s] + sec_len[s])` in token order.
//
//  * FILTER: at a pair at least 3 from every edge of its section's matrix,
//    f = max(0, (D − A) / 7), D the 7 pairs on its diagonal and A on its
//    anti-diagonal, each added from −3 to +3; elsewhere 0. Interior pairs
//    fill the pool's histogram (1024 bins of 1/64 over [0, 16)), and each
//    section keeps its peak as one 64-bit word: the order-preserving word of
//    f above, and below it the complement of the pair's row-order index
//    (question token · n_t + section token), so the largest f wins and a tie
//    goes to the first pair in row order.
//  * THETA: the lower edge of the bin where the count from the bottom first
//    reaches 99% of the interior pairs, never 0.
//  * RUNS: one thread a diagonal of a section's matrix — its locked runs
//    (f ≥ θ), the longest, the count of 8 or more, and the run through the
//    section's peak.
//
// The same arithmetic in the same order as `sig_v2::locks_ref`, every
// rounding explicit, so the two agree exactly.

#include <cstdint>
#include <cuda_runtime.h>

#include "bdp_v2_chunk.cuh"

#define LOCK_HALF 3
#define LOCK_LONG 8
#define LOCK_BINS 1024
#define LOCK_BINS_PER_UNIT 64.0f

__global__ void prov_lock_filter_kernel(
    const float *__restrict__ z,
    const int *__restrict__ sec_slot,
    const int *__restrict__ sec_len,
    int n_q,
    float *__restrict__ f_out,
    unsigned int *__restrict__ hist,
    unsigned long long *__restrict__ sec_peak)
{
    const int s = blockIdx.y;
    const int n_t = sec_len[s];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_t * n_q) {
        return;
    }
    const int t = idx / n_q;
    const int i = idx % n_q;
    const size_t base = (size_t)sec_slot[s] * n_q;
    float f = 0.0f;
    const bool inner = t >= LOCK_HALF && t + LOCK_HALF < n_t && i >= LOCK_HALF &&
                       i + LOCK_HALF < n_q;
    if (inner) {
        float d = 0.0f, a = 0.0f;
        for (int k = 0; k <= 2 * LOCK_HALF; k++) {
            d = __fadd_rn(d, z[base + (size_t)(t + k - LOCK_HALF) * n_q + (i + k - LOCK_HALF)]);
            a = __fadd_rn(a, z[base + (size_t)(t + LOCK_HALF - k) * n_q + (i + k - LOCK_HALF)]);
        }
        f = fmaxf(__fdiv_rn(__fsub_rn(d, a), 7.0f), 0.0f);
        const int b = (int)__fmul_rn(f, LOCK_BINS_PER_UNIT);
        atomicAdd(&hist[b < LOCK_BINS - 1 ? b : LOCK_BINS - 1], 1u);
        if (f > 0.0f) {
            const unsigned int order = (unsigned int)i * (unsigned int)n_t + (unsigned int)t;
            const unsigned long long word =
                ((unsigned long long)bdp2_fenc(f) << 32) | (unsigned long long)(0xFFFFFFFFu - order);
            atomicMax(&sec_peak[s], word);
        }
    }
    f_out[base + (size_t)t * n_q + i] = f;
}

__global__ void prov_lock_theta_kernel(const unsigned int *__restrict__ hist,
                                       float *__restrict__ theta) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    unsigned long long total = 0ull;
    for (int b = 0; b < LOCK_BINS; b++) {
        total += hist[b];
    }
    const unsigned long long need = (unsigned long long)ceil((double)total * 0.99);
    float th = 1.17549435e-38f; // the least normal float: never 0
    unsigned long long run = 0ull;
    for (int b = 0; b < LOCK_BINS && total > 0; b++) {
        run += hist[b];
        if (run >= need) {
            const float edge = (float)b / LOCK_BINS_PER_UNIT;
            th = edge > th ? edge : th;
            break;
        }
    }
    *theta = th;
}

__global__ void prov_lock_runs_kernel(
    const float *__restrict__ f,
    const int *__restrict__ sec_slot,
    const int *__restrict__ sec_len,
    int n_q,
    const float *__restrict__ theta_in,
    const unsigned long long *__restrict__ sec_peak,
    unsigned int *__restrict__ run_at_peak,
    unsigned int *__restrict__ longest,
    unsigned int *__restrict__ long_runs)
{
    const int s = blockIdx.y;
    const int n_t = sec_len[s];
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_t + n_q - 1) {
        return;
    }
    const int off = d - (n_q - 1); // t − i
    const size_t base = (size_t)sec_slot[s] * n_q;
    const float theta = *theta_in;
    const unsigned long long peak = sec_peak[s];
    int pi = -1, pt = -1;
    if (peak != 0ull) {
        const unsigned int order = 0xFFFFFFFFu - (unsigned int)(peak & 0xFFFFFFFFull);
        pi = (int)(order / (unsigned int)n_t);
        pt = (int)(order % (unsigned int)n_t);
    }
    unsigned int best = 0u, lng = 0u, at_peak = 0u, run = 0u;
    int start = 0;
    int i = off < 0 ? -off : 0;
    for (;; i++) {
        const int t = i + off;
        const bool in = i < n_q && t < n_t;
        const bool on = in && f[base + (size_t)t * n_q + i] >= theta;
        if (on) {
            if (run == 0u) {
                start = i;
            }
            run++;
        } else {
            if (run > 0u) {
                best = run > best ? run : best;
                lng += run >= LOCK_LONG ? 1u : 0u;
                if (pt - pi == off && pi >= start && pi < start + (int)run) {
                    at_peak = run;
                }
            }
            run = 0u;
            if (!in) {
                break;
            }
        }
    }
    if (best > 0u) {
        atomicMax(&longest[s], best);
    }
    if (lng > 0u) {
        atomicAdd(&long_runs[s], lng);
    }
    if (at_peak > 0u) {
        run_at_peak[s] = at_peak;
    }
}

// The three passes over `n_sections` sections of up to `max_len` tokens.
// The outputs `hist` (1024), `sec_peak`, `run_at_peak`, `longest` and
// `long_runs` (n_sections each) are accumulators the caller zeroes; `f_out`
// is written whole; `theta` receives θ. Returns 0, or the negated cudaError.
extern "C" int run_prov_lock(
    const float *z,
    const int *sec_slot,
    const int *sec_len,
    int n_sections,
    int max_len,
    int n_q,
    float *f_out,
    unsigned int *hist,
    float *theta,
    unsigned long long *sec_peak,
    unsigned int *run_at_peak,
    unsigned int *longest,
    unsigned int *long_runs,
    void *stream)
{
    if (n_sections <= 0 || max_len <= 0 || n_q <= 0) {
        return 1;
    }
    cudaStream_t s = (cudaStream_t)stream;
    (void)cudaGetLastError();
    const dim3 fgrid((max_len * n_q + 255) / 256, n_sections);
    prov_lock_filter_kernel<<<fgrid, 256, 0, s>>>(z, sec_slot, sec_len, n_q, f_out, hist,
                                                  sec_peak);
    prov_lock_theta_kernel<<<1, 32, 0, s>>>(hist, theta);
    const dim3 rgrid((max_len + n_q - 1 + 255) / 256, n_sections);
    prov_lock_runs_kernel<<<rgrid, 256, 0, s>>>(f_out, sec_slot, sec_len, n_q, theta, sec_peak,
                                                run_at_peak, longest, long_runs);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -(int)err;
}
