// =============================================================================
// prov_probe_rows — a live probe's int8 rows for the version-2 scan, read in
// place from its R16 blocks (docs/provenance_selection_v2.md §3.2, §9.2)
// =============================================================================
//
// A JOB is one block (CHUNK_SIZE tokens) of one signed layer, as in
// `prov_sig_layer.cu`: its `n_kv_head × n_palette` R16 K-chunk pointers,
// `[head][palette]`. `value_off` picks what is read: 0 for K, 64 for Q, each
// at `ptr + d·128 + value_off + token·2` (f16), kernel dim `band·sub + d`.
//
// The jobs of one block's three layers write the same tokens' rows: a job's
// output block is `job_block[job]`, its layer `job_table[job]`. For every
// token t of the job, with T = job_block[job]·CHUNK_SIZE + t, it writes per head:
//   rows[T·row_stride + layer·head_dim·n_kv_head + head·head_dim + place]
//        int8, x rounded half away from zero to the head's step, clamped to ±127
//   scales[T·row_scales + layer·n_kv_head + head]   f32
// The step is the head's largest |x| over its ordinary dims ÷ 127; a dim
// flagged massive (`massive[table·head_dim + dim]`) is left out of it and
// saturates. A head of zeros has step 0 and a row of zeros.
//
// Bit for bit with `sig_v2::probe::live_rows`: the max is exact, the step and
// each quotient correctly rounded divisions, the rounding half away from zero.
//
// GRID: n_jobs CTAs.  BLOCK: (CHUNK_SIZE, n_kv_head·n_palette).
// =============================================================================

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "blocks.cuh"

#define PPR_HEADS 2
#define PPR_BANDS 4

__global__ void prov_probe_rows_kernel(
    const int64_t* __restrict__ q_ptrs,
    const uint16_t* __restrict__ place_of,
    const uint8_t* __restrict__ massive,
    const uint8_t* __restrict__ job_table,
    const int* __restrict__ job_block,
    int8_t* __restrict__ rows,
    float* __restrict__ scales,
    int head_dim,
    int sub,
    int value_off,
    int row_stride,
    int row_scales
) {
    const int job = blockIdx.x;
    const int token = threadIdx.x;
    const int band_ix = threadIdx.y;
    const int head = band_ix / PPR_BANDS;
    const int band = band_ix % PPR_BANDS;
    const int table = job_table[job];

    __shared__ float sh_top[PPR_HEADS][PPR_BANDS][CHUNK_SIZE];

    const int64_t base = q_ptrs[(int64_t)job * blockDim.y + band_ix];
    const uint8_t* mass = massive + (size_t)table * head_dim;
    float top = 0.0f;
    for (int d = 0; d < sub; d++) {
        const float x = __half2float(
            *(const __half*)(base + (int64_t)d * 128 + value_off + (int64_t)token * 2));
        if (!mass[band * sub + d]) {
            top = fmaxf(top, fabsf(x));
        }
    }
    sh_top[head][band][token] = top;
    __syncthreads();

    float head_top = 0.0f;
    for (int b = 0; b < PPR_BANDS; b++) {
        head_top = fmaxf(head_top, sh_top[head][b][token]);
    }
    const float step = __fdiv_rn(head_top, 127.0f);
    const size_t t_global = (size_t)job_block[job] * CHUNK_SIZE + token;
    int8_t* row = rows + t_global * row_stride + (size_t)table * head_dim * PPR_HEADS +
                  (size_t)head * head_dim;
    const uint16_t* places = place_of + (size_t)table * head_dim;
    for (int d = 0; d < sub; d++) {
        const int dim = band * sub + d;
        int8_t v = 0;
        if (head_top > 0.0f) {
            const float x = __half2float(
                *(const __half*)(base + (int64_t)d * 128 + value_off + (int64_t)token * 2));
            const float r = roundf(__fdiv_rn(x, step));
            v = (int8_t)fminf(fmaxf(r, -127.0f), 127.0f);
        }
        row[places[dim]] = v;
    }
    if (band == 0) {
        scales[t_global * row_scales + (size_t)table * PPR_HEADS + head] =
            head_top > 0.0f ? step : 0.0f;
    }
}

// Returns 0 on launch, 1 when the geometry is not one the kernel holds.
extern "C" int run_prov_probe_rows(
    const int64_t* q_ptrs,
    const uint16_t* place_of,
    const uint8_t* massive,
    const uint8_t* job_table,
    const int* job_block,
    int8_t* rows,
    float* scales,
    int n_jobs,
    int n_kv_head,
    int n_palette,
    int head_dim,
    int value_off,
    int row_stride,
    int row_scales,
    cudaStream_t stream
) {
    if (n_jobs <= 0 || n_kv_head != PPR_HEADS || n_palette != PPR_BANDS || head_dim <= 0 ||
        head_dim % n_palette != 0 || head_dim / n_palette > 64 ||
        (value_off != 0 && value_off != 64)) {
        return 1;
    }
    dim3 block(CHUNK_SIZE, n_kv_head * n_palette);
    prov_probe_rows_kernel<<<n_jobs, block, 0, stream>>>(
        q_ptrs, place_of, massive, job_table, job_block, rows, scales, head_dim,
        head_dim / n_palette,
        value_off, row_stride, row_scales);
    return 0;
}
