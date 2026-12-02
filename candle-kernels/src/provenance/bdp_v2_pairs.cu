// Phase locks, pass 2: the pair matrix (docs/provenance_selection_v2.md §5.2,
// §5.6). Every (question token, pool token) pair's standardised,
// layer-weighted reading
//
//   z(i, t) = Σ_l w_l · (acc_l(i, t) − μ_l) / σ_l,
//
// over the layers with w_l ≠ 0, written token-major: `z_out[slot · n_q + i]`
// for every scanned slot. The chunk, operands and MMA are the shape scan's
// (`bdp_v2_chunk.cuh`); a CTA runs each weighed layer over its chunk in turn
// and adds into a shared tile, so each element is the reference's
// (`sig_v2::locks_ref::pairs`) operation for operation.

#include <cstdint>
#include <cuda_runtime.h>

#include "bdp_v2_chunk.cuh"

struct V2LockLayers {
    float w[3];
    float mu[3];
    float sigma[3];
};

__global__ void __launch_bounds__(256) bdp_v2_pairs_kernel(
    const unsigned int *__restrict__ gallery_case,
    const signed char *__restrict__ probe_rows,
    const unsigned long long *__restrict__ page_ptr,   // [page][3]
    const unsigned int *__restrict__ entry_page,
    const unsigned int *__restrict__ entry_slots,
    V2LockLayers layers,
    int n_slots,
    int n_q,
    int row_stride,
    float *__restrict__ z_out)
{
#if BDP2_DEVICE_OK && defined(__CUDA_ARCH__)
    const int j0 = blockIdx.x * V2_TC;
    if (j0 >= n_slots) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int tq = tid >> 5;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    __shared__ V2Chunk ch;
    __shared__ uint4 sh_afrag[2 * V2_KSTEPS * 32];
    __shared__ float sh_z[V2_QT][V2_TC];

    const int n_qtiles = (n_q + V2_QT - 1) / V2_QT;
    for (int qt = 0; qt < n_qtiles; qt++) {
        const int q0 = qt * V2_QT;
        const int nmb = (n_q - q0) > 16 ? 2 : 1;
        __syncthreads();
        for (int i = tid; i < V2_QT * V2_TC; i += blockDim.x) {
            (&sh_z[0][0])[i] = 0.0f;
        }
        for (int l = 0; l < 3; l++) {
            if (layers.w[l] == 0.0f) {
                continue;
            }
            __syncthreads();
            const int nranks = v2_stage_chunk(ch, j0, l, n_slots, 3, gallery_case, page_ptr,
                                              nullptr, entry_page, entry_slots);
            if (nranks == 0) {
                return;
            }
            unsigned int bfrag[2][V2_KSTEPS][2];
            v2_expand_b(ch, tq, grp, tig, bfrag);
            v2_stage_a(sh_afrag, probe_rows, l, q0, nmb, n_q, row_stride);
            __syncthreads();
            for (int qb = 0; qb < nmb; qb++) {
#pragma unroll
                for (int tile = 0; tile < 2; tile++) {
                    int acc[4] = {0, 0, 0, 0};
                    v2_mma(&sh_afrag[qb * V2_KSTEPS * 32], lane, bfrag[tile], 0, V2_KSTEPS, acc);
#pragma unroll
                    for (int half = 0; half < 2; half++) {
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            const int row = qb * 16 + grp + half * 8;
                            const int n = tq * 16 + tile * 8 + tig * 2 + i;
                            const float s = __fdiv_rn(
                                __fsub_rn((float)acc[half * 2 + i], layers.mu[l]),
                                layers.sigma[l]);
                            sh_z[row][n] = __fadd_rn(sh_z[row][n], __fmul_rn(layers.w[l], s));
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < V2_QT * V2_TC; idx += blockDim.x) {
            const int n = idx / V2_QT;
            const int row = idx % V2_QT;
            const int q = q0 + row;
            const int ce = n >> 5;
            if (q >= n_q || !((ch.entry_slots[ce] >> (n & 31)) & 1u)) {
                continue;
            }
            z_out[(size_t)(j0 + n) * n_q + q] = sh_z[row][n];
        }
    }
#else
    (void)gallery_case; (void)probe_rows; (void)page_ptr; (void)entry_page; (void)entry_slots;
    (void)layers; (void)n_slots; (void)n_q; (void)row_stride; (void)z_out;
#endif
}

// Returns 0 on launch, 1 when the device or geometry cannot run it, or the
// negated cudaError of the launch.
extern "C" int run_bdp_v2_pairs(
    const unsigned int *gallery_case,
    const signed char *probe_rows,
    const unsigned long long *page_ptr,
    const unsigned int *entry_page,
    const unsigned int *entry_slots,
    const float *w,
    const float *mu,
    const float *sigma,
    int n_slots,
    int n_q,
    int row_stride,
    float *z_out,
    void *stream)
{
    if (page_ptr == nullptr || entry_page == nullptr || entry_slots == nullptr || n_slots <= 0 ||
        n_q <= 0 || row_stride <= 0 || row_stride % 16 != 0) {
        return 1;
    }
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        major < 8) {
        return 1;
    }
    V2LockLayers layers;
    for (int l = 0; l < 3; l++) {
        layers.w[l] = w[l];
        layers.mu[l] = mu[l];
        layers.sigma[l] = sigma[l];
    }
    (void)cudaGetLastError();
    bdp_v2_pairs_kernel<<<(n_slots + V2_TC - 1) / V2_TC, 256, 0, (cudaStream_t)stream>>>(
        gallery_case, probe_rows, page_ptr, entry_page, entry_slots, layers, n_slots, n_q,
        row_stride, z_out);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -(int)err;
}
