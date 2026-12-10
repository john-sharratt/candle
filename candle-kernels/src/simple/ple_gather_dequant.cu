// =============================================================================
// PLE ROW DEQUANT — gathered quantized records → F32 on the card
// =============================================================================
// The n-gram table's gathered rows travel to the device in their on-disk
// quantized form and are widened device-side, so only the quantized record
// crosses PCIe (§0.1), never the F32 row. Two on-disk formats are supported,
// one kernel each, selected by the table's dtype:
//
//   Q8_0   — {f16 scale | 32×i8} per 32 elems, 34 bytes/block. The AntiLoop /
//            Flash-Next table is 160 wide (5 blocks, 170 bytes/row).
//   IQ4_NL — {f16 scale | 16 nibbles} per 32 elems, 18 bytes/block, each nibble
//            indexing the fixed `kvalues_iq4nl` codebook. The Qwen4-35B table is
//            128 wide (4 blocks, 72 bytes/row).
//
// Both are one thread per output element, blockDim.x == n_elems (a multiple of
// 32). The whole forward gathers 16 rows per token, so the launch is
// latency-bound and deliberately simple. The row width is a runtime argument so
// one kernel serves every table width the format allows.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define PLE_BLOCK_ELEMS 32
#define PLE_Q8_BLOCK_BYTES 34
#define PLE_IQ4NL_BLOCK_BYTES 18

// ggml `kvalues_iq4nl`, verbatim: the IQ4_NL non-linear codebook (asymmetric,
// -127..113). A nibble decodes to `d * kvalues[nibble]`.
__constant__ int8_t ple_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Row stride is `n_blocks * block_bytes`, always even (block_bytes 34/18 are
// even), so every block's f16 scale load is 2-byte aligned off an aligned upload.
extern "C" __global__ void ple_dequant_q8_kernel(
    const uint8_t* __restrict__ records, // [n_rows, n_elems/32 * 34]
    float* __restrict__ out,             // [n_rows, n_elems]
    int n_rows,
    int n_elems)
{
    const int row = blockIdx.x;
    const int t = threadIdx.x; // 0..n_elems-1 (blockDim.x == n_elems)
    if (row >= n_rows) return;
    const int n_blocks = n_elems / PLE_BLOCK_ELEMS;
    const size_t row_bytes = (size_t)n_blocks * PLE_Q8_BLOCK_BYTES;
    const uint8_t* r = records + (size_t)row * row_bytes;
    const int blk = t >> 5; // t / 32
    const int i = t & 31;   // t % 32
    const uint8_t* b = r + (size_t)blk * PLE_Q8_BLOCK_BYTES;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const int8_t q = static_cast<int8_t>(b[2 + i]);
    out[(size_t)row * n_elems + t] = d * static_cast<float>(q);
}

// IQ4_NL split-half layout, mirroring ggml `dequantize_row_iq4_nl`: within a
// 32-block, positions 0..15 take the low nibble of qs[p], positions 16..31 take
// the high nibble of qs[p-16]. Each value is `d * kvalues_iq4nl[nibble]`.
extern "C" __global__ void ple_dequant_iq4nl_kernel(
    const uint8_t* __restrict__ records, // [n_rows, n_elems/32 * 18]
    float* __restrict__ out,             // [n_rows, n_elems]
    int n_rows,
    int n_elems)
{
    const int row = blockIdx.x;
    const int t = threadIdx.x; // 0..n_elems-1 (blockDim.x == n_elems)
    if (row >= n_rows) return;
    const int n_blocks = n_elems / PLE_BLOCK_ELEMS;
    const size_t row_bytes = (size_t)n_blocks * PLE_IQ4NL_BLOCK_BYTES;
    const uint8_t* r = records + (size_t)row * row_bytes;
    const int blk = t >> 5; // t / 32
    const int p = t & 31;   // within-block position 0..31
    const uint8_t* b = r + (size_t)blk * PLE_IQ4NL_BLOCK_BYTES;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const uint8_t* qs = b + 2;
    const int nib = (p < 16) ? (qs[p] & 0x0F) : (qs[p - 16] >> 4);
    out[(size_t)row * n_elems + t] = d * static_cast<float>(ple_kvalues_iq4nl[nib]);
}

extern "C" void run_ple_dequant_q8(
    const uint8_t* records,
    float* out,
    int n_rows,
    int n_elems,
    void* stream)
{
    if (n_rows <= 0 || n_elems <= 0) return;
    ple_dequant_q8_kernel<<<n_rows, n_elems, 0, (cudaStream_t)stream>>>(
        records, out, n_rows, n_elems);
}

extern "C" void run_ple_dequant_iq4nl(
    const uint8_t* records,
    float* out,
    int n_rows,
    int n_elems,
    void* stream)
{
    if (n_rows <= 0 || n_elems <= 0) return;
    ple_dequant_iq4nl_kernel<<<n_rows, n_elems, 0, (cudaStream_t)stream>>>(
        records, out, n_rows, n_elems);
}
