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
//   Q5_0   — {f16 scale | u32 high-bits | 16 low-nibble bytes} per 32 elems, 22
//            bytes/block. The Qwen4-35B Uncensored Q4_K_M table is 128 wide
//            (4 blocks, 88 bytes/row).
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
#define PLE_Q5_0_BLOCK_BYTES 22

// Row stride is `n_blocks * block_bytes`, always even (block_bytes 34/22 are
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

// Q5_0, mirroring ggml `dequantize_row_q5_0`: per 32-block, an f16 scale `d`, a
// u32 `qh` of one high (5th) bit per element, and 16 bytes `qs` of low nibbles
// (two per byte). For output position p in a block, the low nibble is
// `qs[p] & 0x0F` for p<16 and `qs[p-16] >> 4` for p>=16, the 5th bit is bit p of
// `qh`, and the value is `(nibble | (bit<<4) - 16) * d`. `qh` sits at a 2-byte
// (not 4-byte) offset, so it is read byte-wise.
extern "C" __global__ void ple_dequant_q5_0_kernel(
    const uint8_t* __restrict__ records, // [n_rows, n_elems/32 * 22]
    float* __restrict__ out,             // [n_rows, n_elems]
    int n_rows,
    int n_elems)
{
    const int row = blockIdx.x;
    const int t = threadIdx.x; // 0..n_elems-1 (blockDim.x == n_elems)
    if (row >= n_rows) return;
    const int n_blocks = n_elems / PLE_BLOCK_ELEMS;
    const size_t row_bytes = (size_t)n_blocks * PLE_Q5_0_BLOCK_BYTES;
    const uint8_t* r = records + (size_t)row * row_bytes;
    const int blk = t >> 5; // t / 32
    const int p = t & 31;   // within-block position 0..31
    const uint8_t* b = r + (size_t)blk * PLE_Q5_0_BLOCK_BYTES;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) |
                        ((uint32_t)b[4] << 16) | ((uint32_t)b[5] << 24);
    const uint8_t* qs = b + 6;
    const uint8_t lo = (p < 16) ? (qs[p] & 0x0F) : (qs[p - 16] >> 4);
    const int32_t hi = (int32_t)((qh >> p) & 1u) << 4;
    const int32_t q = ((int32_t)lo | hi) - 16;
    out[(size_t)row * n_elems + t] = static_cast<float>(q) * d;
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

extern "C" void run_ple_dequant_q5_0(
    const uint8_t* records,
    float* out,
    int n_rows,
    int n_elems,
    void* stream)
{
    if (n_rows <= 0 || n_elems <= 0) return;
    ple_dequant_q5_0_kernel<<<n_rows, n_elems, 0, (cudaStream_t)stream>>>(
        records, out, n_rows, n_elems);
}
