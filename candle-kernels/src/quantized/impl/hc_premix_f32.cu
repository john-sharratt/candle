// =============================================================================
// HYPER-CONNECTION PRE-MIX, FUSED (decode width)
// =============================================================================
// The norm, the stacked down projection, the SiLU'd up projection and the stream
// collapse of one hyper-connection module in a single cooperative launch — see
// `../hc_premix.cuh` for the schedule. Q8_KO weights, F32 operands, up to
// HC_PREMIX_MAX_ROWS rows. The host asks `hc_premix_plan` once, when a module is
// built, whether its geometry fits this device; a module that does not runs the
// separate chain at every width.
// =============================================================================

#define Y_TYPE_F32

#include "kernel_instantiate.cuh"
#include "common.cuh"
#include "../matmul_status.cuh"
#include "../loader/q8_K.cuh"
#include "../hc_premix.cuh"

#include <atomic>

// One block per SM is what the schedule is built for: a role's weights sit in its registers
// (ChunkRegs) for the whole launch, and the grid is a few blocks short of the card.
extern "C" __global__ void __launch_bounds__(grouped_tc::hc_premix::THREADS, 1)
    hc_premix_hc4(const HcPremixArgs a) {
    grouped_tc::hc_premix::premix<4>(a);
}

namespace {

// The launch's shared memory and grid for a geometry, or false when the kernel cannot run it:
// an uninstantiated stream count, a width the tiling does not divide, or more tiles of `mixed`
// than the sync words count.
bool hc_premix_geometry(int hc, int d, int nd, int r, int* smem, int* grid) {
    if (hc != 4 || d <= 0 || d % 128 != 0 || nd <= 0 || nd % 32 != 0 || r <= 0 || r % 128 != 0
        || r / 128 > HC_PREMIX_MAX_UP_KT || d / 128 > HC_PREMIX_MAX_TILES || nd < r) {
        return false;
    }
    const int down = grouped_tc::hc_premix::down_smem_bytes(hc, d);
    const int up = grouped_tc::hc_premix::up_smem_bytes(r);
    *smem = down > up ? down : up;
    *grid = nd / 8 + d / HC_PREMIX_UP_COLS;
    return true;
}

std::atomic<bool> hc_premix_smem_opted{false};

// Opt the kernel into the device's per-block shared-memory maximum, once.
cudaError_t hc_premix_opt_in() {
    if (hc_premix_smem_opted.load(std::memory_order_acquire)) {
        return cudaSuccess;
    }
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    int optin = 0;
    e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (e != cudaSuccess) return e;
    // The opt-in bounds static and dynamic shared memory together.
    cudaFuncAttributes fa;
    e = cudaFuncGetAttributes(&fa, (const void*)hc_premix_hc4);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute((const void*)hc_premix_hc4,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             optin - (int)fa.sharedSizeBytes);
    if (e != cudaSuccess) return e;
    hc_premix_smem_opted.store(true, std::memory_order_release);
    return cudaSuccess;
}

} // namespace

// Whether a module of this geometry runs fused on the current device: the kernel is
// instantiated for it, its shared memory fits the per-block opt-in, the device launches
// cooperatively, and the whole grid is resident at once (the phases wait on each other).
// QMM_OK if so, QMM_BAD_SPLIT if not, QMM_LAUNCH_FAILED if a query failed.
extern "C" int hc_premix_plan(int32_t hc, int32_t d, int32_t nd, int32_t r) {
    int smem = 0;
    int grid = 0;
    if (!hc_premix_geometry(hc, d, nd, r, &smem, &grid)) {
        return QMM_BAD_SPLIT;
    }
    int dev = 0;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: cudaGetDevice");
    }
    int coop = 0, sms = 0, optin = 0;
    if (const cudaError_t e = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
        e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: cooperative attribute");
    }
    if (const cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: SM count");
    }
    if (const cudaError_t e =
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: shared memory opt-in");
    }
    cudaFuncAttributes fa;
    if (const cudaError_t e = cudaFuncGetAttributes(&fa, (const void*)hc_premix_hc4);
        e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: cudaFuncGetAttributes");
    }
    if (!coop || smem + (int)fa.sharedSizeBytes > optin) {
        return QMM_BAD_SPLIT;
    }
    if (const cudaError_t e = hc_premix_opt_in(); e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: cudaFuncSetAttribute");
    }
    int per_sm = 0;
    if (const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, (const void*)hc_premix_hc4, grouped_tc::hc_premix::THREADS, (size_t)smem);
        e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: occupancy");
    }
    return grid <= per_sm * sms ? QMM_OK : QMM_BAD_SPLIT;
}

// The fused pre-mix of `m` rows. `xn_q8`, `rs` and `sync` are the stream's scratch
// (`sync` zero on entry; the launch returns it to zero). `mixed_q8` may be null.
extern "C" int run_hc_premix(
    const float* x, const float* gain, const void* down_w, const void* up_w,
    float* proj, float* mixed, void* mixed_q8, void* xn_q8, float* rs, unsigned int* sync,
    int32_t m, int32_t hc, int32_t d, int32_t nd, int32_t r, float eps, int32_t sum_norm,
    void* stream) {
    int smem = 0;
    int grid = 0;
    if (m < 1 || m > HC_PREMIX_MAX_ROWS || !hc_premix_geometry(hc, d, nd, r, &smem, &grid)) {
        return QMM_BAD_SPLIT;
    }
    if (const cudaError_t e = hc_premix_opt_in(); e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: cudaFuncSetAttribute");
    }
    HcPremixArgs a;
    a.x = x;
    a.gain = gain;
    a.down_w = down_w;
    a.up_w = up_w;
    a.proj = proj;
    a.mixed = mixed;
    a.mixed_q8 = reinterpret_cast<uint8_t*>(mixed_q8);
    a.xn_q8 = reinterpret_cast<uint8_t*>(xn_q8);
    a.rs = rs;
    a.sync = sync;
    a.m = m;
    a.d = d;
    a.nd = nd;
    a.r = r;
    a.down_blocks = nd / 8;
    a.up_blocks = d / HC_PREMIX_UP_COLS;
    a.eps = eps;
    a.sum_norm = sum_norm;

    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid, 1, 1);
    cfg.blockDim = dim3(grouped_tc::hc_premix::THREADS, 1, 1);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    void* args[] = {(void*)&a};
    if (const cudaError_t e = cudaLaunchKernelExC(&cfg, (const void*)hc_premix_hc4, args);
        e != cudaSuccess) {
        return qmm_launch_failed(e, "hc premix: launch");
    }
    return QMM_OK;
}
