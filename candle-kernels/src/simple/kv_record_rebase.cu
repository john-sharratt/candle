// =============================================================================
// kv_record_rebase — follow whole arenas that moved, in every resident KvHead record
// =============================================================================
//
// A record names each of its bands by absolute address. When an arena's bytes move to
// another region whole, every band in it keeps its slot and only the arena's base
// changes, so the same difference is owed to every address that lay inside it. This
// walks the record arenas and adds it in place.
//
//   Grid:  (min(slots * heads / 256, 8 * SM), 1, 1)
//   Block: (256, 1, 1), a thread per record head
//
// **Every slot of every record arena is read, live or free.** A free slot's bytes are
// whatever its last tenant left; an address there is rewritten the same way and read by
// nobody, and the slot is filled whole before it is next named.
//
// **Each address is looked up once, against the bases as they stood before the move**,
// so an arena that moved into ground another arena left cannot be followed twice.
//
// The record layout is `kv_record_fill.cu`'s: per head, at h * (HD/2 + NP*26), the
// 2 * NP band addresses stand together at +HD/2.

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define KVREB_THREADS 256

// One arena that moved. Ascending by `from`, and no two overlap.
struct KvRebase {
    uint64_t from;   // the arena's base before the move
    int64_t delta;   // its base after, less `from`
};
static_assert(sizeof(KvRebase) == 2 * 8, "KvRebase must be 2 int64 words");
static_assert(offsetof(KvRebase, from) == 0, "from is word 0");
static_assert(offsetof(KvRebase, delta) == 8, "delta is word 1");

extern "C" __global__ __launch_bounds__(KVREB_THREADS) void kv_record_rebase_kernel(
    const uint64_t* __restrict__ arenas,   // [n_arenas] record arenas' bases
    const KvRebase* __restrict__ moved,    // [n_moved]
    int n_arenas,
    int n_moved,
    int slots,        // record slots an arena holds
    int stride,       // bytes between them
    uint64_t extent,  // bytes an arena spans from its base
    int n_kv_head,
    int head_dim,
    int n_palette)
{
    const int head_sz = head_dim / 2 + n_palette * 26;
    const int64_t per_arena = (int64_t)slots * n_kv_head;
    const int64_t total = per_arena * n_arenas;
    const int64_t step = (int64_t)gridDim.x * blockDim.x;

    for (int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += step) {
        const int a = (int)(t / per_arena);
        const int64_t in = t - (int64_t)a * per_arena;
        const int64_t slot = in / n_kv_head;
        const int h = (int)(in - slot * n_kv_head);
        uint64_t* ptrs = reinterpret_cast<uint64_t*>(
            arenas[a] + slot * stride + h * head_sz + head_dim / 2);
        for (int p = 0; p < 2 * n_palette; ++p) {
            const uint64_t at = ptrs[p];
            if (at < moved[0].from) continue;
            // The last arena whose base is at or below the address.
            int lo = 0, hi = n_moved - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (moved[mid].from <= at) lo = mid; else hi = mid - 1;
            }
            if (at - moved[lo].from < extent) ptrs[p] = at + moved[lo].delta;
        }
    }
}

extern "C" void run_kv_record_rebase(const uint64_t* arenas, const void* moved, int n_arenas,
                                     int n_moved, int slots, int stride, uint64_t extent,
                                     int n_kv_head, int head_dim, int n_palette,
                                     cudaStream_t stream) {
    if (n_arenas <= 0 || n_moved <= 0 || slots <= 0) return;
    // The addresses are 8-byte loads and stores: the same precondition as the fill.
    if ((head_dim % 16) != 0 || ((head_dim / 2 + n_palette * 26) % 8) != 0) return;
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
        sms = 32;
    }
    const int64_t work = (int64_t)n_arenas * slots * n_kv_head;
    const int64_t by_work = (work + KVREB_THREADS - 1) / KVREB_THREADS;
    const int64_t cap = (int64_t)sms * 8;
    kv_record_rebase_kernel<<<(int)(by_work < cap ? by_work : cap), KVREB_THREADS, 0, stream>>>(
        arenas, reinterpret_cast<const KvRebase*>(moved), n_arenas, n_moved, slots, stride, extent,
        n_kv_head, head_dim, n_palette);
}
