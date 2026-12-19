// The device scratch the reading adapter's class sums live in for one
// attention launch (docs/kv_reading_adapter.md §3.3): per (row, split) the
// running sum's snapshot at the open run's start, a sum and its max per class,
// the classes present and (prefill) the row's (m, l); per row the merged sums,
// their projections and the correction (`reading_adapter_correct.cuh`), and
// (prefill) the open run a chunked launch carries between key windows.
// Never zeroed: a class sum is written before it is read (its bit in the
// split's mask says so), every split writes its mask, and the correction's
// stages write every entry they read.
//
// Decode takes its scratch from `grow_scratch`, as the split-KV partials do:
// its rows times splits is bounded by the card's SMs, not by the wave. A
// prefill launch's rows scale with the wave, so its scratch is a carve of the
// wave's span the plan priced (`WaveBuffer::ReadingAdapterScratch`), laid out
// by `ra_prefill_carve` exactly as `reading_adapter_scratch_bytes`
// (`candle-nn/src/kv_cache/chunked/wave_plan/reading_adapter_scratch.rs`)
// prices it; its merged sums overwrite the class sums of each row's first
// split, so it holds no `x` and, adding into the output, no `corr`.

#pragma once

#include <stdint.h>

#include "grow_scratch.cuh"
#include "reading_adapter.cuh"
#include "reading_adapter_correct.cuh"

// Each region's alignment in a prefill carve.
#define RA_CARVE_ALIGN 256

template <int HEAD_DIM>
inline bool ra_partial_pool(int64_t rows, int splits, AdapterSel& ad) {
    constexpr int N = 11;
    static void* g[N] = {};
    static size_t cap[N] = {};
    static unsigned long long epoch[N] = {};
    const int64_t row_splits = rows * splits;
    const size_t need[N] = {
        (size_t)(row_splits * HEAD_DIM) * sizeof(float),                     // snap
        (size_t)(row_splits * RA_CLASSES * HEAD_DIM) * sizeof(float),        // acc
        (size_t)(row_splits * RA_CLASSES * RA_SLOTS) * sizeof(float),        // cls_m
        (size_t)row_splits * sizeof(uint32_t),                               // present
        (size_t)(rows * RA_CLASSES * HEAD_DIM) * sizeof(float),              // x
        (size_t)(rows * RA_CLASSES * RA_RANK_MAX) * sizeof(float),           // u
        (size_t)(rows * HEAD_DIM) * sizeof(float),                           // corr
        (size_t)(row_splits * 2) * sizeof(float),                            // ml
        (size_t)(rows * 2) * sizeof(float),                                  // carry
        (size_t)(row_splits * RA_SLOTS) * sizeof(float),                     // snap_m
        (size_t)rows * sizeof(uint32_t),                                     // cls_union
    };
    for (int i = 0; i < N; ++i)
        if (grow_scratch(&g[i], &cap[i], &epoch[i], need[i]) != cudaSuccess) return false;
    ad.snap = (float*)g[0];
    ad.acc = (float*)g[1];
    ad.cls_m = (float*)g[2];
    ad.present = (uint32_t*)g[3];
    ad.x = (float*)g[4];
    ad.u = (float*)g[5];
    ad.corr = (float*)g[6];
    ad.ml = (float*)g[7];
    ad.carry = (float*)g[8];
    ad.snap_m = (float*)g[9];
    ad.cls_union = (uint32_t*)g[10];
    return true;
}

// The bytes of each prefill carve region for `rows` rows over `row_splits`
// row-splits, in the carve's order.
inline void ra_prefill_regions(int64_t rows, int64_t row_splits, int head_dim, int64_t out[9]) {
    out[0] = row_splits * head_dim * 4;                  // snap
    out[1] = row_splits * RA_CLASSES * head_dim * 4;     // acc
    out[2] = row_splits * RA_CLASSES * RA_SLOTS * 4;     // cls_m
    out[3] = row_splits * 4;                             // present
    out[4] = rows * RA_CLASSES * RA_RANK_MAX * 4;        // u
    out[5] = row_splits * 2 * 4;                         // ml
    out[6] = rows * 2 * 4;                               // carry
    out[7] = row_splits * RA_SLOTS * 4;                  // snap_m
    out[8] = rows * 4;                                   // cls_union
}

inline int64_t ra_carve_align(int64_t b) {
    return (b + RA_CARVE_ALIGN - 1) / RA_CARVE_ALIGN * RA_CARVE_ALIGN;
}

// The carve a prefill launch of `rows` rows in `splits` splits needs.
inline int64_t ra_prefill_bytes(int64_t rows, int splits, int head_dim) {
    int64_t r[9];
    ra_prefill_regions(rows, rows * splits, head_dim, r);
    int64_t total = 0;
    for (int i = 0; i < 9; ++i) total += ra_carve_align(r[i]);
    return total;
}

// Lay a prefill launch's scratch over `base` (`bytes` long, from the wave's
// span): false when the launch does not fit it.
inline bool ra_prefill_carve(uint8_t* base, int64_t bytes, int64_t rows, int splits, int head_dim,
                             AdapterSel& ad) {
    if (base == nullptr || ra_prefill_bytes(rows, splits, head_dim) > bytes) return false;
    int64_t r[9];
    ra_prefill_regions(rows, rows * splits, head_dim, r);
    void* at[9];
    int64_t off = 0;
    for (int i = 0; i < 9; ++i) {
        at[i] = base + off;
        off += ra_carve_align(r[i]);
    }
    ad.snap = (float*)at[0];
    ad.acc = (float*)at[1];
    ad.cls_m = (float*)at[2];
    ad.present = (uint32_t*)at[3];
    ad.u = (float*)at[4];
    ad.ml = (float*)at[5];
    ad.carry = (float*)at[6];
    ad.snap_m = (float*)at[7];
    ad.cls_union = (uint32_t*)at[8];
    ad.x = nullptr;
    ad.corr = nullptr;
    return true;
}
