// The device scratch the reading adapter's class sums live in for one
// attention launch (docs/kv_reading_adapter.md §3.3): per (row, split) the
// running sum's snapshot at the open run's start, a sum and its max per class,
// the classes present and (prefill) the row's (m, l); per row the merged sums,
// their projections and the correction (`reading_adapter_correct.cuh`), and
// (prefill) the open run a chunked launch carries between key windows.
// Reused across the launches of one scratch epoch like the split partials,
// and never zeroed: a class sum is written before it is read (its bit in the
// split's mask says so), every split writes its mask, and the correction's
// stages write every entry they read.
//
// `TAG` keeps each launcher's pool its own (0 decode, 1 prefill): a static in
// an inline function is one per program, and the prefill's carry must
// survive a decode launch between two of its key windows' launches.

#pragma once

#include <stdint.h>

#include "grow_scratch.cuh"
#include "reading_adapter.cuh"
#include "reading_adapter_correct.cuh"

template <int HEAD_DIM, int TAG>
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
