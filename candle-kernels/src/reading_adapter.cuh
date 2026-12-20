// The reading adapter's view of a launch (docs/kv_reading_adapter.md §3.3,
// §3.4): which of a slot's chunks are corrected and in which class, and where
// the attention kernels leave the per-class sums the correction reads.
//
// A corrected token's class is its section's ordinal band among the corrected
// sections, its offset band in the section and whether the section is a
// knowledge-base member (`candle-conversation/src/reading_adapter/class_core/
// class.rs`). The slot's class table holds one byte per entry of the slot's
// slice table: 0 for a chunk that is not corrected, else
// `ordinal_band·2 + member + 1` with bit 7 set on the section's first chunk;
// the chunk's row then gives the offset band (rows 0–7 and 8–31 of the first
// chunk, the body after it). Kernels see classes 1..RA_CLASSES, 0 for
// uncorrected.
//
// The kernels keep no sum of their own per class. A class is a run of
// positions, and the running sum the softmax keeps is walked in position
// order, so what a run added is the running sum's difference across it,
// rescaled to the current max: at a run's start the sum is snapshotted, at its
// end the difference is added into the class's sum (`ra_close`). The sums are
// un-normalised like the split partials, each beside the max it is scaled to,
// and the combine merges them across splits as it merges the output.

#pragma once

#include <stdint.h>

// The classes a corrected token falls in (class_core::CLASSES).
#define RA_CLASSES 30
// The most threads an attention kernel spreads one row's dims over (the
// decode tile kernel's eight warps of four lanes).
#define RA_SLOTS 32
// The offset bands' edges in a section's first chunk, and the ordinal bands'
// count: class = (ordinal·3 + offset)·2 + member.
#define RA_OFFSET_BANDS 3

struct AdapterSel {
    // [num_slots][2]: each slot's class table, a byte per slice — its device
    // address and its length in bytes, a slice past it uncorrected (a slot's
    // writer chunks are appended after the table its placement declared);
    // address 0 for a slot with none. Null for a launch with no adapter.
    const uint64_t* slot_cls;
    // [row·splits + split][HEAD_DIM]: the running sum at the open run's start.
    float* snap;
    // [(row·splits + split)·RA_CLASSES + class][HEAD_DIM]: each class's sum.
    float* acc;
    // [((row·splits + split)·RA_CLASSES + class)·RA_SLOTS + slot]: the max
    // each class's sum is scaled to, in the attention kernel's own units
    // (log2 for the decode tile kernel, natural for the prefill kernel), one
    // copy per thread holding a part of the row (`slot`) so a thread reads
    // only what it wrote — every copy is the same value, and the merge reads
    // slot 0.
    float* cls_m;
    // [(row·splits + split)·RA_SLOTS + slot]: the max the open run's
    // snapshot is scaled to, one copy per thread as `cls_m`.
    float* snap_m;
    // [row]: the classes any split of the row summed, written by the merge.
    uint32_t* cls_union;
    // [row·splits + split]: the classes present.
    uint32_t* present;
    // The correction's stages, per row: each class's merged, normalised sum
    // x_c [row][RA_CLASSES][HEAD_DIM], its projection A·x_c
    // [row][RA_CLASSES][32], and the row's correction [row][HEAD_DIM].
    float* x;
    float* u;
    float* corr;
    // Prefill only: each row's (m, l) per split [row][split][2], natural log,
    // for the merge (decode's split partials already hold it); and the open
    // run a row carries from one key window's launch to the next
    // [row][2] (its class as float bits, its snapshot's max).
    float* ml;
    float* carry;
};

// The adapter's weights for one KV layer, BF16, per KV head back to back:
// W_x [HEAD_DIM][HEAD_DIM] (input dim, output dim), A [rank][HEAD_DIM] and the
// cores W_c [RA_CLASSES][rank][HEAD_DIM]. Null `w_x` is no adapter.
//
// `cls_k`: the class K offsets (docs/kv_placed_unmask_theory.md §4, Tier A),
// BF16 [n_kv_head][RA_CLASSES][HEAD_DIM], each class's mean sealed-less-fresh
// K displacement in the dims that never rotate (zero in the rotary pairs). A
// stored key of class c reads as k − c_c; in the position-free dims that is a
// score bias −q·c_c the same for every key of the class, which the decode
// kernel adds to the column's score (`CBIAS`). Null is no class bias.
struct AdapterWeights {
    const void* w_x;
    const void* a;
    const void* w_core;
    int rank;
    const void* cls_k;
};

// Read by the launcher (host) and the kernels.
__host__ __device__ __forceinline__ bool ra_active(const AdapterSel& ad) {
    return ad.slot_cls != nullptr;
}

// The ordinal bands (class_core::ORDINAL_EDGES).
#define RA_ORDINAL_BANDS 5

// Class (1..RA_CLASSES, 0 for none) of a token at row `row` of a chunk whose
// table byte is `b`. A byte naming no ordinal band is no class: whatever a
// table holds, the class indexes inside the sums.
__device__ __forceinline__ int ra_class(uint32_t b, int row) {
    const int base = (int)(b & 0x7fu) - 1;   // ordinal_band·2 + member
    if (base < 0 || base >= RA_ORDINAL_BANDS * 2) return 0;
    const int ord = base >> 1;
    const int member = base & 1;
    const int off = (b & 0x80u) ? (row < 8 ? 0 : 1) : 2;
    return (ord * RA_OFFSET_BANDS + off) * 2 + member + 1;
}

// The class table of slot `slot` (its bytes and their count), null and 0
// without one.
__device__ __forceinline__ const uint8_t* ra_table(const AdapterSel& ad, int slot, uint32_t& len) {
    len = (uint32_t)ad.slot_cls[2 * slot + 1];
    return (const uint8_t*)(uintptr_t)ad.slot_cls[2 * slot];
}
