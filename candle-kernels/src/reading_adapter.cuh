// The class bias's view of a launch (docs/kv_placed_unmask.md §9): which of a
// slot's chunks are corrected and in which class, and the layer's class K
// offsets.
//
// A corrected token's class is its section's ordinal band among the corrected
// sections, its offset band in the section and whether the section is a
// knowledge-base member (`candle-conversation/src/reading_adapter/class.rs`).
// The slot's class table holds one byte per entry of the slot's slice table:
// 0 for a chunk that is not corrected, else `ordinal_band·2 + member + 1`
// with bit 7 set on the section's first chunk; the chunk's row then gives the
// offset band (rows 0–7 and 8–31 of the first chunk, the body after it).
// Kernels see classes 1..RA_CLASSES, 0 for uncorrected.

#pragma once

#include <stdint.h>

// The classes a corrected token falls in (class::CLASSES).
#define RA_CLASSES 30
// The offset bands' edges in a section's first chunk, and the ordinal bands'
// count: class = (ordinal·3 + offset)·2 + member.
#define RA_OFFSET_BANDS 3

struct AdapterSel {
    // [num_slots][2]: each slot's class table, a byte per slice — its device
    // address and its length in bytes, a slice past it uncorrected (a slot's
    // writer chunks are appended after the table its placement declared);
    // address 0 for a slot with none. Null for a launch with no class bias.
    const uint64_t* slot_cls;
};

// `cls_k`: the class K offsets (docs/kv_placed_unmask_theory.md §4, Tier A),
// BF16 [n_kv_head][RA_CLASSES][HEAD_DIM], each class's mean sealed-less-fresh
// K displacement in the dims that never rotate (zero in the rotary pairs). A
// stored key of class c reads as k − c_c; in the position-free dims that is a
// score bias −q·c_c the same for every key of the class, which the attention
// kernels add to the column's score (`CBIAS`). Null is no class bias.
struct AdapterWeights {
    const void* cls_k;
};

// Read by the launcher (host) and the kernels.
__host__ __device__ __forceinline__ bool ra_active(const AdapterSel& ad) {
    return ad.slot_cls != nullptr;
}

// The ordinal bands (class::ORDINAL_EDGES).
#define RA_ORDINAL_BANDS 5

// Class (1..RA_CLASSES, 0 for none) of a token at row `row` of a chunk whose
// table byte is `b`. A byte naming no ordinal band is no class: whatever a
// table holds, the class indexes inside the biases.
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
