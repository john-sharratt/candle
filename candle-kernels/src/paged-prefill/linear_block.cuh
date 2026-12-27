#pragma once
// ============================================================================
// THE LINEAR BLOCK FORMATS, decoded without a format dispatch
// ============================================================================
//
// Most quant formats are one shape: a short header holding a scale `d` and, for
// some, an offset `m`, then the 32 tokens' codes of 8, 4 or 2 bits, for some
// with one more bit a token in a plane of its own (a 1-bit format is that plane
// alone). They differ in where those lie and in a constant taken off the code.
// A `LinearLayout` states that in one word, so a lane decodes its own palette's
// format by address arithmetic and selects, and the lanes of a warp whose dims
// sit in palettes of different formats issue the same loads together. A
// dispatch runs one format's body at a time, each waiting out its own reads.
//
// The value of a token is, with `s` the palette's outer scale and `sub` the
// format's constant:
//
//     (d / s) · (q − sub)          Q5_0 Q4_0 Q2_0 Q2_S Q1_S
//     (d / s) · q + m / s          Q5_1 Q4_1 Q3_1 Q2_1 Q2_A
//     d · (q − sub) / s            Q8_0 Q8_1 Q3_0
//
// each in the order its `BlockConverter::load_element` computes it, so the two
// produce the same bits. A format of another shape — the two-scale KS formats,
// Q1_A's scale a sign, the Q0 family's centroids and curves, a dtype — has no
// layout, and its word is zero.
// ============================================================================

#include <cuda_fp16.h>
#include <stdint.h>
#include "../arena_table.cuh"
#include "../convert/int8_elem.cuh"

namespace prefill_int8 {

/// Where a linear format's fields lie in a block and how a code becomes a
/// value, packed:
///
///   bits  0–5   block bytes (0: not a linear format)
///   bits  6–9   first code byte
///   bits 10–12  first byte of the bit plane (0: none)
///   bit  13     2-bit codes, four tokens a byte
///   bit  14     8-bit codes
///   bit  15     no codes but the plane's (none of the three: 4-bit codes,
///               token t beside token t + 16)
///   bit  16     the header holds an offset after its scale
///   bit  17     the header is int8 / 127, not FP16
///   bit  18     the outer scale divides the product, not the header
///   bits 19–24  twice the constant taken off a code
using LinearLayout = uint32_t;

constexpr uint32_t LINEAR_2BIT = 1u << 13;
constexpr uint32_t LINEAR_8BIT = 1u << 14;
constexpr uint32_t LINEAR_1BIT = 1u << 15;
constexpr uint32_t LINEAR_OFFSET = 1u << 16;
constexpr uint32_t LINEAR_INT8_HEADER = 1u << 17;
constexpr uint32_t LINEAR_SCALE_LAST = 1u << 18;

__host__ __device__ constexpr LinearLayout linear_layout(
    size_t block_bytes, uint32_t codes, uint32_t plane, uint32_t twice_sub, uint32_t flags)
{
    return (uint32_t)block_bytes | (codes << 6) | (plane << 10) | (twice_sub << 19) | flags;
}

/// The layout of arena format `fmt`, or 0 when it is not a linear format.
__device__ __forceinline__ LinearLayout linear_layout_of(int fmt)
{
    static_assert(sizeof(block_q8_1) < 64, "a block's bytes fit the layout's field");
    switch (fmt) {
        case ArenaFormat::Q8_0:
            return linear_layout(sizeof(block_q8_0), 2, 0, 0, LINEAR_8BIT | LINEAR_SCALE_LAST);
        case ArenaFormat::Q8_1:
            return linear_layout(sizeof(block_q8_1), 4, 0, 0, LINEAR_8BIT | LINEAR_SCALE_LAST);
        case ArenaFormat::Q5_0:
            return linear_layout(sizeof(block_q5_0), 6, 2, 32, 0);
        case ArenaFormat::Q5_1:
            return linear_layout(sizeof(block_q5_1), 8, 4, 0, LINEAR_OFFSET);
        case ArenaFormat::Q4_0:
            return linear_layout(sizeof(block_q4_0), 2, 0, 16, 0);
        case ArenaFormat::Q4_1:
            return linear_layout(sizeof(block_q4_1), 4, 0, 0, LINEAR_OFFSET);
        case ArenaFormat::Q3_0:
            return linear_layout(sizeof(block_q3_0), 6, 2, 7, LINEAR_2BIT | LINEAR_SCALE_LAST);
        case ArenaFormat::Q3_1:
            return linear_layout(sizeof(block_q3_1), 8, 4, 0, LINEAR_2BIT | LINEAR_OFFSET);
        case ArenaFormat::Q2_0:
            return linear_layout(sizeof(block_q2_0), 2, 0, 3, LINEAR_2BIT);
        case ArenaFormat::Q2_1:
            return linear_layout(sizeof(block_q2_1), 4, 0, 0, LINEAR_2BIT | LINEAR_OFFSET);
        case ArenaFormat::Q2_A:
            return linear_layout(sizeof(block_q2_a), 2, 0, 0,
                                 LINEAR_2BIT | LINEAR_OFFSET | LINEAR_INT8_HEADER);
        case ArenaFormat::Q2_S:
            return linear_layout(sizeof(block_q2_s), 1, 0, 3, LINEAR_2BIT | LINEAR_INT8_HEADER);
        // The plane's bit is a code of 0 or 2, less 1: the sign of the scale.
        case ArenaFormat::Q1_S:
            return linear_layout(sizeof(block_q1_s), 0, 1, 2, LINEAR_1BIT | LINEAR_INT8_HEADER);
        default:
            return 0u;
    }
}

/// The halfword holding the byte at `p`, that byte lowest. Blocks of an odd
/// size leave half of a palette's blocks at odd addresses; the byte above `p`
/// is there only when `p` is even.
__device__ __forceinline__ uint32_t linear_ld_from(const uint8_t* p)
{
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return int8_elem::i8_ld_u16(reinterpret_cast<const void*>(a & ~(uintptr_t)1))
        >> (8u * (uint32_t)(a & 1u));
}

/// The codes of tokens `t .. t + 3`, a byte each, token `t` lowest; `t` a
/// multiple of 4. Every format's reads are the same three loads: two halfwords
/// of codes and a byte of the plane. One a format has no use for repeats an
/// address of the block that it does have.
__device__ __forceinline__ uint32_t linear_codes4(const uint8_t* blk, LinearLayout ly, int t)
{
    const bool two = (ly & LINEAR_2BIT) != 0u;
    const bool one = (ly & LINEAR_1BIT) != 0u;
    const bool eight = (ly & LINEAR_8BIT) != 0u;
    const int plane = (int)((ly >> 10) & 7u);
    const uint8_t* at = blk + ((ly >> 6) & 15u)
        + (two ? (t >> 2) : one ? 0 : eight ? t : (t & 15));
    const uint32_t lo = linear_ld_from(at);
    const uint32_t hi = linear_ld_from((two || one) ? at : at + 2);
    const uint32_t bits = int8_elem::i8_ld_u8(blk + (plane != 0 ? plane + (t >> 3) : 0));

    const uint32_t wide = lo | (hi << 16);
    const uint32_t nibbles = (wide >> ((t >> 4) * 4)) & 0x0f0f0f0fu;
    const uint32_t b = lo & 0xffu;
    const uint32_t pairs = (b | (b << 6) | (b << 12) | (b << 18)) & 0x03030303u;
    const uint32_t h = plane != 0 ? (bits >> (t & 7)) & 15u : 0u;
    const uint32_t extra = (h | (h << 7) | (h << 14) | (h << 21)) & 0x01010101u;
    const uint32_t low = two ? pairs : one ? 0u : eight ? wide : nibbles;
    return low | (extra << (two ? 2 : one ? 1 : 4));
}

/// Tokens `within .. within + 3` of rank `rank` of the palette at `base`, in the
/// linear format `ly` describes, divided by the palette's outer `scale`: each
/// the bits `BlockConverter::load_element` gives it. `within` is warp-uniform;
/// off the four-token grid the run lies in two aligned quads.
__device__ __forceinline__ void linear_load4(
    const char* base, LinearLayout ly, int rank, int within, float scale, float (&o)[4])
{
    using int8_elem::i8_h2f;
    using int8_elem::i8_s8_of;
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(base) + rank * (int)(ly & 63u);
    const uint32_t h0 = linear_ld_from(blk);
    const uint32_t h1 = linear_ld_from(blk + 2);
    const int t = within & ~3;
    uint32_t w = linear_codes4(blk, ly, t);
    if (within & 3) w = __funnelshift_r(w, linear_codes4(blk, ly, t + 4), 8 * (within & 3));

    const bool int8_header = (ly & LINEAR_INT8_HEADER) != 0u;
    const bool scale_last = (ly & LINEAR_SCALE_LAST) != 0u;
    const bool offset = (ly & LINEAR_OFFSET) != 0u;
    const float sub = (float)((ly >> 19) & 63u) * 0.5f;
    const float d = int8_header ? i8_s8_of(h0, 0) * (1.0f / 127.0f) : i8_h2f(h0);
    const float m = int8_header ? i8_s8_of(h0, 1) * (1.0f / 127.0f) : i8_h2f(h1);
    const float a = scale_last ? d : d / scale;
    // Adding −0 leaves every value as it is, the sign of a zero included.
    const float b = offset ? m / scale : -0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = __fmaf_rn(a, i8_s8_of(w, j) - sub, b);
        o[j] = scale_last ? v / scale : v;
    }
}

} // namespace prefill_int8
