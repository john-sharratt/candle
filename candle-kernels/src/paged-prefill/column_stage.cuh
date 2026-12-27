#pragma once
// ============================================================================
// ONE WARP'S FOUR KEY COLUMNS — decoded, rotated and quantised
// ============================================================================
//
// The K/V staging arithmetic of the INT8 prefill kernel, in one place for its
// two callers: the attention kernel's own tile staging (a warp's four columns
// straight into the tile slabs) and the pre-staging pass that runs it once
// per position for a bulk launch (`kv_prestage_kernel.cuh`). Both hand it the
// same four consecutive positions and receive the same values in the same
// order, so a column staged either way carries the same bits.
//
// A column at position `pos` is:
//   - past `kv_len`: zero K, zero V;
//   - at or past `prefix_len`: a fresh token, read from the packed K/V inputs;
//   - below `prefix_len`: a sealed token, decoded from the arena through its
//     slice's palette metadata (bound per warp, re-ranked only when a newly
//     bound slice's palette maps differ).
// When all four positions are sealed and consecutive in one slice, the four
// are decoded together as a quad, the block header once:
//   - each side's palettes in one format: a format dispatch per window pair
//     (`i8_pal_rank_load4`);
//   - palettes of different formats, all linear — what the seal writes from
//     level 2 to level 8 but for a Q0_V palette: no dispatch, every lane
//     decoding by its own palette's layout (`linear_load4`).
// Otherwise each column is decoded on its own, a dispatch per format the side
// holds (`i8_load_column`). A dispatch is on a warp-uniform word everywhere:
// resolving the format per element sends lanes whose dims sit in different
// palettes through different format bodies, one after another.
//
// The arithmetic of a sealed value is one of two, which agree wherever the
// palette's outer scale is a power of two and can differ in the last bit of
// the FP32 value elsewhere. A quad of a slice whose sides each hold one format
// multiplies by the scale's reciprocal, taken at the bind; every other read —
// a quad or a column of a slice of mixed formats, a column on its own —
// divides by the scale. So a slice of mixed formats has the same bits
// whichever way its columns are staged.
//
// K is rotated by the sequence's RoPE rung at its own position — a sealed
// key at its bound slice's RoPE base, less the slice's skip, plus its cell
// (`WarpPalette::pos_base`), a fresh one at its offset from the header's
// `fresh_pos`, so a key past a hole in the slot is rotated where the slot
// reads it. Neither costs a load: the slice's header is read by the bind
// that the column's decode needs anyway, and `fresh_pos` comes from the
// host. The key is then quantised
// per (column, 32-dim window) against the window's absmax over the warp; V is
// handed over as FP32 for the caller to store as FP16.
// ============================================================================

#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>
#include "../arena_table.cuh"
#include "../paged-decode/slot_types.cuh"
#include "../convert/convert_all.cuh"
#include "../convert/int8_elem.cuh"
#include "../rope/rope_table.cuh"
#include "linear_block.cuh"
#include "pal_rank.cuh"
#include "rope_hoist.cuh"

namespace prefill_int8 {

/// One warp's binding of the slice its current column lives in: per side
/// ([0] = K, [1] = V) and palette, the global decode base, palette scale and
/// its reciprocal, format, and the format's linear layout (0 when it has
/// none); the rank byte (`palette << 6 | rank`) of every natural dim; and the
/// palette-map words those ranks were computed under.
/// Lives in shared memory, one per warp; every value is warp-uniform, so
/// reads are broadcasts, and a lane's rank reads of dims {lane + 32w} touch
/// 32 consecutive bytes.
///
/// The reciprocal is `__frcp_rn(scl)`, taken once at the bind: the quad
/// decode of a slice of one format a side scales by it, and taken per window
/// it was a slow-path branch between every window's reads — a block boundary
/// no read is hoisted across.
///
/// `pos_base` is the slice's RoPE base less its skip (`rope − offset`): the
/// position of a token at cell `in_blk` is `pos_base + in_blk`, holes and all
/// (`docs/placed_section_layout.md` §4.1).
template <int HEAD_DIM>
struct WarpPalette {
    static constexpr int MAP_WORDS = HEAD_DIM / 16;
    const char* base[2][N_PALETTE];
    float scl[2][N_PALETTE];
    float rscl[2][N_PALETTE];
    int fmt[2][N_PALETTE];
    LinearLayout linear[2][N_PALETTE];
    int pos_base;
    uint8_t rank[2][HEAD_DIM];
    uint32_t map[2][MAP_WORDS];
};

/// Bind slice `sl_idx` into `wp`. Warp-collective. `bound_slice` is the
/// warp's register record of what `wp` holds (-1 before the first bind).
template <int HEAD_DIM>
__device__ __forceinline__ void i8_bind_slice(
    WarpPalette<HEAD_DIM>& wp, int& bound_slice, const SlotHeader& slot_hdr,
    int sl_idx, int n_kv_head, int kv_head_idx, int lane)
{
    constexpr int N_WIN = HEAD_DIM / 32;
    constexpr int MAP_WORDS = WarpPalette<HEAD_DIM>::MAP_WORDS;
    static_assert(MAP_WORDS <= 32, "a palette map must fit one word per lane");
    // The slice's whole 16 bytes in one load: the record pointer the decode
    // needs and the RoPE base and skip its keys' positions follow from.
    const TokenSliceHdr s = load_token_slice<HEAD_DIM>(slot_hdr.slices_ptr, sl_idx, n_kv_head);
    const uint8_t* head = get_head_at<HEAD_DIM>(s.kvheads_ptr(), kv_head_idx);
    if (lane == 0) wp.pos_base = s.rope_base() - s.offset();
    if (lane < 2 * N_PALETTE) {
        const int side = lane / N_PALETTE;
        const int p = lane - side * N_PALETTE;
        const int fmt = side ? kvhead_v_fmt<HEAD_DIM>(head, p)
                             : kvhead_k_fmt<HEAD_DIM>(head, p);
        wp.base[side][p] = (const char*)(uintptr_t)(
            side ? kvhead_v_ptr<HEAD_DIM>(head, p) : kvhead_k_ptr<HEAD_DIM>(head, p));
        wp.fmt[side][p] = fmt;
        wp.linear[side][p] = linear_layout_of(fmt);
        const float scl = side ? kvhead_v_scale<HEAD_DIM>(head, p)
                               : kvhead_k_scale<HEAD_DIM>(head, p);
        wp.scl[side][p] = scl;
        wp.rscl[side][p] = __frcp_rn(scl);
    }
    // Consecutive slices usually share routing: re-rank only when the maps
    // differ from the ones the rank bytes were computed under.
    const uint8_t* k_pal = kvhead_k_pal_map<HEAD_DIM>(head);
    const uint8_t* v_pal = kvhead_v_pal_map<HEAD_DIM>(head);
    const uint32_t kw = (lane < MAP_WORDS) ? ((const uint32_t*)k_pal)[lane] : 0u;
    const uint32_t vw = (lane < MAP_WORDS) ? ((const uint32_t*)v_pal)[lane] : 0u;
    bool same = (bound_slice >= 0);
    if (lane < MAP_WORDS)
        same = same && (kw == wp.map[0][lane]) && (vw == wp.map[1][lane]);
    same = __all_sync(0xffffffffu, same);
    if (!same) {
        if (lane < MAP_WORDS) {
            wp.map[0][lane] = kw;
            wp.map[1][lane] = vw;
        }
        i8_rank_from_map_words<HEAD_DIM>(kw, lane, wp.rank[0]);
        i8_rank_from_map_words<HEAD_DIM>(vw, lane, wp.rank[1]);
    }
    bound_slice = sl_idx;
    __syncwarp();
}

/// The element at (`within`, `rank`) of a palette whose format is the tag's, as
/// FP32 divided by the palette's `scale`: a quant block's through its block
/// converter, or a dtype element converted. The format is a compile-time tag,
/// so a run of these reads has no dispatch in it and issues together.
template <bool IS_K, typename Tag>
__device__ __forceinline__ float i8_arena_elem_of(
    Tag, const char* base, int rank, int within, float scale, int sub)
{
    if constexpr (int8_elem::I8IsDtypeTag<Tag>::value) {
        using E = typename Tag::Elem;
        const E* pe = reinterpret_cast<const E*>(base) + ((int64_t)within * sub + rank);
        float v;
        if constexpr (std::is_same_v<E, __half>) {
            v = __half2float(*pe);
        } else if constexpr (std::is_same_v<E, __nv_bfloat16>) {
            v = __bfloat162float(*pe);
        } else if constexpr (std::is_same_v<E, float>) {
            v = *pe;
        } else {
            static_assert(std::is_same_v<E, __nv_fp8_e4m3>, "the arena's dtype palettes");
            v = to_float<__nv_fp8_e4m3>(*pe);
        }
        return v / scale;
    } else {
        using B = typename Tag::Block;
        const char* blk = base + (int64_t)rank * sizeof(B);
        if constexpr (std::is_same_v<B, block_q0_v>) {
            return q0_v_load_element_f32<IS_K>((const block_q0_v*)blk, within, scale);
        } else {
            return BlockConverter<B, float>::load_element((const B*)blk, within, scale);
        }
    }
}

/// Side `side`'s four palette formats in one word, palette p in byte p.
template <int HEAD_DIM>
__device__ __forceinline__ uint32_t i8_side_formats(const WarpPalette<HEAD_DIM>& wp, int side)
{
    uint32_t f4 = 0u;
    #pragma unroll
    for (int p = 0; p < N_PALETTE; ++p) f4 |= (uint32_t)wp.fmt[side][p] << (8 * p);
    return f4;
}

/// Whether all four palettes of a side (`i8_side_formats`) share a format.
__device__ __forceinline__ bool i8_one_format(uint32_t f4)
{
    return f4 == (f4 & 0xffu) * 0x01010101u;
}

/// Whether every palette of both sides is stored in a linear format.
template <int HEAD_DIM>
__device__ __forceinline__ bool i8_all_linear(const WarpPalette<HEAD_DIM>& wp)
{
    bool all = true;
    #pragma unroll
    for (int p = 0; p < N_PALETTE; ++p)
        all = all && wp.linear[0][p] != 0u && wp.linear[1][p] != 0u;
    return all;
}

/// Tokens `within .. within + 3` of this lane's dim of window `w`, from side
/// `side` of a bound slice whose palettes are all linear (`i8_all_linear`).
template <int HEAD_DIM>
__device__ __forceinline__ void i8_linear_window4(
    const WarpPalette<HEAD_DIM>& wp, int side, int w, int within, int lane, float (&o)[4])
{
    const int t = wp.rank[side][lane + 32 * w];
    const int p = (t >> 6) & (N_PALETTE - 1);
    linear_load4(wp.base[side][p], wp.linear[side][p], t & 63, within, wp.scl[side][p], o);
}

/// Token `within` of this lane's dim of every window, from the bound slice's K
/// (`IS_K`) or V palettes, a format at a time. The formats are warp-uniform, so
/// the warp runs one format's body at a time, whole, and every window's read
/// inside it goes out together: a lane whose dim is in a palette of another
/// format reads its rank of a palette of this one, which is as good an address
/// as its own, and drops the result, so no branch stands between the reads.
template <bool IS_K, int HEAD_DIM>
__device__ __forceinline__ void i8_load_column(
    const WarpPalette<HEAD_DIM>& wp, int within, int lane, float (&o)[HEAD_DIM / 32])
{
    constexpr int side = IS_K ? 0 : 1;
    constexpr int SUB = HEAD_DIM / N_PALETTE;
    const uint32_t f4 = i8_side_formats(wp, side);
    #pragma unroll
    for (int w = 0; w < HEAD_DIM / 32; ++w) o[w] = 0.f;
    uint32_t rem = (1u << N_PALETTE) - 1u;   // the palettes not yet decoded
    while (rem != 0u) {
        const int first = __ffs(rem) - 1;
        const uint32_t fmt = (f4 >> (8 * first)) & 0xffu;
        uint32_t in_fmt = 0u;                // bit p: palette p is stored in `fmt`
        #pragma unroll
        for (int p = 0; p < N_PALETTE; ++p)
            if (((f4 >> (8 * p)) & 0xffu) == fmt) in_fmt |= 1u << p;
        rem &= ~in_fmt;
        int8_elem::i8_with_format((int)fmt, [&](auto tag) {
            #pragma unroll
            for (int w = 0; w < HEAD_DIM / 32; ++w) {
                const int t = wp.rank[side][lane + 32 * w];
                const int p = (t >> 6) & (N_PALETTE - 1);
                const bool mine = (in_fmt >> p) & 1u;
                const int r = mine ? p : first;
                const float e = i8_arena_elem_of<IS_K>(tag, wp.base[side][r], t & 63, within,
                                                       wp.scl[side][r], SUB);
                o[w] = mine ? e : o[w];
            }
        });
    }
}

/// Decode the four columns at positions `pos0 .. pos0 + 3` of the sequence
/// whose packed rows start at `q_start`, for KV head `kv_head_idx`.
/// Warp-collective; every lane calls the sinks:
///
///   `k_sink(tt, w, code, scale)` — column `tt`'s window `w`: this lane's
///     int8 code (dim `lane + 32 w`) and the window's scale (FP32, the same
///     on every lane);
///   `v_sink(tt, w, v)` — column `tt`'s V at dim `lane + 32 w`.
///
/// A dead warp (no block in the tile) passes `pos0 = kv_len`: every column
/// is past the sequence and stages as zeros.
///
/// `fresh_pos` is the position the first fresh token (`prefix_len`) is read
/// at (`SlotHeader::fresh_pos`); a fresh column is rotated at its offset from
/// it, a sealed one at its bound slice's `pos_base` plus its cell.
template <typename QT, int HEAD_DIM, typename KSink, typename VSink>
__device__ __forceinline__ void i8_stage_quad(
    WarpPalette<HEAD_DIM>& wp, int& bound_slice, const SlotHeader& slot_hdr,
    int n_kv_head, int kv_head_idx,
    const QT* __restrict__ k_packed, const QT* __restrict__ v_packed, int q_start,
    int prefix_len, int fresh_pos, int kv_len, int pos0, int lane,
    int rope_interleaved, const RopeView& rope,
    KSink&& k_sink, VSink&& v_sink)
{
    using int8_elem::I8IsDtypeTag;
    using int8_elem::i8_block_run4;
    using int8_elem::i8_dtype_rank_load4;
    using int8_elem::i8_pal_rank_quad4;
    using int8_elem::i8_quant;
    using int8_elem::i8_with_format;
    using int8_elem::qt_to_f32;
    constexpr int N_WIN = HEAD_DIM / 32;
    constexpr int SUB = HEAD_DIM / N_PALETTE;
    constexpr int COLS = 4;

    // A K window of one column: the window's absmax over the warp sets its
    // scale.
    const auto stage_k_window = [&](int tt, int w, float x) {
        float a = fabsf(x);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        const float scale = a / 127.f;
        const float inv = (scale > 0.f) ? 1.f / scale : 0.f;
        k_sink(tt, w, i8_quant(x, inv), scale);
    };

    // The quad path. A warp's four columns are four consecutive positions;
    // when all four are sealed and sit consecutively in one slice, each dim's
    // four tokens are a run of the same block (quant) or four strided
    // elements (dtype), decoded together: the block header once instead of
    // four times, and one format dispatch per window pair, or none, instead
    // of one per element. K is finished one RoPE pair of windows at a time
    // (RoPE rotates window w against w + N_WIN/2 and each window has its own
    // scale), so only that pair's four tokens are live at once: holding every
    // window's quad across the token loop tripled the kernel's register
    // spill.
    bool quad = false;
    if (pos0 + 3 < prefix_len && pos0 + 3 < kv_len) {
        int sl0, ib0, sl3, ib3;
        resolve_pos(slot_hdr, pos0, sl0, ib0);
        resolve_pos(slot_hdr, pos0 + 3, sl3, ib3);
        bool uniform = false;           // each side's palettes in one format
        uint32_t fk4 = 0u, fv4 = 0u;    // the sides' formats
        if (sl0 == sl3 && ib3 == ib0 + 3) {
            if (sl0 != bound_slice)
                i8_bind_slice<HEAD_DIM>(wp, bound_slice, slot_hdr, sl0, n_kv_head, kv_head_idx, lane);
            fk4 = i8_side_formats(wp, 0);
            fv4 = i8_side_formats(wp, 1);
            uniform = i8_one_format(fk4) && i8_one_format(fv4);
            quad = uniform || i8_all_linear(wp);
        }
        if (quad) {
            // The four are consecutive cells of one slice, so they sit at
            // consecutive positions from the first one's.
            const int kpos0 = wp.pos_base + ib0;
            // Windows wa and wb's four tokens of rank table `side` at quad
            // `ib0` — `i8_pal_rank_load4` for each, with the one branch
            // it takes (a quant block's aligned quad or unaligned run)
            // taken once for both, so both windows' reads go out together.
            const auto load_pair = [&](auto tag, auto is_k_const, int wa, int wb,
                                       float (&oa)[4], float (&ob)[4]) {
                using Tag = decltype(tag);
                constexpr bool IS_K = decltype(is_k_const)::value;
                constexpr int side = IS_K ? 0 : 1;
                const int ta = wp.rank[side][lane + 32 * wa];
                const int tb = wp.rank[side][lane + 32 * wb];
                const int pa = (ta >> 6) & (N_PALETTE - 1);
                const int pb = (tb >> 6) & (N_PALETTE - 1);
                const char* base_a = wp.base[side][pa];
                const char* base_b = wp.base[side][pb];
                const float ra = wp.rscl[side][pa];
                const float rb = wp.rscl[side][pb];
                if constexpr (I8IsDtypeTag<Tag>::value) {
                    i8_dtype_rank_load4<Tag>(base_a, ta & 63, SUB, ra, ib0, oa);
                    i8_dtype_rank_load4<Tag>(base_b, tb & 63, SUB, rb, ib0, ob);
                } else if ((ib0 & 3) == 0) {
                    i8_pal_rank_quad4<IS_K>(tag, base_a, ta & 63, SUB, ra, ib0, oa);
                    i8_pal_rank_quad4<IS_K>(tag, base_b, tb & 63, SUB, rb, ib0, ob);
                } else {
                    using B = typename Tag::Block;
                    i8_block_run4<B, IS_K>(
                        reinterpret_cast<const B*>(base_a + (int64_t)(ta & 63) * sizeof(B)),
                        ib0, ra, oa);
                    i8_block_run4<B, IS_K>(
                        reinterpret_cast<const B*>(base_b + (int64_t)(tb & 63) * sizeof(B)),
                        ib0, rb, ob);
                }
            };
            using KSide = std::integral_constant<bool, true>;
            using VSide = std::integral_constant<bool, false>;
            #pragma unroll 1
            for (int w = 0; w < N_WIN / 2; ++w) {
                // The pair's rotations for the four tokens go out first,
                // so their table reads fly beside the arena reads below
                // instead of one after another behind them.
                I8RopePair rp[4];
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt)
                    rp[tt] = i8_rope_pair_cs<N_WIN>(rope, kpos0 + tt, w, lane, rope_interleaved);
                float lo[4], hi[4];
                if (uniform) {
                    i8_with_format((int)(fk4 & 0xffu), [&](auto tag) {
                        load_pair(tag, KSide{}, w, w + N_WIN / 2, lo, hi);
                    });
                } else {
                    i8_linear_window4(wp, 0, w, ib0, lane, lo);
                    i8_linear_window4(wp, 0, w + N_WIN / 2, ib0, lane, hi);
                }
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    i8_rope_pair_apply(lo[tt], hi[tt], rp[tt], lane, rope_interleaved);
                    stage_k_window(tt, w, lo[tt]);
                    stage_k_window(tt, w + N_WIN / 2, hi[tt]);
                }
            }
            // V two windows per format dispatch, as K: both windows'
            // reads are in flight together.
            static_assert(N_WIN % 2 == 0, "V windows decode in pairs");
            #pragma unroll 1
            for (int w = 0; w < N_WIN; w += 2) {
                float va[4], vb[4];
                if (uniform) {
                    i8_with_format((int)(fv4 & 0xffu), [&](auto tag) {
                        load_pair(tag, VSide{}, w, w + 1, va, vb);
                    });
                } else {
                    i8_linear_window4(wp, 1, w, ib0, lane, va);
                    i8_linear_window4(wp, 1, w + 1, ib0, lane, vb);
                }
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt)
                    v_sink(tt, w, va[tt]);
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt)
                    v_sink(tt, w + 1, vb[tt]);
            }
        }
    }
    #pragma unroll 1
    for (int tt = 0; tt < COLS && !quad; ++tt) {
        const int pos = pos0 + tt;
        // K stays in registers for RoPE (pairs (w, w + N_WIN/2) are
        // in-thread); V goes straight to its sink, one dim at a time.
        float x[N_WIN];
        // The position the column's key is rotated at (unused past kv_len).
        int at = 0;
        if (pos >= kv_len) {
            #pragma unroll
            for (int w = 0; w < N_WIN; ++w) {
                x[w] = 0.f;
                v_sink(tt, w, 0.f);
            }
        } else if (pos >= prefix_len) {
            const int tok = pos - prefix_len; // fresh token index
            at = fresh_pos + tok;
            const QT* kr = k_packed + ((int64_t)(q_start + tok) * n_kv_head + kv_head_idx) * HEAD_DIM;
            const QT* vr = v_packed + ((int64_t)(q_start + tok) * n_kv_head + kv_head_idx) * HEAD_DIM;
            #pragma unroll
            for (int w = 0; w < N_WIN; ++w) {
                x[w] = qt_to_f32<QT>(kr[lane + 32 * w]);
                v_sink(tt, w, qt_to_f32<QT>(vr[lane + 32 * w]));
            }
        } else {
            int sl_idx, in_blk;
            resolve_pos(slot_hdr, pos, sl_idx, in_blk);
            if (sl_idx != bound_slice)
                i8_bind_slice<HEAD_DIM>(wp, bound_slice, slot_hdr, sl_idx, n_kv_head, kv_head_idx, lane);
            at = wp.pos_base + in_blk;
            i8_load_column<true>(wp, in_blk, lane, x);
            float v[N_WIN];
            i8_load_column<false>(wp, in_blk, lane, v);
            #pragma unroll
            for (int w = 0; w < N_WIN; ++w) v_sink(tt, w, v[w]);
        }
        if (pos < kv_len)
            i8_rope_row<N_WIN>(x, at, lane, rope_interleaved, rope);
        #pragma unroll
        for (int w = 0; w < N_WIN; ++w) stage_k_window(tt, w, x[w]);
    }
}

} // namespace prefill_int8
