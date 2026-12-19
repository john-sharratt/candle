//! Decode scenarios — the shape/layout axis of the A/B matrix.
//!
//! Each [`Scenario`] fully determines the synthetic decode problem: head
//! counts (MHA / GQA / MQA), head dim, how many context tokens were prefilled
//! (which sets the chunk/slice layout the decode kernel must scan), the batch
//! size (active decode slots), the RoPE layout, and the compute dtype.

use candle::DType;

/// A single decode shape/layout configuration.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: &'static str,
    pub n_q_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Context tokens prefilled before the decode step. Drives chunk count and
    /// the partial-tail layout (`ctx_len % 32`).
    pub ctx_len: usize,
    /// Active decode slots (batch).
    pub num_slots: usize,
    /// RoPE layout: true = Llama (interleaved pairs), false = Qwen/GPT-2 halves.
    pub rope_interleaved: bool,
    /// Compute dtype of Q / k_new / v_new / output. The kernel typed-dispatch
    /// keys on this (F16 vs BF16/F8E4M3).
    pub compute: DType,
    /// How the context is laid out in chunks. Empty: one packed prefill —
    /// every chunk full but the last. Otherwise the segment lengths, summing
    /// to `ctx_len`: each segment is prefilled on its own, sealed, and injected
    /// after the previous one, so every segment after the first starts in a
    /// fresh chunk and a segment that is not a multiple of 32 leaves a hole
    /// behind it — the layout a projected turn has at every section boundary.
    /// The FP32 golden is a function of the tokens alone, so a holed layout is
    /// held to the same reference as the packed one.
    pub segments: &'static [usize],
}

/// The packed layout — `segments` of every scenario that does not name one.
pub const PACKED: &[usize] = &[];

impl Scenario {
    /// Tokens visible to attention after the decode token is scattered.
    pub fn kv_len(&self) -> usize {
        self.ctx_len + 1
    }

    /// Head dims the kernels support (both V2 and fused Track-A): 64/128/256.
    pub fn head_dim_supported(&self) -> bool {
        matches!(self.head_dim, 64 | 128 | 256)
    }
}

/// The default scenario matrix — [`all_scenarios`] plus the wide-head
/// Flash-Next shapes at their shallow depths. This is what runs when no
/// `--scenarios` filter is given.
pub fn default_scenarios() -> Vec<Scenario> {
    let mut s = all_scenarios();
    s.extend(flash_next_scenarios());
    s.extend(flash_next_holed_scenarios());
    s
}

/// The core scenario universe: the hd64/128 shapes across MHA / GQA / MQA,
/// partial tails, both RoPE layouts and both compute dtypes, plus one hd256
/// MHA row (hpg = 1 on the wide-head tile kernel).
pub fn all_scenarios() -> Vec<Scenario> {
    let f16 = DType::F16;
    vec![
        // ── Attention-sink / minimal context ───────────────────────────
        Scenario {
            name: "sink_only_ctx4",
            n_q_head: 8,
            n_kv_head: 8,
            head_dim: 128,
            ctx_len: 4, // only the 4 protected sink tokens
            num_slots: 1,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
        // ── MHA, single partial chunk ───────────────────────────────────
        Scenario {
            name: "mha_ctx31_partial",
            n_q_head: 16,
            n_kv_head: 16,
            head_dim: 64,
            ctx_len: 31,
            num_slots: 1,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
        // ── GQA 4:1, multi-chunk with partial tail ──────────────────────
        Scenario {
            name: "gqa4_ctx200",
            n_q_head: 32,
            n_kv_head: 8,
            head_dim: 128,
            ctx_len: 200, // 6 full chunks + 8
            num_slots: 1,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
        // ── MQA, deep context ───────────────────────────────────────────
        Scenario {
            name: "mqa_ctx1024",
            n_q_head: 16,
            n_kv_head: 1,
            head_dim: 128,
            ctx_len: 1024,
            num_slots: 1,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
        // ── GQA 3:1 (Llama-3.2-3B-ish), batched slots ──────────────────
        Scenario {
            name: "gqa3_ctx512_b8",
            n_q_head: 24,
            n_kv_head: 8,
            head_dim: 128,
            ctx_len: 512,
            num_slots: 8,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
        // ── Non-interleaved RoPE (Qwen-style) ───────────────────────────
        Scenario {
            name: "gqa4_ctx256_ropehalf",
            n_q_head: 16,
            n_kv_head: 4,
            head_dim: 128,
            ctx_len: 256,
            num_slots: 1,
            rope_interleaved: false,
            compute: f16,
            segments: PACKED,
        },
        // ── head_dim = 256 ─────────────────────────────────────────────
        Scenario {
            name: "mha_hd256_ctx128",
            n_q_head: 8,
            n_kv_head: 8,
            head_dim: 256,
            ctx_len: 128,
            num_slots: 1,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
        // ── BF16 compute path ──────────────────────────────────────────
        Scenario {
            name: "gqa4_ctx256_bf16",
            n_q_head: 16,
            n_kv_head: 4,
            head_dim: 128,
            ctx_len: 256,
            num_slots: 1,
            rope_interleaved: true,
            compute: DType::BF16,
            segments: PACKED,
        },
        // ── Deep context, large batch (throughput-leaning) ─────────────
        Scenario {
            name: "gqa4_ctx2048_b16",
            n_q_head: 16,
            n_kv_head: 4,
            head_dim: 128,
            ctx_len: 2048,
            num_slots: 16,
            rope_interleaved: true,
            compute: f16,
            segments: PACKED,
        },
    ]
}

/// Qwen3.8-Flash-Next's full-attention shape (24 query heads over 2 KV heads,
/// head_dim 256, half-split RoPE, BF16 compute — `docs/qwen38_flash_next.md`
/// §head geometry) — the wide-head INT8 tile kernel's production shape. The
/// group's 12 heads are the MMA's M rows, so batch 1 already fills 12 of the
/// 16-row tile; depth is the axis that matters.
fn flash_next(name: &'static str, ctx: usize, slots: usize) -> Scenario {
    Scenario {
        name,
        n_q_head: 24,
        n_kv_head: 2,
        head_dim: 256,
        ctx_len: ctx,
        num_slots: slots,
        rope_interleaved: false,
        compute: DType::BF16,
        segments: PACKED,
    }
}

/// Flash-Next over a HOLED layout: the same shape, the context laid out as
/// `segments`, each sealed and injected after the last. See
/// [`Scenario::segments`].
fn flash_next_holed(name: &'static str, segments: &'static [usize], slots: usize) -> Scenario {
    Scenario {
        segments,
        ..flash_next(name, segments.iter().sum(), slots)
    }
}

/// Flash-Next decode over the layouts a projected turn actually has: sections
/// sealed mid-chunk, so every boundary leaves a hole — some on the 4-token
/// quad grid (one pass per window) and some off it (a window taken in passes).
/// The 1225-token case is the daemon's own system prompt: 38 full chunks and a
/// 9-token tail, then the user turn in a fresh chunk. These run in the golden
/// gate against the same FP32 reference as the packed layouts, and in the
/// bench beside them so a hole's cost is a number.
pub fn flash_next_holed_scenarios() -> Vec<Scenario> {
    vec![
        // One misaligned hole: a window taken in two passes.
        flash_next_holed("fnh_b1_9_then_500", &[9, 500], 1),
        // The daemon's split: 1225-token prefix, 14-token user turn.
        flash_next_holed("fnh_b1_daemon_1225_14", &[1225, 14], 1),
        // Sections of the sizes a projected prompt carries, holes on and off
        // the grid.
        flash_next_holed("fnh_b1_sections", &[480, 9, 320, 7, 96, 25, 1100], 1),
        // Tiny sections: several holes inside single windows.
        flash_next_holed("fnh_b1_tiny_sections", &[5, 17, 3, 11, 32, 25, 6, 200], 1),
        // Batched: eight slots of the daemon's split.
        flash_next_holed("fnh_b8_daemon_1225_14", &[1225, 14], 8),
        // Deep, with a hole every ~500 tokens.
        flash_next_holed(
            "fnh_b1_8k_holed",
            &[
                489, 501, 511, 497, 503, 509, 499, 505, 495, 507, 493, 511, 489, 501, 511, 497, 8,
            ],
            1,
        ),
    ]
}

/// Flash-Next at shallow depth: the partial-tail layouts (ctx % 32 ≠ 0), a
/// single slice, and the split fan-out over a handful of slices — the regime
/// where a null-partial storm or a per-block prologue dominates. Part of the
/// default `compare` sweep.
pub fn flash_next_scenarios() -> Vec<Scenario> {
    vec![
        flash_next("fn_b1_ctx31", 31, 1),
        flash_next("fn_b1_ctx128", 128, 1),
        flash_next("fn_b1_ctx200", 200, 1),
        flash_next("fn_b1_ctx512", 512, 1),
        flash_next("fn_b1_ctx2048", 2048, 1),
        flash_next("fn_b8_ctx512", 512, 8),
        flash_next("fn_b8_ctx2048", 2048, 8),
    ]
}

/// Flash-Next at depth: single-session 8K → 128K, the regime the tile kernel
/// must hold FLAT in (per-token cost is one slice stage; the kernel is
/// bandwidth-bound on the arena bytes it reads). The 128K fixture stages a
/// ~2 GB host Q for its prefill, so this group is `bench`/`--scenarios` only.
pub fn flash_next_deep_scenarios() -> Vec<Scenario> {
    vec![
        flash_next("fn_b1_ctx8k", 8192, 1),
        flash_next("fn_b1_ctx32k", 32768, 1),
        flash_next("fn_b1_ctx128k", 131072, 1),
        flash_next("fn_b8_ctx8k", 8192, 8),
    ]
}

/// Qwen4-35B-A3B's full-attention shape, zend's model (16 query heads over 2
/// KV heads, head_dim 256, half-split RoPE, BF16 compute): eight heads a
/// group, so half the tile kernel's 16 MMA rows are the group's and half are
/// idle. The shape the reading adapter's kernels are measured on
/// (`docs/kv_reading_adapter.md` §3.3).
fn qwen4(name: &'static str, ctx: usize, slots: usize) -> Scenario {
    Scenario {
        name,
        n_q_head: 16,
        n_kv_head: 2,
        head_dim: 256,
        ctx_len: ctx,
        num_slots: slots,
        rope_interleaved: false,
        compute: DType::BF16,
        segments: PACKED,
    }
}

/// Qwen4 over a knowledge base's layout: sections placed one after another,
/// each in a fresh chunk, so every boundary leaves a hole.
fn qwen4_sections(name: &'static str, segments: &'static [usize], slots: usize) -> Scenario {
    Scenario {
        segments,
        ..qwen4(name, segments.iter().sum(), slots)
    }
}

/// A knowledge base of 40 sections of the sizes the files collection seals.
const KB_40: &[usize] = &[
    1225, 412, 980, 133, 2210, 57, 640, 1503, 301, 777, 1890, 95, 420, 1311, 260, 845, 1999, 71,
    512, 1088, 333, 1450, 205, 690, 1777, 140, 560, 1234, 88, 910, 1601, 245, 705, 1402, 190, 880,
    1555, 66, 455, 37,
];

/// Qwen4 decode and prefill, shallow to deep, packed and sectioned: the
/// reading adapter's before-and-after matrix.
pub fn qwen4_scenarios() -> Vec<Scenario> {
    vec![
        qwen4("q4_b1_ctx2k", 2048, 1),
        qwen4("q4_b1_ctx32k", 32768, 1),
        qwen4("q4_b8_ctx2k", 2048, 8),
        qwen4("q4_b8_ctx8k", 8192, 8),
        qwen4_sections("q4_b1_kb40", KB_40, 1),
        qwen4_sections("q4_b8_kb40", KB_40, 8),
        // Sections shorter than a window and off the 4-grid: classes that
        // change inside a tile, and come back within one.
        qwen4_sections(
            "q4_b2_small_sections",
            &[100, 40, 7, 300, 25, 3, 5, 64, 129],
            2,
        ),
    ]
}

/// Perf-focused scenarios for `bench`: **batch = 8** (so 8 query rows can fill
/// the INT8 MMA's M=16 dimension), GQA 3:1, hd128 (Llama-3.2-3B-ish), swept over
/// context depth. This is the regime Track A's INT8 path is meant to win in —
/// `bench` uses these by default when no `--scenarios` is given.
pub fn perf_scenarios() -> Vec<Scenario> {
    let mk = |name: &'static str, ctx: usize| Scenario {
        name,
        n_q_head: 24,
        n_kv_head: 8,
        head_dim: 128,
        ctx_len: ctx,
        num_slots: 8,
        rope_interleaved: true,
        compute: DType::F16,
        segments: PACKED,
    };
    vec![
        mk("perf_b8_ctx128", 128),
        mk("perf_b8_ctx512", 512),
        mk("perf_b8_ctx1024", 1024),
        mk("perf_b8_ctx2048", 2048),
    ]
}

/// Single-decode (batch = 1) deep-context scenarios — 4K / 8K / 16K / 32K. This
/// is the **most grid-starved** regime: without split-KV the grid is just
/// `1 * n_kv_head` blocks (≈0.04 waves on this GPU), so it's where flash-decoding
/// matters most and where the unbounded-context single-session latency lives.
/// Kept as its own group, separate from the batched [`perf_scenarios`], so the
/// future M-batch (batched-M / 1C) test can exclude these — a single decode row
/// has no batch dimension to fill the MMA's M axis. GQA 3:1, hd128 (matches the
/// `perf_scenarios` shape at batch 1). Batch-1 keeps even 32K KV well within
/// VRAM (≈134 MB for an f16 arena), where batch-8 at 32K would not fit.
pub fn single_decode_scenarios() -> Vec<Scenario> {
    let mk = |name: &'static str, ctx: usize| Scenario {
        name,
        n_q_head: 24,
        n_kv_head: 8,
        head_dim: 128,
        ctx_len: ctx,
        num_slots: 1,
        rope_interleaved: true,
        compute: DType::F16,
        segments: PACKED,
    };
    vec![
        mk("single_ctx4k", 4096),
        mk("single_ctx8k", 8192),
        mk("single_ctx16k", 16384),
        mk("single_ctx32k", 32768),
    ]
}

/// Codec-coverage grid for the `suite` command: hd128 GQA 3:1 (Llama-3.2-3B-ish,
/// the production shape), single (b1) and multi (b8) batch at shallow → mid
/// context (128 → 2048). Paired with [`quant_formats`](crate::formats::quant_formats)
/// this validates **every** compression codec at representative single- and
/// multi-batch shapes. Codec correctness is depth-independent (a quant/read bug
/// surfaces at ctx512 as readily as at 32K), so the aggressive formats only need
/// these cheap fixtures; the expensive deep regime is covered separately by
/// [`suite_deep_scenarios`] on the production INT8 formats alone.
pub fn suite_scenarios() -> Vec<Scenario> {
    let mk = |name: &'static str, ctx: usize, slots: usize| Scenario {
        name,
        n_q_head: 24,
        n_kv_head: 8,
        head_dim: 128,
        ctx_len: ctx,
        num_slots: slots,
        rope_interleaved: true,
        compute: DType::F16,
        segments: PACKED,
    };
    vec![
        // single batch (most grid-starved)
        mk("suite_b1_ctx128", 128, 1),
        mk("suite_b1_ctx512", 512, 1),
        mk("suite_b1_ctx2048", 2048, 1),
        // multi batch (fills the decode grid)
        mk("suite_b8_ctx128", 128, 8),
        mk("suite_b8_ctx512", 512, 8),
        mk("suite_b8_ctx2048", 2048, 8),
    ]
}

/// Depth / scale grid for the `suite` command: the *expensive* fixtures — deep
/// single-session context (8K → 32K) and large-batch scale (b16) — paired with
/// [`deep_formats`](crate::formats::deep_formats) (the production native-INT8
/// formats only). These exercise the deep-scan / split-KV path and the multi-slot
/// grid fill, which are codec-agnostic, so running the full quant set here is
/// overkill — and the deep fixtures are the slow ones to build. Batch-1 keeps even
/// 32K KV within VRAM (≈134 MB f16); the b16 row stresses the multi-slot grid at
/// the largest total-KV footprint the suite builds.
pub fn suite_deep_scenarios() -> Vec<Scenario> {
    let mk = |name: &'static str, ctx: usize, slots: usize| Scenario {
        name,
        n_q_head: 24,
        n_kv_head: 8,
        head_dim: 128,
        ctx_len: ctx,
        num_slots: slots,
        rope_interleaved: true,
        compute: DType::F16,
        segments: PACKED,
    };
    vec![
        // deep single-session
        mk("suite_b1_ctx8192", 8192, 1),
        mk("suite_b1_ctx16384", 16384, 1),
        mk("suite_b1_ctx32768", 32768, 1),
        // large-batch scale
        mk("suite_b16_ctx2048", 2048, 16),
    ]
}

/// Filter scenarios by a comma-separated list of names (`--scenarios a,b`).
pub fn select_scenarios(filter: &str) -> Result<Vec<Scenario>, String> {
    let mut universe = all_scenarios();
    universe.extend(flash_next_scenarios());
    universe.extend(flash_next_deep_scenarios());
    universe.extend(flash_next_holed_scenarios());
    universe.extend(qwen4_scenarios());
    universe.extend(perf_scenarios());
    universe.extend(single_decode_scenarios());
    universe.extend(suite_scenarios());
    universe.extend(suite_deep_scenarios());
    let mut out = Vec::new();
    let mut unknown = Vec::new();
    for want in filter
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        match universe.iter().find(|s| s.name == want) {
            Some(s) => out.push(s.clone()),
            None => unknown.push(want.to_string()),
        }
    }
    if !unknown.is_empty() {
        return Err(format!("unknown scenario name(s): {}", unknown.join(", ")));
    }
    Ok(out)
}
