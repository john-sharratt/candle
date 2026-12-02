//! FFI binding for the batched Binary Directional Provenance (BDP) flat scan.
//!
//! One launch scores a wave of probes against a resident gallery, emitting the
//! per-(query-token, layer-group, SEGMENT) `(leading_case, z*margin)` pairs. The
//! needle gate + per-case tally run host-side (identical to the CPU reference).
//! A segment is a code-read file / timeline: the gallery tokens are sorted by
//! segment and each segment owns a contiguous token AND case range, so z/margin
//! are per-segment (the belief scan's per-file normalization) in ONE launch. The
//! non-segmented global-z scan is `n_segments == 1`.

use core::ffi::c_void;

/// One probe token's statistics in one segment, as the scan's statistics mode
/// writes them — the C `BdpStats` of `bdp_vote.cuh`, field for field: the
/// leading and runner-up cases' best agreements and their GLOBAL case ids
/// (`-1` when fewer cases scored), and the agreement sum and sum of squares
/// over the segment's scanned tokens.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BdpStats {
    pub a1: u32,
    pub c1: i32,
    pub a2: u32,
    pub c2: i32,
    pub sum: u64,
    pub sumsq: u64,
}

extern "C" {
    /// Launch the segmented batched BDP scan on `stream`.
    ///
    /// - `gallery_words`: group-major `[group][token][gw]` sign words, tokens
    ///   sorted by segment, device ptr. Total tokens = `seg_tok_start[n_segments]`.
    /// - `gallery_case`: GLOBAL case ids, device ptr — one per token
    ///   (contiguous), one per page entry (paged).
    /// - `probe_words`: `n_probe_tokens * wpt` sign words (token-major), device ptr.
    /// - `seg_tok_start` / `seg_case_start`: `n_segments+1` prefix boundaries —
    ///   segment `s` owns tokens (paged: slots) `[seg_tok_start[s],
    ///   seg_tok_start[s+1])` and cases `[seg_case_start[s], seg_case_start[s+1])`,
    ///   device ptrs.
    /// - `seg_tok_count`: `n_segments+1` prefix of the tokens each segment
    ///   actually scans — its vote's mean and spread are over them. Contiguous:
    ///   `seg_tok_start` itself.
    /// - `page_ptr` / `entry_page` / `entry_slots`: the PAGED gallery (resident
    ///   arena). `page_ptr` is `n_pages * n_groups` absolute device addresses,
    ///   `page_ptr[page * n_groups + g]` group `g`'s strip in that page. Slot `j`
    ///   of the scan is slot `j & 31` of page `entry_page[j >> 5]`, scanned when
    ///   bit `j & 31` of `entry_slots[j >> 5]` is set. All null ⇒ the CONTIGUOUS
    ///   layout in `gallery_words` (with `gallery_words` null in the paged case).
    /// - `seg_top_k`: `n_segments` (device) — how many cases a probe token votes
    ///   for in each segment, `1..=BDP_MAX_TOP_K`; null ⇒ 1 for every segment.
    ///   At 1 a token votes `z × margin` for its leading case; at `k` for each
    ///   of its best `k`, case `r` by `z_r × (a_r − a_k)`.
    /// - `n_groups` / `gw` / `wpt`: folded-signature geometry (`wpt = n_groups*gw`).
    /// - `max_seg_cases`: the largest segment's case count (shared-mem stride).
    /// - `max_k`: votes per output row, at least every segment's `seg_top_k`.
    /// - `out_case` / `out_vote`: `n_probe_tokens * n_groups * n_segments *
    ///   max_k` outputs (device) — per (query token, group, segment) row, its
    ///   voted GLOBAL cases best first (`-1` past the last) and their votes.
    /// - `out_stats`: null for votes; otherwise the **statistics mode** — one
    ///   [`BdpStats`] per (query token, group, segment) row (device), in the
    ///   rows' order, and `out_case` / `out_vote` are not written.
    /// - `stream`: the CUDA stream handle so the kernel orders with the copies.
    pub fn run_batched_bdp_scan(
        gallery_words: *const u64,
        gallery_case: *const u32,
        probe_words: *const u64,
        seg_tok_start: *const i32,
        seg_tok_count: *const i32,
        seg_case_start: *const i32,
        page_ptr: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        seg_top_k: *const i32,
        n_probe_tokens: i32,
        n_groups: i32,
        n_segments: i32,
        max_seg_cases: i32,
        gw: i32,
        wpt: i32,
        max_k: i32,
        out_case: *mut i32,
        out_vote: *mut f32,
        out_stats: *mut BdpStats,
        stream: *mut c_void,
    );

    /// Whether the BMMA backend can run on the current device: b1 tensor-core
    /// hardware (sm_75..sm_89) AND a loadable kernel image in the embedded
    /// fatbin (probed via `cudaFuncGetAttributes` — SASS is minor-version
    /// specific, so capability alone over-promises). The caller falls down its
    /// backend ladder when this reports 0.
    pub fn bdp_bmma_supported() -> i32;

    /// Launch the tensor-core (b1 BMMA) BDP scan on `stream` — the PAGED gallery
    /// only (`page_ptr`, `entry_page` and `entry_slots` required, `gw == 8`),
    /// over `n_slots` slots (`entries × 32`). Emits the same `(out_case,
    /// out_vote)` layout as [`run_batched_bdp_scan`]; the integer per-case
    /// statistics are identical to the scalar kernel's, and the float finalize
    /// is the shared `bdp_vote`, its `n` each segment's `seg_tok_count`.
    /// Requires each segment's gallery cases to be non-decreasing over the scan
    /// order (the index builder sorts its windows by case). Returns 0 on
    /// success, 1 when this device/geometry cannot run the BMMA path, or a
    /// negative cudaError code.
    pub fn run_bmma_bdp_scan(
        gallery_case: *const u32,
        probe_words: *const u64,
        seg_tok_count: *const i32,
        seg_case_start: *const i32,
        page_ptr: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        seg_top_k: *const i32,
        n_slots: i32,
        n_probe_tokens: i32,
        n_groups: i32,
        n_segments: i32,
        n_cases: i32,
        gw: i32,
        wpt: i32,
        max_k: i32,
        out_case: *mut i32,
        out_vote: *mut f32,
        out_stats: *mut BdpStats,
        stream: *mut c_void,
    ) -> i32;

    /// Whether the IMMA backend can run on the current device: INT8 MMA
    /// hardware (sm_80+) AND a loadable kernel image in the embedded fatbin
    /// (the build ships sm_89 and sm_120 SASS + compute_120 PTX — probed via
    /// `cudaFuncGetAttributes`, so the answer tracks the build's arch set).
    pub fn bdp_imma_supported() -> i32;

    /// Launch the version-2 scan (`bdp_v2.cu`, docs/provenance_selection_v2.md
    /// §9.3): INT8 MMA of each probe token's int8 row at a launch group's
    /// signed layer against the gallery's stored values `s · (1 + L)`, signed
    /// statistics per case.
    ///
    /// - `probe_rows`: `n_probe_tokens × row_stride` bytes (device), a token's
    ///   three layers of 512 int8 values, each layer at `layer × 512`.
    /// - `group_layer`: `n_groups` (device) — each launch group's layer in a
    ///   row.
    /// - `page_ptr[page × n_groups + g]`: group `g`'s region in the page — its
    ///   32 slots' signs (64 bytes each), then their level bits (16 each).
    /// - Everything else as [`run_imma_bdp_scan`]. Votes rank cases by their
    ///   best reading; statistics carry it as `x ^ 0x8000_0000` and the sums
    ///   in two's complement.
    ///
    /// Returns 0 on success, 1 when this device or geometry cannot run it, or
    /// a negative stage-encoded cudaError.
    pub fn run_bdp_v2_scan(
        gallery_case: *const u32,
        probe_rows: *const i8,
        group_layer: *const i32,
        seg_tok_count: *const i32,
        seg_case_start: *const i32,
        page_ptr: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        seg_top_k: *const i32,
        n_slots: i32,
        n_probe_tokens: i32,
        n_groups: i32,
        n_segments: i32,
        n_cases: i32,
        row_stride: i32,
        max_k: i32,
        out_case: *mut i32,
        out_vote: *mut f32,
        out_stats: *mut BdpStats,
        stream: *mut c_void,
    ) -> i32;

    /// Launch one per-head pass of the version-2 scan (`bdp_v2_heads.cu`,
    /// docs/provenance_selection_v2.md §4.2, §6.2–§6.3). `mode` 0 is phase 1's
    /// scaled reading, 1 reverse attention's largest logit per (case, head),
    /// 2 its exp-sum against `max_in` (a mode-1 output) at temperature `temp`.
    ///
    /// - `probe_scales`: `n_probe_tokens × 3 × 2` f32 — each row's head
    ///   scales per layer.
    /// - `page_head[page]`: the page's header strip, 16 bytes a slot.
    /// - `scale_lut`: 256 f32, a scale byte's magnitude.
    /// - Outputs are accumulators the caller zeroes: mode 0 writes `out_max`
    ///   (order-preserving float words), `out_sum`, `out_sq`, each
    ///   `[probe][group][case]`; mode 1 `out_max` and mode 2 `out_sum`, each
    ///   `[probe][group][case][head]`.
    ///
    /// Returns 0 on launch, 1 when the device or geometry cannot run it, or
    /// a negated cudaError.
    pub fn run_bdp_v2_heads(
        mode: i32,
        gallery_case: *const u32,
        probe_rows: *const i8,
        probe_scales: *const f32,
        group_layer: *const i32,
        page_ptr: *const u64,
        page_head: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        scale_lut: *const f32,
        max_in: *const u32,
        temp: f32,
        n_slots: i32,
        n_probe_tokens: i32,
        n_groups: i32,
        n_cases: i32,
        row_stride: i32,
        out_max: *mut u32,
        out_sum: *mut f32,
        out_sq: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Phase locks' pair matrix (`bdp_v2_pairs.cu`, docs/provenance_selection_v2.md
    /// §5.6): `z_out[slot × n_q + i] = Σ_l w_l · (acc_l − μ_l) / σ_l` for every
    /// scanned slot of the pool, the probe rows being the question window.
    /// `page_ptr` is `[page][3]` (every signed layer); `w`, `mu`, `sigma` are
    /// HOST arrays of 3. Returns 0, 1 when the device or geometry cannot run
    /// it, or a negated cudaError.
    pub fn run_bdp_v2_pairs(
        gallery_case: *const u32,
        probe_rows: *const i8,
        page_ptr: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        w: *const f32,
        mu: *const f32,
        sigma: *const f32,
        n_slots: i32,
        n_q: i32,
        row_stride: i32,
        z_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Phase locks' filter, threshold and runs (`prov_lock.cu`) over the pair
    /// matrix, section `s` the slots `[sec_slot[s], sec_slot[s] + sec_len[s])`.
    /// `hist` (1024), `sec_peak`, `run_at_peak`, `longest`, `long_runs`
    /// (`n_sections` each) are accumulators the caller zeroes; `f_out` is
    /// written whole and `theta` receives θ. A section's peak word is the
    /// order-preserving word of its peak above the complement of its row-order
    /// index. Returns 0, 1 on an empty launch, or a negated cudaError.
    pub fn run_prov_lock(
        z: *const f32,
        sec_slot: *const i32,
        sec_len: *const i32,
        n_sections: i32,
        max_len: i32,
        n_q: i32,
        f_out: *mut f32,
        hist: *mut u32,
        theta: *mut f32,
        sec_peak: *mut u64,
        run_at_peak: *mut u32,
        longest: *mut u32,
        long_runs: *mut u32,
        stream: *mut c_void,
    ) -> i32;

    /// Launch the INT8 tensor-core (IMMA) BDP scan — the Blackwell-portable
    /// twin of [`run_bmma_bdp_scan`]: identical inputs, contract, and integer
    /// statistics (0/1-encoded operands accumulate `m11 = popc(q AND t)`, and
    /// `agreement = 512 - popc(q) - popc(t) + 2*m11` exactly), with the shared
    /// finalize emitting bit-matching votes.
    pub fn run_imma_bdp_scan(
        gallery_case: *const u32,
        probe_words: *const u64,
        seg_tok_count: *const i32,
        seg_case_start: *const i32,
        page_ptr: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        seg_top_k: *const i32,
        n_slots: i32,
        n_probe_tokens: i32,
        n_groups: i32,
        n_segments: i32,
        n_cases: i32,
        gw: i32,
        wpt: i32,
        max_k: i32,
        out_case: *mut i32,
        out_vote: *mut f32,
        out_stats: *mut BdpStats,
        stream: *mut c_void,
    ) -> i32;
}
