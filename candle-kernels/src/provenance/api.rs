//! FFI bindings for the version-2 provenance scan kernels
//! (`docs/provenance_selection_v2.md` §9.3): the paged scan, its per-head
//! passes, and the fused phase-lock score.
//!
//! One scan launch scores a wave of probes against the resident gallery,
//! emitting per-(query token, signed layer, SEGMENT) votes. A segment is a
//! file or a competition: its gallery slots and cases are contiguous ranges,
//! so each segment's mean and spread are its own, in ONE launch.

use core::ffi::c_void;

/// One probe token's statistics in one segment, as the scan's statistics mode
/// writes them — the C `BdpStats` of `bdp_vote.cuh`, field for field: the
/// leading and runner-up cases' best readings as order-preserving words (`0`
/// for none) and their GLOBAL case ids (`-1` when fewer cases scored), and
/// the reading sum (two's complement) and sum of squares over the segment's
/// scanned tokens.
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
    /// Launch the version-2 scan (`bdp_v2.cu`): INT8 MMA of each probe
    /// token's int8 row at a launch group's signed layer against the gallery's
    /// stored values `s · (1 + L)`, signed statistics per case.
    ///
    /// - `gallery_case`: one GLOBAL case id per page entry (device).
    /// - `probe_rows`: `n_probe_tokens × row_stride` bytes (device), a token's
    ///   three layers of 512 int8 values, each layer at `layer × 512`.
    /// - `group_layer`: `n_groups` (device) — each launch group's layer in a
    ///   row.
    /// - `seg_tok_count`: `n_segments + 1` prefix of the tokens each segment
    ///   scans — its vote's mean and spread are over them (device).
    /// - `seg_case_start`: `n_segments + 1` prefix of each segment's cases
    ///   (device).
    /// - `page_ptr[page × n_groups + g]`: group `g`'s region in the page — its
    ///   32 slots' signs (64 bytes each), then their level bits (16 each).
    ///   Slot `j` of the scan is slot `j & 31` of page `entry_page[j >> 5]`,
    ///   scanned when bit `j & 31` of `entry_slots[j >> 5]` is set.
    /// - `seg_top_k`: `n_segments` (device) — how many cases a probe token
    ///   votes for in each segment, `1..=BDP_MAX_TOP_K`; null ⇒ 1. At 1 a token
    ///   votes `z × margin` for its leading case; at `k` for each of its best
    ///   `k`, case `r` by `z_r × (a_r − a_{k+1})`, over the segment's mean when
    ///   there is no `k+1`-th case.
    /// - `n_slots`: page entries × 32.
    /// - `max_k`: votes per output row, at least every segment's `seg_top_k`.
    /// - `out_case` / `out_vote`: `n_probe_tokens × n_groups × n_segments ×
    ///   max_k` (device) — each row's voted GLOBAL cases best first (`-1` past
    ///   the last) and their votes.
    /// - `out_stats`: null for votes; otherwise the statistics mode — one
    ///   [`BdpStats`] per row (device), and `out_case` / `out_vote` are not
    ///   written.
    ///
    /// Each segment's cases must be non-decreasing over the scan order (the
    /// index builder sorts its windows by case). Returns 0 on success, 1 when
    /// this device or geometry cannot run it, or a negative stage-encoded
    /// cudaError.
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

    /// The phase lock's first launch (`prov_lock_score.cu`,
    /// docs/provenance_selection_v2.md §5.7): each question row's spread over
    /// the pool, and the sections of a sample it reaches θ in — how common
    /// its lock is.
    ///
    /// - `page_ptr[page × 3 + l]`, `page_head[page]`, `entry_page`,
    ///   `entry_slots`, `n_slots`: the gallery, as `run_bdp_v2_heads` reads it.
    /// - `scale_lut`: 256 f32, a scale byte's magnitude.
    /// - `probe_rows`: every question's rows back to back, `row_stride` bytes
    ///   each (three layers of 512 int8); `probe_scales`: `rows × 3 × 2` f32.
    /// - `q_rows`: HOST, `n_questions` — each question's rows, 1 to 72, and
    ///   2048 rows in all at most.
    /// - `sec_slot`, `sec_len`: HOST, `n_sections` — each section's slots, a
    ///   contiguous range of scanned slots in token order. Every scanned slot
    ///   is in one section: the sections are the pool the spreads are over.
    /// - `sample`: HOST, `n_sample` — the sections, by index, the hits are
    ///   counted in.
    /// - `seg_tokens`: the columns one CTA reads of a section.
    /// - `theta`: the threshold on the three layers' `D − A` added, in levels
    ///   (1/1024ths of a row's spread), above 0.
    /// - `out_sd`: `rows × 3` f32 (device) — each row's spread at each layer.
    /// - `out_hit`: `rows × n_sample` u8 (device) — 1 where the row reaches
    ///   `theta` at any pair of the sample's section, else 0.
    ///
    /// Returns 0, 1 when the device or the shape cannot run it, or a negative
    /// stage-encoded cudaError.
    pub fn run_prov_lock_count(
        page_ptr: *const u64,
        page_head: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        n_slots: i32,
        scale_lut: *const f32,
        probe_rows: *const i8,
        row_stride: i32,
        probe_scales: *const f32,
        q_rows: *const i32,
        n_questions: i32,
        sec_slot: *const i32,
        sec_len: *const i32,
        n_sections: i32,
        sample: *const i32,
        n_sample: i32,
        seg_tokens: i32,
        theta: i32,
        out_sd: *mut f32,
        out_hit: *mut u8,
        stream: *mut c_void,
    ) -> i32;

    /// The phase-lock score, fused (`prov_lock_score.cu`,
    /// docs/provenance_selection_v2.md §5): each question's best ordered run
    /// in each section of the pool, from both sides' signatures with their
    /// magnitudes — `sig_v2::lock_score`'s score, exactly, given the same
    /// spreads and weights.
    ///
    /// - The gallery, `probe_rows`, `probe_scales`, `q_rows`, `sec_slot`,
    ///   `sec_len`, `seg_tokens` and `theta` as [`run_prov_lock_count`]
    ///   takes them; every section is scored.
    /// - `sd`: `rows × 3` f32 (device) — each row's spread at each layer, as
    ///   [`run_prov_lock_count`] measured it.
    /// - `row_weight`: `rows` f32 (device) — what each row's pairs are
    ///   multiplied by in a run's sum; whether a pair joins a run is decided
    ///   unweighted.
    /// - `out_score`: `n_questions × n_sections` u32 (device) — each section's
    ///   largest weighted run sum, 0 where no pair reaches `theta`.
    ///
    /// Returns 0, 1 when the device or the shape cannot run it, or a negative
    /// stage-encoded cudaError.
    pub fn run_prov_lock_score(
        page_ptr: *const u64,
        page_head: *const u64,
        entry_page: *const u32,
        entry_slots: *const u32,
        n_slots: i32,
        scale_lut: *const f32,
        probe_rows: *const i8,
        row_stride: i32,
        probe_scales: *const f32,
        q_rows: *const i32,
        n_questions: i32,
        sec_slot: *const i32,
        sec_len: *const i32,
        n_sections: i32,
        seg_tokens: i32,
        theta: i32,
        sd: *const f32,
        row_weight: *const f32,
        out_score: *mut u32,
        stream: *mut c_void,
    ) -> i32;

    /// Bytes of device scratch [`run_prov_dedup_codes`] needs for
    /// `n_tokens` tokens.
    pub fn prov_dedup_codes_scratch(n_tokens: i32) -> usize;

    /// The gallery dedup codebook's naming (`prov_dedup_codes.cu`,
    /// docs/gallery_dedup.md §1): every token's code, its nearest coarse
    /// code's slot × `fanout` plus its nearest fine code within it, under
    /// Hamming distance, the first on a tie. Four launches on `stream`: the
    /// coarse codes, a plan of each coarse code's tiles, the tokens ordered by
    /// coarse code, and the fine codes a tile at a time.
    ///
    /// - `records`: device, `n_tokens` records of `record_words` words each
    ///   (even), a token's 24 sign words starting `signs_at` words (even)
    ///   into its record; 16-byte aligned.
    /// - `coarse`: device, `n_coarse × 24` words, `1..=64` codes.
    /// - `fine`: device, every coarse code's fine codes back to back, 24
    ///   words each, at most 64 a coarse code; `fine_start`: device, the
    ///   `n_coarse + 1` prefix of where each coarse code's fine codes start. A
    ///   coarse code with none names fine code 0.
    /// - `scratch`: device, [`prov_dedup_codes_scratch`] bytes, 256-byte
    ///   aligned; nothing in it is read before the launches write it.
    /// - `out`: device, `n_tokens` codes.
    ///
    /// Returns 0 on launch, 1 when the shape cannot run, or a negated
    /// cudaError.
    pub fn run_prov_dedup_codes(
        records: *const u64,
        record_words: i32,
        signs_at: i32,
        n_tokens: i32,
        coarse: *const u64,
        n_coarse: i32,
        fine: *const u64,
        fine_start: *const i32,
        fanout: i32,
        scratch: *mut c_void,
        out: *mut u32,
        stream: *mut c_void,
    ) -> i32;

    /// Phase 3, forward attention on Q2_K K pages (`prov_forward_q2k.cu`,
    /// docs/provenance_selection_v2.md §9.11): each segment's partial online
    /// softmax, per head and query row.
    ///
    /// - `k_pages`: device, a flat table of K page addresses (5,376 B each for
    ///   two heads: `[head][token]` of 84-byte Q2_K blocks).
    /// - `queries`: device, `[row][head][256]` f32, `row_stride` floats a row;
    ///   `q_row0`, `q_rows`: device, each question's first row and rows, at
    ///   most `max_rows` (≤ 128).
    /// - `seg_q`, `seg_page0`, `seg_pages`, `seg_tokens`: device, each
    ///   segment's question, first table entry, pages and tokens.
    /// - `scale`: the logit's scale, `1 / √256`.
    /// - `out`: device, `n_segs × n_heads × 128 × 6` f32 — per (segment, head,
    ///   row) the largest scaled logit, then `Σ exp(T (x − max))` at each
    ///   temperature `T` = 1, 2, 4, 8, 16 (fixed: the kernel takes one
    ///   exponential a logit and squares it); rows past a question's are left
    ///   as they were. The query goes in at half precision, about 10⁻³ logits.
    ///
    /// Returns 0 on launch, 1 when the shape cannot run, or a negated
    /// cudaError.
    pub fn run_prov_forward_q2k(
        k_pages: *const u64,
        queries: *const f32,
        row_stride: i32,
        q_row0: *const i32,
        q_rows: *const i32,
        max_rows: i32,
        seg_q: *const i32,
        seg_page0: *const i32,
        seg_pages: *const i32,
        seg_tokens: *const i32,
        n_segs: i32,
        n_heads: i32,
        scale: f32,
        out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
}
