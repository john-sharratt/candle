// FFI binding for the version-2 probe rows kernel: a live probe's Q or K at
// its signed layers as int8 rows at the model's places, with a scale a head,
// read in place from its R16 blocks (`prov_probe_rows.cu`,
// docs/provenance_selection_v2.md §9.2).

use std::ffi::c_void;

extern "C" {
    // q_ptrs:     device i64[n_jobs * n_kv_head * n_palette] — R16 K-chunk bases
    // place_of:   device u16[n_tables * head_dim] — a dim's place, per layer
    // massive:    device u8[n_tables * head_dim] — 1 for a massive dim
    // job_table:  device u8[n_jobs] — each job's layer
    // job_block:  device i32[n_jobs] — each job's output block
    // rows:       device i8[n_blocks * CHUNK_SIZE * row_stride]
    // scales:     device f32[n_blocks * CHUNK_SIZE * row_scales]
    // value_off:  0 reads K, 64 reads Q
    // Returns 0 on launch, 1 when the geometry is not one the kernel holds.
    pub fn run_prov_probe_rows(
        q_ptrs: *const i64,
        place_of: *const u16,
        massive: *const u8,
        job_table: *const u8,
        job_block: *const i32,
        rows: *mut i8,
        scales: *mut f32,
        n_jobs: i32,
        n_kv_head: i32,
        n_palette: i32,
        head_dim: i32,
        value_off: i32,
        row_stride: i32,
        row_scales: i32,
        stream: *mut c_void,
    ) -> i32;
}
