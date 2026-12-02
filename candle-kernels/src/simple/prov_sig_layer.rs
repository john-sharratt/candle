// FFI binding for the version-2 provenance capture kernel: one signed layer's
// part of every token's signature, read from the R16 Q beside K
// (`prov_sig_layer.cu`, docs/provenance_selection_v2.md §9.1).
//
// A job is one block of one signed layer; its `n_kv_head × n_palette` Q band
// pointers are consecutive in `q_ptrs`, `[head][palette]`. Every token of the
// job gets `PART_BYTES` in `out`, job-major then token.

use std::ffi::c_void;

/// Bytes of one token's layer part: 64 of signs, 16 of levels, two f32 RMS.
pub const PART_BYTES: usize = 88;

extern "C" {
    // q_ptrs:    device i64[n_jobs * n_kv_head * n_palette] — R16 K-chunk base
    //            addresses, Q at +64 within each 128-byte dim group
    // place_of:  device u16[n_tables * head_dim] — a dim's place in each table
    // job_table: device u8[n_jobs] — the table each job's layer uses
    // out:       device u8[n_jobs * CHUNK_SIZE * PART_BYTES]
    // pairs, singles: the level layout's rotary pairs and singles
    // tau_q:     the level threshold in quarters (1.5 → 6)
    // Returns 0 on launch, 1 when the geometry is not one the kernel holds.
    pub fn run_prov_sig_layer(
        q_ptrs: *const i64,
        place_of: *const u16,
        job_table: *const u8,
        out: *mut c_void,
        n_jobs: i32,
        n_kv_head: i32,
        n_palette: i32,
        head_dim: i32,
        pairs: i32,
        singles: i32,
        tau_q: i32,
        stream: *mut c_void,
    ) -> i32;
}
