// FFI bindings for the PLE row dequant kernels.
//
// Both widen gathered quantized table records to F32 on the device — the receive
// half of the quantized PLE transfer; see `simple/ple_gather_dequant.cu`. The row
// width `n_elems` is a runtime argument (a multiple of 32), so one binding serves
// every table width a format allows. Parity with the CPU codecs is pinned by
// `qwen4exp::ple_cache` tests.
//
//   run_ple_dequant_q8     — Q8_0 records   (n_elems/32 * 34 bytes per row)
//   run_ple_dequant_iq4nl  — IQ4_NL records (n_elems/32 * 18 bytes per row)
//
//   records: device u8[n_rows * row_bytes]
//   out:     device f32[n_rows * n_elems]
//   stream:  cudaStream_t

use std::ffi::c_void;

extern "C" {
    pub fn run_ple_dequant_q8(
        records: *const u8,
        out: *mut f32,
        n_rows: i32,
        n_elems: i32,
        stream: *mut c_void,
    );
    pub fn run_ple_dequant_iq4nl(
        records: *const u8,
        out: *mut f32,
        n_rows: i32,
        n_elems: i32,
        stream: *mut c_void,
    );
}
