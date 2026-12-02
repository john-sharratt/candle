//! The capture kernel's launcher: every (block, signed layer) job's layer
//! parts, read on the device from the R16 Q beside K
//! (`docs/provenance_selection_v2.md` §9.1, `candle-kernels/src/simple/prov_sig_layer.cu`).
//!
//! One upload (the band pointers, the orders as place tables, each job's
//! layer), one launch, one readback of 88 bytes a token. The parts are
//! assembled into records on the host ([`super::capture::assemble`]), where
//! the gap's saved parts for blocks it has converted meet them.

use core::ffi::c_void;

use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod, CudaDevice};
use candle::Result;
use candle_kernels::simple::prov_sig_layer::{run_prov_sig_layer, PART_BYTES};

use super::capture::{LayerPart, N_PALETTE};
use super::params::{SigParams, SIG_LAYERS};

/// Tokens a block holds (`candle_nn::kv_cache::CHUNK_SIZE`).
pub const BLOCK_TOKENS: usize = 32;

/// One job: a block of signed layer `layer` (0..3), its Q band pointers
/// `[head][palette]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureJob {
    pub layer: usize,
    pub q_ptrs: Vec<i64>,
}

/// Each layer's place table: `place_of[l][dim]`, the inverse of its order.
pub fn place_tables(params: &SigParams) -> Vec<u16> {
    let hd = params.head_dim;
    let mut out = vec![0u16; SIG_LAYERS * hd];
    for (l, order) in params.order.iter().enumerate() {
        for (p, &d) in order.iter().enumerate() {
            out[l * hd + d as usize] = p as u16;
        }
    }
    out
}

/// Every job's layer parts, `[job][token]`.
pub fn capture_parts(
    dev: &CudaDevice,
    params: &SigParams,
    jobs: &[CaptureJob],
) -> Result<Vec<[LayerPart; BLOCK_TOKENS]>> {
    let bands = params.n_kv_head * N_PALETTE;
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(j) = jobs
        .iter()
        .find(|j| j.q_ptrs.len() != bands || j.layer >= SIG_LAYERS)
    {
        return Err(candle::Error::Msg(format!(
            "signature capture: a job of layer {} with {} band pointers, not {bands}",
            j.layer,
            j.q_ptrs.len()
        )));
    }
    let ptrs: Vec<i64> = jobs.iter().flat_map(|j| j.q_ptrs.iter().copied()).collect();
    let table: Vec<u8> = jobs.iter().map(|j| j.layer as u8).collect();
    let places = place_tables(params);

    let stream = dev.cuda_stream();
    let d_ptrs = stream_memcpy_stod(&stream, &ptrs)?;
    let d_places = stream_memcpy_stod(&stream, &places)?;
    let d_table = stream_memcpy_stod(&stream, &table)?;
    let out_len = jobs.len() * BLOCK_TOKENS * PART_BYTES;
    // SAFETY: the kernel writes every byte of every job's parts.
    let mut d_out = unsafe { stream_alloc::<u8>(&stream, out_len) }?;
    let declined = {
        let (p_ptrs, _g1) = d_ptrs.device_ptr(&stream);
        let (p_places, _g2) = d_places.device_ptr(&stream);
        let (p_table, _g3) = d_table.device_ptr(&stream);
        let (p_out, _g4) = d_out.device_ptr_mut(&stream);
        // SAFETY: every pointer is sized for `jobs.len()` jobs as the kernel's
        // contract states, and held until the readback below.
        let declined = unsafe {
            run_prov_sig_layer(
                p_ptrs as *const i64,
                p_places as *const u16,
                p_table as *const u8,
                p_out as *mut c_void,
                jobs.len() as i32,
                params.n_kv_head as i32,
                N_PALETTE as i32,
                params.head_dim as i32,
                params.layout.pairs as i32,
                params.layout.singles as i32,
                (params.tau * 4.0).round() as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        stream.synchronize().map_err(candle::Error::wrap)?;
        declined
    };
    if declined != 0 {
        return Err(candle::Error::Msg(format!(
            "signature capture: the kernel holds no geometry of {} heads × {} dims",
            params.n_kv_head, params.head_dim
        )));
    }
    let bytes = stream.memcpy_dtov(&d_out).map_err(candle::Error::wrap)?;
    Ok(bytes
        .chunks_exact(BLOCK_TOKENS * PART_BYTES)
        .map(|job| {
            std::array::from_fn(|t| {
                let b: &[u8; PART_BYTES] = job[t * PART_BYTES..(t + 1) * PART_BYTES]
                    .try_into()
                    .expect("a part");
                LayerPart::from_bytes(b)
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use candle::Device;

    use super::super::capture::layer_part;
    use super::super::models::qwen4exp;
    use super::*;

    /// A value in multiples of ⅛ from −8 to 8, exact in f16, from a hash.
    fn value(job: usize, head: usize, dim: usize, token: usize) -> f32 {
        let mut x = (job * 1_000_003 + head * 7_919 + dim * 104_729 + token * 1_299_709) as u64;
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        ((x % 129) as f32 - 64.0) / 8.0
    }

    /// **The kernel's parts are the CPU reference's, byte for byte**, on
    /// Qwen4Exp's own orders: two jobs, L15 and L47, each a block of 32
    /// tokens laid out as R16 band chunks (Q at +64 in each dim's 128 bytes).
    #[test]
    fn the_kernel_writes_the_references_parts() {
        let Ok(device) = Device::new_cuda(0) else {
            return;
        };
        let Device::Cuda(dev) = &device else {
            return;
        };
        let params = qwen4exp::params();
        let (hd, nh) = (params.head_dim, params.n_kv_head);
        let sub = hd / N_PALETTE;
        let chunk_bytes = sub * 128;
        let job_layers = [0usize, 2];
        let bands = nh * N_PALETTE;
        let mut host = vec![0u8; job_layers.len() * bands * chunk_bytes];
        for j in 0..job_layers.len() {
            for h in 0..nh {
                for b in 0..N_PALETTE {
                    let base = (j * bands + h * N_PALETTE + b) * chunk_bytes;
                    for d in 0..sub {
                        for t in 0..BLOCK_TOKENS {
                            let q = half::f16::from_f32(value(j, h, b * sub + d, t));
                            let at = base + d * 128 + 64 + t * 2;
                            host[at..at + 2].copy_from_slice(&q.to_le_bytes());
                            // K beside it, which the kernel must not read.
                            host[base + d * 128 + t * 2] = 0xFF;
                        }
                    }
                }
            }
        }
        let stream = dev.cuda_stream();
        let d_host = stream_memcpy_stod(&stream, &host).unwrap();
        let base = {
            let (p, _g) = d_host.device_ptr(&stream);
            p as i64
        };
        let jobs: Vec<CaptureJob> = job_layers
            .iter()
            .enumerate()
            .map(|(j, &layer)| CaptureJob {
                layer,
                q_ptrs: (0..bands)
                    .map(|k| base + ((j * bands + k) * chunk_bytes) as i64)
                    .collect(),
            })
            .collect();
        let got = capture_parts(dev, &params, &jobs).unwrap();
        assert_eq!(got.len(), 2);
        for (j, (&layer, parts)) in job_layers.iter().zip(&got).enumerate() {
            for (t, part) in parts.iter().enumerate() {
                let q: Vec<f32> = (0..nh)
                    .flat_map(|h| (0..hd).map(move |d| value(j, h, d, t)))
                    .collect();
                let want = layer_part(&params, layer, &q);
                assert_eq!(
                    part.to_bytes(),
                    want.to_bytes(),
                    "job {j} (layer {layer}) token {t}"
                );
            }
        }
    }
}
