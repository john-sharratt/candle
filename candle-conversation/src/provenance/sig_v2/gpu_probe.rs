//! The probe rows kernel's launcher: a live probe's Q or K at the signed
//! layers, as the scan's int8 rows, read in place from its R16 blocks
//! (`docs/provenance_selection_v2.md` §3.2, §9.2,
//! `candle-kernels/src/simple/prov_probe_rows.cu`).

use core::ffi::c_void;

use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::cuda_backend::{stream_alloc, stream_memcpy_stod, CudaDevice};
use candle::Result;
use candle_kernels::simple::prov_probe_rows::run_prov_probe_rows;

use super::capture::N_PALETTE;
use super::gpu_capture::{place_tables, CaptureJob, BLOCK_TOKENS};
use super::params::{SigParams, SIG_LAYERS};
use super::probe::ProbeRows;

/// What a probe's rows are read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeValue {
    /// The queries, for phase 1 and the locks.
    Q,
    /// The keys, for reverse attention.
    K,
}

impl ProbeValue {
    /// The value's byte offset in an R16 dim group.
    fn offset(self) -> i32 {
        match self {
            ProbeValue::K => 0,
            ProbeValue::Q => 64,
        }
    }
}

/// Each layer's massive-dim flags, `[layer][dim]`.
fn massive_flags(params: &SigParams) -> Vec<u8> {
    let hd = params.head_dim;
    let mut out = vec![0u8; SIG_LAYERS * hd];
    for (l, dims) in params.massive.iter().enumerate() {
        for &d in dims {
            out[l * hd + d as usize] = 1;
        }
    }
    out
}

/// The rows of `n_blocks` blocks' tokens, `[block × 32 + token]`. Every block
/// is read at all three signed layers: `jobs[i]` is block `job_block[i]` at
/// `jobs[i].layer`, and each (block, layer) appears exactly once.
pub fn probe_rows_of(
    dev: &CudaDevice,
    params: &SigParams,
    jobs: &[CaptureJob],
    job_block: &[usize],
    n_blocks: usize,
    value: ProbeValue,
) -> Result<Vec<ProbeRows>> {
    let (hd, nh) = (params.head_dim, params.n_kv_head);
    let bands = nh * N_PALETTE;
    let mut seen = vec![false; n_blocks * SIG_LAYERS];
    for (j, &b) in jobs.iter().zip(job_block) {
        let at = b * SIG_LAYERS + j.layer;
        if b >= n_blocks || j.layer >= SIG_LAYERS || j.q_ptrs.len() != bands || seen[at] {
            return Err(candle::Error::Msg(format!(
                "probe rows: block {b} layer {} is out of range, misshapen or repeated",
                j.layer
            )));
        }
        seen[at] = true;
    }
    if jobs.len() != job_block.len() || seen.iter().any(|s| !s) {
        return Err(candle::Error::Msg(
            "probe rows: every block must be read at every signed layer".into(),
        ));
    }
    if n_blocks == 0 {
        return Ok(Vec::new());
    }
    let row_stride = SIG_LAYERS * nh * hd;
    let row_scales = SIG_LAYERS * nh;
    let n_tokens = n_blocks * BLOCK_TOKENS;
    let ptrs: Vec<i64> = jobs.iter().flat_map(|j| j.q_ptrs.iter().copied()).collect();
    let table: Vec<u8> = jobs.iter().map(|j| j.layer as u8).collect();
    let blocks: Vec<i32> = job_block.iter().map(|&b| b as i32).collect();

    let stream = dev.cuda_stream();
    let d_ptrs = stream_memcpy_stod(&stream, &ptrs)?;
    let d_places = stream_memcpy_stod(&stream, &place_tables(params))?;
    let d_massive = stream_memcpy_stod(&stream, &massive_flags(params))?;
    let d_table = stream_memcpy_stod(&stream, &table)?;
    let d_blocks = stream_memcpy_stod(&stream, &blocks)?;
    // SAFETY: every block is read at every layer (checked above), and each
    // job writes both heads' every place and scale, so every element is
    // written.
    let mut d_rows = unsafe { stream_alloc::<i8>(&stream, n_tokens * row_stride) }?;
    let mut d_scales = unsafe { stream_alloc::<f32>(&stream, n_tokens * row_scales) }?;
    let declined = {
        let (p_ptrs, _a) = d_ptrs.device_ptr(&stream);
        let (p_places, _b) = d_places.device_ptr(&stream);
        let (p_massive, _c) = d_massive.device_ptr(&stream);
        let (p_table, _d) = d_table.device_ptr(&stream);
        let (p_blocks, _e) = d_blocks.device_ptr(&stream);
        let (p_rows, _f) = d_rows.device_ptr_mut(&stream);
        let (p_scales, _g) = d_scales.device_ptr_mut(&stream);
        // SAFETY: every array is sized as the kernel's contract states, and
        // held until the readback below.
        let declined = unsafe {
            run_prov_probe_rows(
                p_ptrs as *const i64,
                p_places as *const u16,
                p_massive as *const u8,
                p_table as *const u8,
                p_blocks as *const i32,
                p_rows as *mut i8,
                p_scales as *mut f32,
                jobs.len() as i32,
                nh as i32,
                N_PALETTE as i32,
                hd as i32,
                value.offset(),
                row_stride as i32,
                row_scales as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        stream.synchronize().map_err(candle::Error::wrap)?;
        declined
    };
    if declined != 0 {
        return Err(candle::Error::Msg(format!(
            "probe rows: the kernel holds no geometry of {nh} heads × {hd} dims"
        )));
    }
    let rows = stream.memcpy_dtov(&d_rows).map_err(candle::Error::wrap)?;
    let scales = stream.memcpy_dtov(&d_scales).map_err(candle::Error::wrap)?;
    let layer_len = nh * hd;
    Ok((0..n_tokens)
        .map(|t| ProbeRows {
            values: std::array::from_fn(|l| {
                rows[t * row_stride + l * layer_len..t * row_stride + (l + 1) * layer_len].to_vec()
            }),
            scales: std::array::from_fn(|l| {
                scales[t * row_scales + l * nh..t * row_scales + (l + 1) * nh].to_vec()
            }),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use candle::Device;

    use super::super::models::qwen4exp;
    use super::super::probe::live_rows;
    use super::*;

    /// A value in multiples of ⅛ from −8 to 8, from a hash; L47's massive
    /// dims (18, 146, 147) at ±60 so they saturate.
    fn value(block: usize, layer: usize, head: usize, dim: usize, token: usize, k: bool) -> f32 {
        if layer == 2 && [18, 146, 147].contains(&dim) {
            return if (token + head).is_multiple_of(2) {
                60.0
            } else {
                -60.0
            };
        }
        let mut x = (block * 1_000_003
            + layer * 31_337
            + head * 7_919
            + dim * 104_729
            + token * 1_299_709
            + usize::from(k) * 15_485_863) as u64;
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        ((x % 129) as f32 - 64.0) / 8.0
    }

    /// **The kernel's rows are `live_rows`', element for element**, for Q and
    /// for K: two blocks at the three signed layers of Qwen4Exp, its massive
    /// dims saturating.
    #[test]
    fn the_kernel_writes_live_rows() {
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
        let bands = nh * N_PALETTE;
        let n_blocks = 2;
        let n_jobs = n_blocks * SIG_LAYERS;
        let mut host = vec![0u8; n_jobs * bands * chunk_bytes];
        let mut jobs_meta = Vec::new();
        for b in 0..n_blocks {
            for l in 0..SIG_LAYERS {
                let j = jobs_meta.len();
                jobs_meta.push((l, b));
                for h in 0..nh {
                    for band in 0..N_PALETTE {
                        let base = (j * bands + h * N_PALETTE + band) * chunk_bytes;
                        for d in 0..sub {
                            for t in 0..BLOCK_TOKENS {
                                let dim = band * sub + d;
                                for (k, off) in [(true, 0usize), (false, 64)] {
                                    let v = half::f16::from_f32(value(b, l, h, dim, t, k));
                                    let at = base + d * 128 + off + t * 2;
                                    host[at..at + 2].copy_from_slice(&v.to_le_bytes());
                                }
                            }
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
        let jobs: Vec<CaptureJob> = jobs_meta
            .iter()
            .enumerate()
            .map(|(j, &(layer, _))| CaptureJob {
                layer,
                q_ptrs: (0..bands)
                    .map(|k| base + ((j * bands + k) * chunk_bytes) as i64)
                    .collect(),
            })
            .collect();
        let job_block: Vec<usize> = jobs_meta.iter().map(|&(_, b)| b).collect();
        for (value_kind, is_k) in [(ProbeValue::Q, false), (ProbeValue::K, true)] {
            let got = probe_rows_of(dev, &params, &jobs, &job_block, n_blocks, value_kind).unwrap();
            assert_eq!(got.len(), n_blocks * BLOCK_TOKENS);
            for b in 0..n_blocks {
                for t in 0..BLOCK_TOKENS {
                    let x: [Vec<f32>; SIG_LAYERS] = std::array::from_fn(|l| {
                        (0..nh)
                            .flat_map(|h| (0..hd).map(move |d| value(b, l, h, d, t, is_k)))
                            .collect()
                    });
                    let want = live_rows(&params, [&x[0], &x[1], &x[2]]);
                    assert_eq!(
                        got[b * BLOCK_TOKENS + t],
                        want,
                        "{value_kind:?} block {b} token {t}"
                    );
                }
            }
        }
        // L47's massive dims saturate at ±127.
        let any =
            &probe_rows_of(dev, &params, &jobs, &job_block, n_blocks, ProbeValue::Q).unwrap()[0];
        let place_18 = params.order[2].iter().position(|&d| d == 18).unwrap();
        assert_eq!(any.values[2][place_18].abs(), 127);
    }
}
