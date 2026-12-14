//! The decode-width pre-mix in one launch: [`super::hc_mix`]'s grouped norm, the stacked down
//! projection, the SiLU'd up projection and the stream collapse as the phases of one cooperative
//! grid (`candle-kernels/src/quantized/hc_premix.cuh`).
//!
//! The separate chain is four launches whose every boundary is a grid-wide dependency, and at
//! decode width each runs a few microseconds against ~4.6 MB of weights the card could stream in
//! ~5.5. The fused kernel puts each block's weights in flight before it waits on the phase before
//! it and joins the phases with counters, so the dependencies overlap the weight traffic instead
//! of following it. Its
//! outputs are the chain's bit for bit: the same norm tree, the same per-tile folds in the same
//! order, the same quantizer.
//!
//! # Scratch
//!
//! The launch keeps three buffers off the wave arena — `xn`'s q8a128 operand (read by the down
//! phase, never by the caller), the per-stream-row reciprocal RMS, and the sync words — one set
//! per stream, allocated when a module is built ([`ensure_scratch`]) at the fixed caps of
//! [`HC_PREMIX_MAX_ROWS`] rows and [`SCRATCH_HC_DIM`] wide-residual columns. Stream order makes
//! the reuse sound: a launch has read everything it wrote and returned the sync words to zero
//! before the next launch on the stream starts. This is the split-K scratch's arrangement
//! (`candle-core/src/quantized/cuda/split_k.rs`).

use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex, OnceLock};

use candle::cuda_backend::cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use candle::quantized::cuda::{produce_q8a128, Q8a128Operand};
use candle::quantized::{GgmlDType, SumScale};
use candle::wave_provenance::WaveTicket;
use candle::{CudaDevice, DType, Result, Tensor};
use candle_kernels::quantized::{
    hc_premix_plan, qmm_last_launch_error, qmm_last_launch_site, run_hc_premix, MatmulStatus,
    HC_PREMIX_MAX_ROWS, HC_PREMIX_SYNC_WORDS,
};

use crate::models::quantized_matmul::QMatMul;
use crate::models::qwen4exp::device_operand::with_operand;
use crate::models::wave_buffers::wave_empty_ticketed;

/// The widest residual (`hc · d`) the scratch's `xn` operand holds.
pub const SCRATCH_HC_DIM: usize = 16_384;
/// Stream-rows (`rows · hc`) the scratch's reciprocal RMS holds.
const SCRATCH_RS: usize = HC_PREMIX_MAX_ROWS * 16;

/// One stream's scratch.
struct Scratch {
    xn_q8: CudaSlice<u8>,
    rs: CudaSlice<f32>,
    sync: CudaSlice<u32>,
}

/// Every stream's scratch, keyed by the stream's address.
fn registry() -> &'static Mutex<HashMap<usize, Arc<Scratch>>> {
    static REG: OnceLock<Mutex<HashMap<usize, Arc<Scratch>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_key(stream: &CudaStream) -> usize {
    stream as *const CudaStream as usize
}

/// Bytes of a q8a128 operand of `rows × cols`: 1,152 per eight 128-wide tiles.
fn q8a128_bytes(rows: usize, cols: usize) -> usize {
    (rows * cols / 128).div_ceil(8) * 1152
}

/// Allocate `dev`'s stream scratch now, if it does not exist yet — when a module is built, so no
/// forward allocates it.
pub fn ensure_scratch(dev: &CudaDevice) -> Result<()> {
    let key = stream_key(&dev.cuda_stream());
    let mut reg = registry()
        .lock()
        .map_err(|_| candle::Error::Msg("hc premix scratch registry poisoned".into()))?;
    if reg.contains_key(&key) {
        return Ok(());
    }
    let s = Arc::new(Scratch {
        // Every tile the down phase reads is written by the norm phase first.
        xn_q8: unsafe { dev.alloc::<u8>(q8a128_bytes(HC_PREMIX_MAX_ROWS, SCRATCH_HC_DIM))? },
        // Written by the norm phase before any reader is released.
        rs: unsafe { dev.alloc::<f32>(SCRATCH_RS)? },
        // Read before written: the counters count up from zero.
        sync: dev.alloc_zeros::<u32>(HC_PREMIX_SYNC_WORDS)?,
    });
    reg.insert(key, s);
    Ok(())
}

fn scratch(stream: &CudaStream) -> Result<Arc<Scratch>> {
    let reg = registry()
        .lock()
        .map_err(|_| candle::Error::Msg("hc premix scratch registry poisoned".into()))?;
    reg.get(&stream_key(stream)).cloned().ok_or_else(|| {
        candle::Error::Msg(
            "hc premix: no scratch on this stream — a module creates it when it is built \
             (`HcWeightsKo::from_weights`), so this module was built on another stream"
                .into(),
        )
    })
}

/// Whether a module of this geometry runs fused on the current device (`hc_premix_plan`): asked
/// once, when the module is built.
pub fn fits(hc: usize, d: usize, nd: usize, r: usize) -> Result<bool> {
    if hc * d > SCRATCH_HC_DIM || hc * HC_PREMIX_MAX_ROWS > SCRATCH_RS {
        return Ok(false);
    }
    let code = unsafe { hc_premix_plan(hc as i32, d as i32, nd as i32, r as i32) };
    match MatmulStatus::from_code(code) {
        MatmulStatus::Ok => Ok(true),
        MatmulStatus::BadSplit => Ok(false),
        _ => launch_error(code, "hc premix plan").map(|_| false),
    }
}

fn launch_error(code: i32, what: &str) -> Result<()> {
    let status = MatmulStatus::from_code(code);
    match status.failure() {
        None => Ok(()),
        Some(reason) => {
            // SAFETY: both return static strings the launcher's own thread wrote.
            let (error, site) = unsafe {
                (
                    CStr::from_ptr(qmm_last_launch_error()).to_string_lossy(),
                    CStr::from_ptr(qmm_last_launch_site()).to_string_lossy(),
                )
            };
            candle::bail!("{what}: not launched ({reason}, status {code}): {site} returned {error}")
        }
    }
}

/// A module's two projections as the fused kernel reads them.
pub struct PremixWeights<'a> {
    pub down: &'a QMatMul,
    pub up: &'a QMatMul,
}

/// The device address of a Q8_KO weight.
fn q8_ko_ptr(w: &QMatMul, what: &str) -> Result<u64> {
    let Some(q) = w.inner().qtensor() else {
        candle::bail!("hc premix: the {what} weight is not quantized");
    };
    if q.dtype() != GgmlDType::Q8_KO {
        candle::bail!("hc premix: the {what} weight is {:?}, not Q8_KO", q.dtype());
    }
    q.cuda_data_ptr()
        .ok_or_else(|| candle::Error::Msg(format!("hc premix: the {what} weight is not on CUDA")))
}

/// What one fused pre-mix produces.
pub struct Premixed {
    /// `[rows, d]`, the block input.
    pub mixed: Tensor,
    /// `[rows, nd]`, the stacked down projection — its inject columns are the combine's weights.
    pub proj: Tensor,
    /// `mixed`'s q8a128 operand, when asked for.
    pub mixed_q8: Option<Q8a128Operand<'static>>,
}

/// The pre-mix of `x [rows ≤ HC_PREMIX_MAX_ROWS, hc, d]` in one launch, `mixed`'s q8a128 operand
/// under `sum_scale` included when `emit_block`. `w`'s geometry must be one [`fits`] approved.
pub fn premix(
    x: &Tensor,
    gain: &Tensor,
    w: PremixWeights<'_>,
    eps: f64,
    root: Option<WaveTicket>,
    sum_scale: SumScale,
    emit_block: bool,
) -> Result<Premixed> {
    let (rows, hc, d) = x.dims3()?;
    let (nd, hd) = (w.down.weight_dims()[0], w.down.weight_dims()[1]);
    let (up_rows, r) = (w.up.weight_dims()[0], w.up.weight_dims()[1]);
    if rows == 0 || rows > HC_PREMIX_MAX_ROWS || hd != hc * d || up_rows != hc * d {
        candle::bail!(
            "hc premix: {rows} rows of [{hc}, {d}] against down [{nd}, {hd}] and up [{up_rows}, \
             {r}] — at most {HC_PREMIX_MAX_ROWS} rows, both weights over hc·d"
        );
    }
    if gain.elem_count() != hc * d {
        candle::bail!(
            "hc premix: gain has {} elements for hc·d = {}",
            gain.elem_count(),
            hc * d
        );
    }
    let down_ptr = q8_ko_ptr(w.down, "down")?;
    let up_ptr = q8_ko_ptr(w.up, "up")?;
    // Both fully written by the launch (hot-path invariant 6), rooted on the open phase as the
    // chain's outputs are.
    let proj = wave_empty_ticketed((rows, nd), DType::F32, x.device(), root)?;
    let mixed = wave_empty_ticketed((rows, d), DType::F32, x.device(), root)?;
    let launch = |mixed_q8: u64| -> Result<()> {
        with_operand(x, "hc premix: residual stream", |xo, stream| {
            with_operand(gain, "hc premix: gain", |go, _| {
                with_operand(&proj, "hc premix: projection", |po, _| {
                    with_operand(&mixed, "hc premix: mixed", |mo, _| {
                        if !(xo.vec_ok && go.vec_ok && po.vec_ok && mo.vec_ok) {
                            candle::bail!("hc premix: an operand is not 16-byte aligned");
                        }
                        let s = scratch(stream)?;
                        let (xn_q8, _g0) = s.xn_q8.device_ptr(stream);
                        let (rs, _g1) = s.rs.device_ptr(stream);
                        let (sync, _g2) = s.sync.device_ptr(stream);
                        candle::set_kernel_breadcrumb("run_hc_premix", file!(), line!());
                        let code = unsafe {
                            run_hc_premix(
                                xo.ptr as *const f32,
                                go.ptr as *const f32,
                                down_ptr as *const c_void,
                                up_ptr as *const c_void,
                                po.ptr as *mut f32,
                                mo.ptr as *mut f32,
                                mixed_q8 as *mut c_void,
                                xn_q8 as *mut c_void,
                                rs as *mut f32,
                                sync as *mut u32,
                                rows as i32,
                                hc as i32,
                                d as i32,
                                nd as i32,
                                r as i32,
                                eps as f32,
                                sum_scale.as_code(),
                                stream.cu_stream() as *mut c_void,
                            )
                        };
                        launch_error(code, "hc premix")
                    })
                })
            })
        })????
    };
    let mixed_q8 = if emit_block {
        Some(produce_q8a128(&mixed, rows, d, sum_scale, launch)?)
    } else {
        launch(0)?;
        None
    };
    Ok(Premixed {
        mixed,
        proj,
        mixed_q8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gpu_test_lock::gpu_serial as gpu_guard;
    use crate::models::qwen4exp::hyper::cuda_fused;
    use crate::models::qwen4exp::hyper::ko::tests::{assert_same_tiles, lcg, tile_bytes};
    use crate::models::qwen4exp::hyper::ko::HcWeightsKo;
    use crate::models::qwen4exp::hyper::{HcProject, HcWeights};
    use candle::quantized::Int8Mode;
    use candle::Device;

    /// Qwen4-35B's hyper-connection geometry: four streams of 2,048, gate rank 256.
    const HC: usize = 4;
    const D: usize = 2048;
    const RANK: usize = 256;

    /// A KO module of the Qwen4 geometry, with or without inject rows (the head module has none).
    fn module(dev: &Device, inject: bool, seed: u64) -> HcWeightsKo {
        let rows = RANK + if inject { HC } else { 0 };
        let w = HcWeights::from_checkpoint(
            lcg(&[HC * D], seed, 0.4, dev).affine(1.0, 1.0).unwrap(),
            lcg(&[rows, HC * D], seed + 1, 0.1, dev),
            lcg(&[HC * D, RANK], seed + 2, 0.1, dev),
            HC,
        )
        .unwrap();
        HcWeightsKo::from_weights(&w, Int8Mode::auto(dev)).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// The fused pre-mix is the chain it replaces bit for bit — the stacked projection (gate
    /// and inject columns), the block input, and the block input's q8a128 bytes — at one row,
    /// a partial first token half, a full one, one row into the second, and both halves full;
    /// on a module that injects and on the head module that does not. The chain is spelled out
    /// longhand: the q8 norm, `down` from its operand, `up` with the SiLU in its loader, the
    /// q8 collapse.
    #[test]
    fn the_fused_premix_is_the_chain_bit_for_bit() {
        let _gpu = gpu_guard();
        let Ok(dev) = Device::new_cuda(0) else { return };
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        for inject in [true, false] {
            let ko = module(&dev, inject, 61);
            let q8 = ko.as_q8().expect("an int8 KO module");
            assert!(
                q8.premix_weights().is_some(),
                "the Qwen4 geometry runs fused on this device"
            );
            let ss = q8.sum_scale();
            for t in [1usize, 3, 8, 9, 16] {
                let x = lcg(&[t, HC, D], 70 + t as u64, 2.0, &dev);
                let got = premix(
                    &x,
                    ko.norm(),
                    q8.premix_weights().unwrap(),
                    1e-6,
                    None,
                    ss,
                    true,
                )
                .unwrap();

                let (xn, xn_q8) = cuda_fused::norm_q8(&x, ko.norm(), 1e-6, None, ss).unwrap();
                let proj = q8.down_q8(&xn_q8).unwrap();
                let gate = q8.up_silu(&proj, ko.gate_cols()).unwrap();
                let (mixed, op) = cuda_fused::mix_q8(&xn, &gate, HC, D, None, ss).unwrap();

                let what = format!("{t} rows, inject={inject}");
                assert_eq!(bits(&got.proj), bits(&proj), "proj at {what}");
                assert_eq!(bits(&got.mixed), bits(&mixed), "mixed at {what}");
                assert_same_tiles(
                    &tile_bytes(got.mixed_q8.as_ref().unwrap(), cuda),
                    &tile_bytes(&op, cuda),
                    &format!("mixed q8 at {what}"),
                );
            }
        }
    }

    /// Launch after launch on one stream gives the same bits, with and without the emit: each
    /// launch returns its counters to zero for the next, whichever blocks finish last.
    #[test]
    fn back_to_back_launches_are_bit_repeatable() {
        let _gpu = gpu_guard();
        let Ok(dev) = Device::new_cuda(0) else { return };
        let ko = module(&dev, true, 81);
        let q8 = ko.as_q8().unwrap();
        let x = lcg(&[5, HC, D], 90, 2.0, &dev);
        let run = |emit: bool| {
            let p = premix(
                &x,
                ko.norm(),
                q8.premix_weights().unwrap(),
                1e-6,
                None,
                q8.sum_scale(),
                emit,
            )
            .unwrap();
            (bits(&p.proj), bits(&p.mixed))
        };
        let first = run(true);
        for i in 0..32 {
            assert_eq!(run(i % 2 == 0), first, "launch {i}");
        }
    }

    /// The wide-residual mix routes through the fused launch at decode width and the chain past
    /// it, and both give the chain's bits.
    #[test]
    fn hc_mix_takes_the_fused_launch_at_decode_width() {
        use crate::models::qwen4exp::hyper::hc_mix;
        let _gpu = gpu_guard();
        let Ok(dev) = Device::new_cuda(0) else { return };
        let ko = module(&dev, true, 101);
        let q8 = ko.as_q8().unwrap();
        for t in [2usize, HC_PREMIX_MAX_ROWS, HC_PREMIX_MAX_ROWS + 1] {
            let x = lcg(&[t, HC, D], 110 + t as u64, 2.0, &dev);
            let (got, inj) = hc_mix(&x, &ko, 1e-6, None).unwrap();
            let (xn, xn_q8) =
                cuda_fused::norm_q8(&x, ko.norm(), 1e-6, None, q8.sum_scale()).unwrap();
            let proj = q8.down_q8(&xn_q8).unwrap();
            let lo = cuda_fused::silu_q8(&proj, ko.gate_cols(), q8.sum_scale()).unwrap();
            let gate = q8.up_q8(&lo).unwrap();
            let want = cuda_fused::mix(&xn, &gate, HC, D, None).unwrap();
            assert_eq!(bits(&got), bits(&want), "{t} rows");
            assert_eq!(
                bits(&inj.unwrap()),
                bits(&proj.narrow(1, ko.inject_col().unwrap(), HC).unwrap()),
                "inject at {t} rows"
            );
        }
    }

    /// More rows than the MMA's two token halves is refused, not truncated.
    #[test]
    fn more_rows_than_one_launch_carries_is_refused() {
        let _gpu = gpu_guard();
        let Ok(dev) = Device::new_cuda(0) else { return };
        let ko = module(&dev, true, 121);
        let q8 = ko.as_q8().unwrap();
        let x = lcg(&[HC_PREMIX_MAX_ROWS + 1, HC, D], 130, 2.0, &dev);
        assert!(premix(
            &x,
            ko.norm(),
            q8.premix_weights().unwrap(),
            1e-6,
            None,
            q8.sum_scale(),
            false
        )
        .is_err());
    }
}
