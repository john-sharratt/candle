//! Microbench + `ncu` target for the fused decode pre-mix ([`super::premix`]) against the
//! four-launch chain it replaces.
//!
//! # What the harness has to get right
//!
//! **Device time, not host time.** The chain is four launches of a few microseconds of GPU
//! work each, and timed from the host it measures the host's issue rate. Each timed batch is
//! queued behind a busy kernel — a stack of large F32 matmuls — so every launch of the batch is
//! already in the queue when the GPU reaches it, and events bracket the batch on the device.
//! The batch then measures the GPU's own time including the gaps between dependent launches,
//! which is what a recorded decode graph pays. A batch whose issue outlasted the busy kernel
//! would measure the host again; that is refused, not printed.
//!
//! **Weights rotate past the L2.** A decode step reads every layer's two modules once, so the
//! weights come from DRAM. The timed loop cycles through [`MODULES`] modules, ~72 MB at
//! Qwen4's geometry against the 3090's 6 MB L2 (and Blackwell's 96 MiB).
//!
//! **Gate before timing.** Every width's fused outputs are the chain's bit for bit (the
//! stacked projection and the block input) before anything is timed.

use candle::cuda_backend::cudarc::driver::sys::CUevent_flags;
use candle::quantized::Int8Mode;
use candle::{Device, Result, Tensor};

use super::bench_ko::HcGeometry;
use super::cuda_fused;
use super::ko::HcWeightsKo;
use super::premix::premix;
use super::{HcProject, HcWeights};

/// Distinct modules the timed loop cycles through.
const MODULES: usize = 16;

/// Bytes per element of a Q8_KO weight: 1,056-byte chunks of 8 × 128.
const Q8_KO_BYTES_PER_ELEM: f64 = 1056.0 / 1024.0;

fn lcg(shape: &[usize], seed: u64, scale: f32, dev: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let v: Vec<f32> = (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * scale
        })
        .collect();
    Tensor::from_vec(v, shape, dev)
}

fn bits(t: &Tensor) -> Result<Vec<f32>> {
    t.flatten_all()?.to_vec1::<f32>()
}

/// Holds the GPU long enough to queue a timed batch behind it.
struct Busy {
    a: Tensor,
    reps: usize,
}

impl Busy {
    fn new(dev: &Device) -> Result<Self> {
        Ok(Self {
            a: lcg(&[4096, 4096], 0xb5, 0.01, dev)?,
            reps: 24,
        })
    }

    fn queue(&self) -> Result<()> {
        let mut x = self.a.clone();
        for _ in 0..self.reps {
            x = x.matmul(&self.a)?;
        }
        Ok(())
    }
}

/// Device µs per call of `f(i)` over `iters` calls, `i` cycling through the modules: the batch
/// queued behind [`Busy`] and bracketed by events. Errors if issuing the batch took longer than
/// the busy kernel held the GPU.
fn device_us(
    dev: &Device,
    busy: &Busy,
    iters: usize,
    mut f: impl FnMut(usize) -> Result<()>,
) -> Result<f64> {
    let Device::Cuda(cuda) = dev else {
        candle::bail!("the premix bench runs on CUDA");
    };
    for i in 0..MODULES {
        f(i)?;
    }
    dev.synchronize()?;
    busy.queue()?;
    let stream = cuda.cuda_stream();
    let start = stream
        .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(candle::Error::wrap)?;
    drop(stream);
    let issue = std::time::Instant::now();
    for i in 0..iters {
        f(i % MODULES)?;
    }
    let issued_us = issue.elapsed().as_secs_f64() * 1e6;
    let stream = cuda.cuda_stream();
    let end = stream
        .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(candle::Error::wrap)?;
    drop(stream);
    // The batch started when the busy stack ended; it ran on the device alone only if every
    // launch was queued by then, i.e. the busy stack outlasted the issue.
    let before = std::time::Instant::now();
    dev.synchronize()?;
    let waited_us = before.elapsed().as_secs_f64() * 1e6;
    let ms = start.elapsed_ms(&end).map_err(candle::Error::wrap)? as f64;
    if waited_us < ms * 1e3 * 0.5 {
        candle::bail!(
            "premix bench: issuing {iters} calls took {issued_us:.0} µs and the GPU drained the \
             queue — the timing would be the host's; lengthen the busy stack"
        );
    }
    Ok(ms * 1e3 / iters as f64)
}

/// Gate the fused pre-mix against the chain at every width, then time both on the device.
pub fn run_premix(
    dev: &Device,
    geometry: HcGeometry,
    widths: &[usize],
    iters: usize,
) -> Result<()> {
    let HcGeometry {
        hc,
        n_embd,
        low_rank,
    } = geometry;
    let hc_dim = hc * n_embd;
    let mode = Int8Mode::auto(dev);
    let Device::Cuda(cuda) = dev else {
        candle::bail!("the premix bench runs on CUDA");
    };
    let mut modules = Vec::with_capacity(MODULES);
    for m in 0..MODULES as u64 {
        let w = HcWeights::from_checkpoint(
            lcg(&[hc_dim], 0x100 + m, 0.4, dev)?.affine(1.0, 1.0)?,
            lcg(&[low_rank + hc, hc_dim], 0x200 + m, 0.1, dev)?,
            lcg(&[hc_dim, low_rank], 0x300 + m, 0.1, dev)?,
            hc,
        )?;
        modules.push(HcWeightsKo::from_weights(&w, mode)?);
    }
    let q8 = |m: usize| modules[m].as_q8().expect("an int8 KO module");
    if q8(0).premix_weights().is_none() {
        candle::bail!("premix bench: {geometry:?} does not run fused on this device");
    }
    let gate_cols = modules[0].gate_cols();
    let down_rows = (gate_cols + hc).div_ceil(32) * 32;
    let down_bytes = (down_rows * hc_dim) as f64 * Q8_KO_BYTES_PER_ELEM;
    let up_bytes = (hc_dim * gate_cols) as f64 * Q8_KO_BYTES_PER_ELEM;
    let bytes = down_bytes + up_bytes;
    let sm = cuda.multiprocessor_count()?;
    println!(
        "hyper-connection pre-mix | {geometry:?} | {MODULES} modules rotated, {:.1} MB of weights \
         | {:.2} MB a module | {sm} SMs | mode {mode:?}",
        MODULES as f64 * bytes / 1e6,
        bytes / 1e6,
    );

    let ss = q8(0).sum_scale();
    let chain = |x: &Tensor, m: usize| -> Result<(Tensor, Tensor)> {
        let (xn, xn_q8) = cuda_fused::norm_q8(x, modules[m].norm(), 1e-6, None, ss)?;
        let proj = q8(m).down_q8(&xn_q8)?;
        let gate = q8(m).up_silu(&proj, gate_cols)?;
        let (mixed, _) = cuda_fused::mix_q8(&xn, &gate, hc, n_embd, None, ss)?;
        Ok((mixed, proj))
    };
    let fused = |x: &Tensor, m: usize| -> Result<(Tensor, Tensor)> {
        let p = premix(
            x,
            modules[m].norm(),
            q8(m).premix_weights().expect("fits"),
            1e-6,
            None,
            ss,
            true,
        )?;
        Ok((p.mixed, p.proj))
    };

    let busy = Busy::new(dev)?;
    println!(
        "{:>5} {:>10} {:>10} {:>8} {:>11}",
        "rows", "chain µs", "fused µs", "speedup", "fused GB/s"
    );
    for &t in widths {
        let x = lcg(&[t, hc, n_embd], 0x800 + t as u64, 2.0, dev)?;
        let (cm, cp) = chain(&x, 0)?;
        let (fm, fp) = fused(&x, 0)?;
        if bits(&cm)? != bits(&fm)? || bits(&cp)? != bits(&fp)? {
            candle::bail!("premix bench: the fused pre-mix differs from the chain at {t} rows");
        }
        let c = device_us(dev, &busy, iters, |m| chain(&x, m).map(|_| ()))?;
        let f = device_us(dev, &busy, iters, |m| fused(&x, m).map(|_| ()))?;
        println!(
            "{t:>5} {c:>10.2} {f:>10.2} {:>7.2}x {:>11.0}",
            c / f,
            bytes / (f * 1e-6) / 1e9
        );
    }
    println!("(device µs per pre-mix, the emit of the block operand included in both)");
    Ok(())
}
