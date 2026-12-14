//! Individual-kernel microbench + `ncu` target for the three Gated-Residual
//! kernels (`gr_norm`, `gr_mix`, `gr_combine`) at Qwen3.8-Flash-Next's
//! geometry: 4 residual streams over `n_embd` 2560.
//!
//! The fusion was accepted on a span timer, which can only say these kernels
//! beat the eager chain they replaced. This says how far they are from the
//! memory floor, which is the question that decides whether there is anything
//! left in them.
//!
//! Gates fused against eager **on the device** before timing (a CPU reference
//! cannot police these — see the module header of `hyper::bench`), and reports
//! the timed working set against the card's 96 MiB L2.
//!
//! Usage:
//!   cargo run -p candle-transformers --example gr_hyper_bench \
//!       --features cuda --release -- [tokens] [iters]
//!
//! Profile one kernel (the setup launches are excluded by name):
//!   ncu -k gr_mix_kernel --launch-count 6 --set full \
//!       target/release/examples/gr_hyper_bench 2048 20
//!
//! The kernel names are `gr_norm_kernel`, `gr_mix_kernel`, `gr_combine_kernel`.
//!
//! The KO low-rank projections, at decode and prefill widths, on Flash-Next's
//! geometry (`ko`) or Qwen4-35B's (`ko-qwen4`):
//!   cargo run -p candle-transformers --example gr_hyper_bench \
//!       --features cuda --release -- ko [iters] [w1,w2,…]
//!   ncu -k q8_ko_int8_f32_dense --launch-skip 40 --launch-count 4 --set full \
//!       target/release/examples/gr_hyper_bench ko 20 1
//! The fused decode pre-mix (`hyper::premix`) against the four-launch chain, device-timed,
//! on Qwen4-35B's geometry:
//!   cargo run -p candle-transformers --example gr_hyper_bench \
//!       --features cuda --release -- premix [iters] [w1,w2,…]
//!   ncu -k hc_premix_hc4 --launch-skip 40 --launch-count 4 --set full \
//!       target/release/examples/gr_hyper_bench premix 20 1
//! Note that `-k` takes a plain substring or `regex:<expr>`; on Windows the
//! `.bat` wrapper hands the argument to `cmd`, so a regex containing `(`, `)`
//! or `|` must be avoided — profile one kernel per invocation instead.

#[cfg(feature = "cuda")]
fn main() -> candle::Result<()> {
    use candle::Device;
    use candle_transformers::models::qwen4exp::hyper::bench::{run_gr_kernels, GrBenchCfg};
    use candle_transformers::models::qwen4exp::hyper::bench_ko::{run_ko_projections, HcGeometry};
    use candle_transformers::models::qwen4exp::hyper::bench_premix::run_premix;

    let a: Vec<String> = std::env::args().collect();
    let parse = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    if a.get(1).map(String::as_str) == Some("premix") {
        let dev = Device::new_cuda(0)?;
        let widths: Vec<usize> = match a.get(3) {
            Some(list) => list.split(',').filter_map(|w| w.parse().ok()).collect(),
            None => vec![1, 2, 4, 8, 12, 16],
        };
        return run_premix(&dev, HcGeometry::QWEN4_35B, &widths, parse(2, 200));
    }
    let geometry = match a.get(1).map(String::as_str) {
        Some("ko") => Some(HcGeometry::FLASH_NEXT),
        Some("ko-qwen4") => Some(HcGeometry::QWEN4_35B),
        _ => None,
    };
    if let Some(geometry) = geometry {
        let dev = Device::new_cuda(0)?;
        // Decode widths first, then prefill widths the change must not cost.
        // A comma list in the third argument narrows it — one width under `ncu`.
        let widths: Vec<usize> = match a.get(3) {
            Some(list) => list.split(',').filter_map(|w| w.parse().ok()).collect(),
            None => vec![1, 2, 4, 8, 16, 64, 512, 2048],
        };
        return run_ko_projections(&dev, geometry, &widths, parse(2, 200));
    }
    // 2048 tokens puts one pass over the wide residual at 160 MiB, past the
    // card's 96 MiB L2; the bench prints which side of that line it landed on.
    let mut cfg = GrBenchCfg::qwen4exp(parse(1, 2048));
    cfg.iters = parse(2, 50);

    let t = std::time::Instant::now();
    let dev = Device::new_cuda(0)?;
    eprintln!("[bench] cuda init {:.2}s", t.elapsed().as_secs_f64());
    run_gr_kernels(&dev, cfg)?;
    eprintln!("[bench] total {:.2}s", t.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("gr_hyper_bench requires the `cuda` feature");
}
