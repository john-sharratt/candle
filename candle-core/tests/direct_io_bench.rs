//! Micro-benchmark: serial `read_at` vs `read_stripes_concurrent` on the real
//! expert pack, at the expert-record stride the pipeline uses. Run with
//! `cargo test -p candle-core --test direct_io_bench -- --ignored --nocapture`.

use candle_core::direct_io::{AlignedScratch, DirectFile, StripeRead};
use std::time::Instant;

#[test]
#[ignore]
fn pack_read_serial_vs_concurrent() {
    let path = std::path::PathBuf::from(r"D:\models\deepseek-v4-flash-mxfp4")
        .join("DeepSeek-V4-Flash-0731-MXFP4_KO.389b4f3e3199cd20.experts.pack");
    if !path.exists() {
        eprintln!("[skip] pack absent");
        return;
    }
    let stride: usize = 14_942_208; // ~14.2 MB, sector-rounded expert record
    let stride = candle_core::direct_io::round_up_sector(stride);
    let f = DirectFile::open(&path).expect("open pack");
    let n = 32usize;
    // Spread offsets like a layer's cold burst: consecutive records a few GB in.
    let base: u64 = 8 * 1024 * 1024 * 1024;
    let offsets: Vec<u64> = (0..n).map(|i| base + (i as u64) * stride as u64).collect();

    let mut bufs: Vec<AlignedScratch> = (0..n)
        .map(|_| {
            let mut a = AlignedScratch::new();
            a.ensure(stride).expect("scratch");
            a
        })
        .collect();

    // Warm-up one read (open cost, drive spin-up).
    f.read_at(offsets[0], bufs[0].as_mut_slice(stride)).unwrap();

    let t = Instant::now();
    for (i, &off) in offsets.iter().enumerate() {
        f.read_at(off, bufs[i].as_mut_slice(stride)).unwrap();
    }
    let serial = t.elapsed();

    let t = Instant::now();
    {
        let mut stripes: Vec<StripeRead<'_>> = Vec::with_capacity(n);
        for (i, buf) in bufs.iter_mut().enumerate() {
            stripes.push(StripeRead {
                file_offset: offsets[i],
                dest: buf.as_mut_slice(stride),
            });
        }
        f.read_stripes_concurrent(&mut stripes).unwrap();
    }
    let conc = t.elapsed();

    let gb = (n * stride) as f64 / 1e9;
    eprintln!(
        "[pack-io] {n} × {:.1} MB: serial {:.3}s ({:.2} GB/s) | concurrent {:.3}s ({:.2} GB/s)",
        stride as f64 / 1e6,
        serial.as_secs_f64(),
        gb / serial.as_secs_f64(),
        conc.as_secs_f64(),
        gb / conc.as_secs_f64(),
    );
}

/// Micro-benchmark: scattered single-sector reads — the PLE table's shape, a
/// decode step's few dozen rows and a prompt's tens of thousands — through
/// `read_stripes_concurrent`. The pack is the one named by `PLE_BENCH_PACK`
/// (a path on this machine); run with
/// `cargo test --release -p candle-core --test direct_io_bench -- --ignored --nocapture`.
#[test]
#[ignore]
fn pack_scattered_sector_reads() {
    let Some(path) = std::env::var_os("PLE_BENCH_PACK").map(std::path::PathBuf::from) else {
        eprintln!("[skip] PLE_BENCH_PACK unset");
        return;
    };
    let f = DirectFile::open(&path).expect("open pack");
    let len = std::fs::metadata(&path).expect("pack metadata").len();
    let sectors = len / candle_core::direct_io::DIRECT_IO_SECTOR as u64;
    let sector = candle_core::direct_io::DIRECT_IO_SECTOR;
    for n in [48usize, 768, 80_000] {
        // A multiplicative hash spreads the offsets over the whole file, as
        // the table's hashed rows are.
        let offsets: Vec<u64> = (0..n as u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % sectors) * sector as u64)
            .collect();
        let mut scratch = AlignedScratch::new();
        scratch.ensure(n * sector).expect("scratch");
        for round in 0..3 {
            let t = Instant::now();
            {
                let mut stripes: Vec<StripeRead<'_>> = scratch
                    .as_mut_slice(n * sector)
                    .chunks_mut(sector)
                    .zip(&offsets)
                    .map(|(dest, &file_offset)| StripeRead { file_offset, dest })
                    .collect();
                f.read_stripes_concurrent(&mut stripes).unwrap();
            }
            let el = t.elapsed();
            eprintln!(
                "[scatter] {n} sectors, round {round}: {:.3} ms ({:.0} k reads/s)",
                el.as_secs_f64() * 1e3,
                n as f64 / el.as_secs_f64() / 1e3
            );
        }
        // The same rows read through the page cache, 170 bytes each — what a
        // buffered handle answers once the rows are resident.
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let file = std::fs::File::open(&path).expect("open buffered");
            let mut row = [0u8; 170];
            for round in 0..3 {
                let t = Instant::now();
                for &off in &offsets {
                    file.seek_read(&mut row, off).unwrap();
                }
                let el = t.elapsed();
                eprintln!(
                    "[buffered] {n} rows, round {round}: {:.3} ms ({:.0} k reads/s)",
                    el.as_secs_f64() * 1e3,
                    n as f64 / el.as_secs_f64() / 1e3
                );
            }
            // Cold rows through the page cache from sixteen threads: other
            // offsets than above, so none is resident yet.
            let cold: Vec<u64> = offsets
                .iter()
                .map(|&o| (o + 37 * 4096) % len.saturating_sub(4096))
                .collect();
            let t = Instant::now();
            let per = cold.len().div_ceil(16);
            std::thread::scope(|s| {
                for part in cold.chunks(per) {
                    let file = &file;
                    s.spawn(move || {
                        let mut row = [0u8; 170];
                        for &off in part {
                            file.seek_read(&mut row, off).unwrap();
                        }
                    });
                }
            });
            let el = t.elapsed();
            eprintln!(
                "[buffered-16] {n} cold rows: {:.3} ms ({:.0} k reads/s)",
                el.as_secs_f64() * 1e3,
                n as f64 / el.as_secs_f64() / 1e3
            );
        }
    }
}
