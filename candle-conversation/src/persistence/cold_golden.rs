//! A cold load's bytes checked against the goldens stored with them, on the device,
//! where they landed.

use candle::{Device, Result};
use candle_nn::kv_cache::{fletcher32_golden, GoldenRecord};

/// A record's stored golden and where its K/V bytes sit in the GPU staging,
/// checked on the device once the run has landed ([`verify_goldens`]).
pub(super) struct GoldenCheck {
    pub chunk_idx: u32,
    pub stored: u32,
    pub src_offset: i64,
    pub len: i64,
}

/// Recompute each record's golden over its K/V bytes in the GPU staging, in
/// one launch, and compare with the golden stored with it.
///
/// **Checked on the device, after the copy.** The golden was taken on the GPU
/// before the bytes ever left it; recomputing it over the bytes that came back
/// — read off disk, copied host to device — catches corruption on either leg,
/// where a host recompute saw only the disk's. And it does not cost the
/// pipeline's allocator a pass over every byte: measured on BlackWorld
/// (2026-10-22) that host pass was a quarter of the allocator's time, which
/// every cold load waits behind.
///
/// Non-fatal: a mismatch warns (possible on-disk or transfer corruption) and the
/// load still lands, so a latency-sensitive projection never fails on it. Returns
/// the chunks that mismatched.
pub(super) fn verify_goldens(
    device: &Device,
    staging_base: i64,
    checks: &[GoldenCheck],
) -> Result<Vec<u32>> {
    if checks.is_empty() {
        return Ok(Vec::new());
    }
    let records: Vec<GoldenRecord> = checks
        .iter()
        .map(|c| GoldenRecord {
            src_ptr: staging_base + c.src_offset,
            byte_len: c.len,
        })
        .collect();
    let recomputed = fletcher32_golden(device, &records)?;
    let mut mismatched = Vec::new();
    for (check, got) in checks.iter().zip(recomputed) {
        if got != check.stored {
            tracing::warn!(
                target: "candle_conversation::persistence::golden",
                chunk_idx = check.chunk_idx,
                stored = check.stored,
                recomputed = got,
                "chunk golden mismatch on cold-load into VRAM — possible on-disk or \
                 transfer corruption"
            );
            mismatched.push(check.chunk_idx);
        }
    }
    Ok(mismatched)
}

#[cfg(test)]
mod tests {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle::fletcher::fletcher32;

    use super::*;

    /// Records laid out in one staging buffer at odd and even offsets: the
    /// device check passes the intact ones and names exactly the record whose
    /// bytes no longer match the golden stored with it.
    #[test]
    fn device_golden_check_names_only_the_corrupted_record() {
        let device = match Device::cuda_if_available(0) {
            Ok(d @ Device::Cuda(_)) => d,
            _ => return, // no GPU — skip
        };
        let dev = match &device {
            Device::Cuda(d) => d,
            _ => unreachable!(),
        };

        let staging: Vec<u8> = (0..9000u32).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        // (chunk_idx, offset, len) — the third is stored with a wrong golden.
        let spans = [
            (4u32, 0usize, 2048usize),
            (9, 2051, 777),
            (13, 3000, 4096),
            (21, 7101, 1),
        ];
        let checks: Vec<GoldenCheck> = spans
            .iter()
            .map(|&(chunk_idx, off, len)| {
                let golden = fletcher32(&staging[off..off + len]);
                GoldenCheck {
                    chunk_idx,
                    stored: if chunk_idx == 13 { golden ^ 1 } else { golden },
                    src_offset: off as i64,
                    len: len as i64,
                }
            })
            .collect();

        let staging_gpu = dev.memcpy_stod(&staging).unwrap();
        let stream = dev.cuda_stream();
        let base = staging_gpu.device_ptr(&stream).0 as i64;
        drop(stream);

        assert_eq!(verify_goldens(&device, base, &checks).unwrap(), vec![13]);
        assert!(verify_goldens(&device, base, &[]).unwrap().is_empty());
    }
}
