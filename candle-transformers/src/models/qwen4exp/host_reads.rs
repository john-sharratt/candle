//! Many buffers read back to the host behind one wait.
//!
//! A seal reads an index off the card: every attention layer, every page of it, every
//! chunk of a page. Read one at a time, each waits for the stream, and the scheduler's
//! thread spends the turn's end waiting some tens of times for copies of a few
//! kilobytes. Here a seal names every read first ([`HostReads::add`]) and then lands
//! them together ([`HostReads::land`]): each copy is queued into one pinned buffer,
//! the stream is waited for once, and the bytes come back in the order they were named.
//!
//! The reads hold the tensors they name, and with them the arena slots those view, until
//! the copies have landed: no slot is handed to another holder while a copy out of it is
//! still queued.

use std::ops::Range;
use std::sync::Mutex;

use candle::cuda_backend::cudarc::driver::result::memcpy_dtoh_async;
use candle::cuda_backend::{CudaDevice, WrapErr};
use candle::quantized::pinned_staging::PinnedBuf;
use candle::{DType, Device, Result, Tensor};

use super::index_keys::bytes_ptr;
use super::indexer::tensor_ptr;

/// Bytes landed behind one wait at most. A turn's own pages are one or two megabytes; a
/// whole slot's index can be fifty, and pinned memory is the experts' first, so a read
/// wider than this is landed in rounds rather than through a wider buffer.
const ROUND_BYTES: usize = 16 << 20;

/// The least the landing buffer is made, so its width settles in a few seals.
const LEAST_BUFFER: usize = 1 << 20;

/// The landing buffer, kept between seals: pinning pages is slower than the copies it
/// is for. Every copy into it has completed when [`HostReads::land`] returns.
static LANDING: Mutex<Option<PinnedBuf>> = Mutex::new(None);

/// The reads one seal, or one pass of seals, makes. All of one device.
#[derive(Debug, Default)]
pub(super) struct HostReads {
    /// Each tensor and how many of its first bytes are read.
    reads: Vec<(Tensor, usize)>,
    total: usize,
}

impl HostReads {
    /// Read the first `bytes` of `t`, a dense `U8` or `F32` tensor, when the reads land.
    /// Answers where they begin in the landed bytes.
    pub(super) fn add(&mut self, t: &Tensor, bytes: usize) -> Result<usize> {
        let holds = t.elem_count() * t.dtype().size_in_bytes();
        if bytes > holds {
            candle::bail!("host reads: {bytes} bytes asked of a {holds}-byte buffer");
        }
        let at = self.total;
        if bytes > 0 {
            self.reads.push((t.clone(), bytes));
            self.total += bytes;
        }
        Ok(at)
    }

    /// Every read's bytes, one after another in the order they were added — behind all
    /// work queued on the device before this call.
    pub(super) fn land(self) -> Result<Vec<u8>> {
        match self.reads.first().map(|(t, _)| t.device().clone()) {
            None => Ok(Vec::new()),
            Some(device) => match &device {
                Device::Cuda(cuda) => self.land_cuda(cuda, &device),
                _ => self.land_host(),
            },
        }
    }

    fn land_cuda(&self, cuda: &CudaDevice, device: &Device) -> Result<Vec<u8>> {
        // A readback sees everything recorded before it.
        let _eager = cuda.pause_capture()?;
        let stream = cuda.cuda_stream();
        let widths: Vec<usize> = self.reads.iter().map(|(_, bytes)| *bytes).collect();
        let mut out = Vec::with_capacity(self.total);
        let mut held = LANDING.lock().unwrap_or_else(|e| e.into_inner());
        for round in rounds(&widths, ROUND_BYTES) {
            let bytes: usize = widths[round.clone()].iter().sum();
            if held.as_ref().is_none_or(|b| b.len() < bytes) {
                let width = bytes.next_power_of_two().max(LEAST_BUFFER);
                // Write-back memory, which the host reads, and pinned for every device.
                *held = Some(PinnedBuf::alloc_owned_portable(width)?);
            }
            let buf = held.as_mut().expect("sized above").as_mut_slice();
            let queued = (|| -> Result<()> {
                let mut at = 0;
                for (t, bytes) in &self.reads[round] {
                    let src = address(t)?;
                    // SAFETY: `src` is the base of a live dense buffer of at least
                    // `bytes` bytes (`add`), held by `self` past the wait below, and the
                    // destination is pinned memory nothing else touches until then.
                    unsafe {
                        memcpy_dtoh_async(&mut buf[at..at + bytes], src, stream.cu_stream())
                    }
                    .w()?;
                    at += bytes;
                }
                Ok(())
            })();
            // Waited for even when a copy was refused part-way: those queued before it
            // are still writing into the buffer.
            let landed = device.synchronize();
            queued?;
            landed?;
            out.extend_from_slice(&buf[..bytes]);
        }
        Ok(out)
    }

    /// The same bytes on a host device, where there is nothing to wait for.
    fn land_host(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.total);
        for (t, bytes) in &self.reads {
            let flat = t.flatten_all()?;
            match t.dtype() {
                DType::U8 => out.extend(flat.narrow(0, 0, *bytes)?.to_vec1::<u8>()?),
                DType::F32 => {
                    let values = flat.narrow(0, 0, bytes.div_ceil(4))?.to_vec1::<f32>()?;
                    let all = values.iter().flat_map(|v| v.to_le_bytes());
                    out.extend(all.take(*bytes));
                }
                other => candle::bail!("host reads: a {other:?} buffer"),
            }
        }
        Ok(out)
    }
}

/// The device address of a dense buffer a seal reads.
fn address(t: &Tensor) -> Result<u64> {
    match t.dtype() {
        DType::U8 => bytes_ptr(t),
        DType::F32 => tensor_ptr(t),
        other => candle::bail!("host reads: a {other:?} buffer"),
    }
}

/// `widths` cut into runs of at most `cap` bytes, in order; one wider than `cap` is a
/// run of its own.
fn rounds(widths: &[usize], cap: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &width) in widths.iter().enumerate() {
        if i > from && bytes + width > cap {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += width;
    }
    if from < widths.len() {
        out.push(from..widths.len());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every read is in exactly one round, in order, and no round of two or more is
    /// wider than the cap.
    #[test]
    fn rounds_cover_every_read_in_order() {
        assert_eq!(rounds(&[], 10), Vec::<Range<usize>>::new());
        assert_eq!(rounds(&[4, 6, 1], 10), vec![0..2, 2..3]);
        assert_eq!(rounds(&[4, 6], 10), vec![0..2]);
        assert_eq!(rounds(&[11, 1, 12], 10), vec![0..1, 1..2, 2..3]);
    }

    /// The bytes asked for come back one read after another, each where `add` said it
    /// would begin; a read of nothing takes no room, and one past the buffer is refused.
    #[test]
    fn reads_land_where_they_were_told_to() -> Result<()> {
        let codes = Tensor::from_vec(vec![1u8, 2, 3, 4], (4,), &Device::Cpu)?;
        let rows = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu)?;
        let mut reads = HostReads::default();
        assert_eq!(reads.add(&codes, 3)?, 0);
        assert_eq!(reads.add(&codes, 0)?, 3);
        assert_eq!(reads.add(&rows, 8)?, 3);
        assert!(reads.add(&codes, 5).is_err());
        assert_eq!(
            reads.land()?,
            vec![1, 2, 3, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40]
        );
        assert_eq!(HostReads::default().land()?, Vec::<u8>::new());
        Ok(())
    }

    /// On the card, reads of both dtypes and of more than one round land as the same
    /// bytes a readback of each buffer alone gives.
    #[test]
    fn many_reads_land_as_each_read_alone_does() -> Result<()> {
        let Ok(device @ Device::Cuda(_)) = Device::cuda_if_available(0) else {
            eprintln!("skipping: CUDA device required");
            return Ok(());
        };
        let wide = ROUND_BYTES / 2 + 1;
        let buffers: Vec<Tensor> = (0..3usize)
            .map(|k| {
                let bytes: Vec<u8> = (0..wide).map(|i| ((i * 31 + k) % 251) as u8).collect();
                Tensor::from_vec(bytes, (wide,), &device)
            })
            .collect::<Result<_>>()?;
        let rows = Tensor::from_vec(vec![1.5f32, -2.0, 0.25], (3,), &device)?;
        let mut reads = HostReads::default();
        let mut want = Vec::new();
        for t in &buffers {
            reads.add(t, wide - 7)?;
            want.extend(t.narrow(0, 0, wide - 7)?.to_vec1::<u8>()?);
        }
        reads.add(&rows, 12)?;
        want.extend(
            rows.to_vec1::<f32>()?
                .iter()
                .flat_map(|v| v.to_le_bytes()),
        );
        assert!(reads.land()? == want);
        Ok(())
    }
}
