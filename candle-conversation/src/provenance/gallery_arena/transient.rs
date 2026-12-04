//! A gallery launch's working buffers — accumulators and outputs it fills and
//! reads back before it returns — carved from the wave thread's transient tier.
//!
//! A launch runs on the scheduler's wave thread between forwards, which is
//! where a draft walk runs too, and takes its ground the same way: the tier is
//! priced for the launch ([`cover_wave_transient`]) and a forward-wide
//! generation carves from it ([`begin_wave`]). The tier is the ground a
//! forward's activations stand on, so a launch's buffers cost no ground of
//! their own: none from held ground, whose arenas are provisioned for what
//! forwards take and spill to the driver past that, and none left standing
//! after the launch — the generation rewinds when it drops, and the next
//! forward prices the tier at its own width.

use candle::cuda_backend::cudarc::driver::result::{memcpy_dtoh_async, memset_d8_async};
use candle::cuda_backend::cudarc::driver::CudaStream;
use candle::cuda_backend::WrapErr;
use candle::Result;
use candle_nn::kv_cache::{begin_wave, cover_wave_transient, Covering, LayerPhase, WaveGeneration};

/// Every carve is aligned to this and sized in whole multiples of it.
pub(super) const ALIGN: usize = 256;

/// A launch's claim on the transient tier: room for the buffers it was opened
/// for, while it lives.
pub(super) struct Transient {
    // Declared first so it drops first: the generation rewinds its cursor
    // before the walk's width is given up.
    wave: WaveGeneration,
    _cover: Covering,
}

/// The tier bytes `sizes` take, each carve rounded up to [`ALIGN`].
pub(super) fn tier_bytes(sizes: &[usize]) -> usize {
    sizes.iter().map(|b| b.next_multiple_of(ALIGN)).sum()
}

impl Transient {
    /// Price the tier for buffers of `sizes` bytes on `stream` and open a
    /// generation to carve them from.
    pub(super) fn open(stream: &std::sync::Arc<CudaStream>, sizes: &[usize]) -> Result<Self> {
        let cover = cover_wave_transient(stream, [0, 0, tier_bytes(sizes)])?;
        let wave = begin_wave(stream, LayerPhase::Forward)?;
        Ok(Self {
            wave,
            _cover: cover,
        })
    }

    /// `bytes` of the tier: the device address of the first, valid while this
    /// lives. Uninitialised.
    pub(super) fn carve(&self, bytes: usize) -> Result<u64> {
        Ok(self.wave.alloc(bytes.next_multiple_of(ALIGN), ALIGN)?.ptr)
    }
}

/// Zero `bytes` at `ptr` on `stream`.
///
/// # Safety
/// `ptr..ptr + bytes` must be device memory this caller owns.
pub(super) unsafe fn zero(stream: &CudaStream, ptr: u64, bytes: usize) -> Result<()> {
    memset_d8_async(ptr, 0, bytes, stream.cu_stream()).w()
}

/// `len` values of `T` read back from `ptr`, once `stream`'s work on it is
/// done.
///
/// # Safety
/// `ptr` must hold `len` values of `T` written in `stream` order.
pub(super) unsafe fn read_back<T: Copy + Default>(
    stream: &CudaStream,
    ptr: u64,
    len: usize,
) -> Result<Vec<T>> {
    let mut out = vec![T::default(); len];
    memcpy_dtoh_async(&mut out, ptr, stream.cu_stream()).w()?;
    stream.synchronize().w()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each buffer takes whole aligned blocks**: 1, 256 and 257 bytes take
    /// 256, 256 and 512.
    #[test]
    fn each_buffer_takes_whole_aligned_blocks() {
        assert_eq!(tier_bytes(&[1, 256, 257]), 1024);
        assert_eq!(tier_bytes(&[]), 0);
    }
}
