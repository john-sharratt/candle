//! One launch and one readback that sample a block's rows, each on its own
//! dials, and the host draw where there is no card.
//!
//! On a card every row runs through the fused sampling kernel the scheduler's
//! sampler runs: top-k by radix select, softmax at the row's temperature, the
//! nucleus, a Philox draw at the row's offset, and a verify row's draft
//! committed in place of the draw when the typical-acceptance rule takes it.
//! The dials, the offsets and the results share one held buffer, grown to the
//! widest block seen and reused, so a call allocates nothing once it has seen
//! its widest block. A row whose live logits hold a NaN or a +inf is refused:
//! its token would be one the model never scored.
//!
//! On the host each row is drawn from [`kernel_distribution`] — the same
//! candidates at the same probabilities — with a draw seeded from the seed and
//! the row's offset, and the draft is tested by [`typical_accepts_row`].

use super::{kernel_distribution, typical_accepts_row, SeqDials, TypicalAcceptance};
use crate::{DType, Result, Tensor};
use rand::{Rng, SeedableRng};

#[cfg(feature = "cuda")]
use crate::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
#[cfg(feature = "cuda")]
use crate::cuda_backend::{CudaStorageSlice, Held, WrapErr};
#[cfg(feature = "cuda")]
use crate::Storage;

/// Samples rows of a `[rows, vocab]` logits block on per-row [`SeqDials`].
pub struct RowSampler {
    /// Tokens a row may produce: the tokenizer's last id + 1. The padded tail
    /// of a row carries no probability. Clamped to the row width.
    live_vocab: usize,
    /// The Philox key every draw is made under; a row's offset picks its draw.
    seed: u64,
    /// The launch's arguments and results, grown to the widest block seen.
    #[cfg(feature = "cuda")]
    args: Option<Held<u32>>,
}

impl RowSampler {
    /// A sampler over the first `live_vocab` tokens of each row, drawing under
    /// `seed`.
    pub fn new(live_vocab: usize, seed: u64) -> Self {
        Self {
            live_vocab,
            seed,
            #[cfg(feature = "cuda")]
            args: None,
        }
    }

    /// One token per entry of `dials`: row `dials[m].logits_row` of `logits`
    /// sampled at `dials[m]`, drawn at offset `offsets[m]`. A drafted entry
    /// commits its draft where the typical-acceptance rule takes it. Fails on a
    /// row whose live logits hold a NaN or a +inf.
    pub fn sample(
        &mut self,
        logits: &Tensor,
        dials: &[SeqDials],
        offsets: &[u64],
    ) -> Result<Vec<u32>> {
        if dials.len() != offsets.len() {
            crate::bail!(
                "RowSampler: {} dials for {} offsets",
                dials.len(),
                offsets.len()
            );
        }
        let (rows, vocab) = logits.dims2()?;
        if let Some(d) = dials
            .iter()
            .find(|d| d.logits_row < 0 || d.logits_row as usize >= rows)
        {
            crate::bail!(
                "RowSampler: logits row {} of a {rows}-row block",
                d.logits_row
            );
        }
        if dials.is_empty() {
            return Ok(Vec::new());
        }
        let live = self.live_vocab.min(vocab);
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() {
            return self.sample_cuda(logits, dials, offsets, vocab, live);
        }
        dials
            .iter()
            .zip(offsets)
            .enumerate()
            .map(|(m, (d, &offset))| self.sample_host(logits, m, d, offset, live))
            .collect()
    }

    /// The host draw for entry `m`.
    fn sample_host(
        &self,
        logits: &Tensor,
        m: usize,
        d: &SeqDials,
        offset: u64,
        live: usize,
    ) -> Result<u32> {
        let row: Vec<f32> = logits
            .get(d.logits_row as usize)?
            .narrow(0, 0, live)?
            .to_dtype(DType::F32)?
            .to_vec1()?;
        if row.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
            crate::bail!("{}", refused(m, d));
        }
        if d.temperature.is_nan() || d.temperature <= 0.0 {
            // The first maximum, as the kernel's argmax keeps it; a NaN
            // temperature is an argmax there too.
            let (best, _) =
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv {
                            (i, v)
                        } else {
                            (bi, bv)
                        }
                    });
            return Ok(best as u32);
        }
        let dist = kernel_distribution(&row, d.temperature, d.top_k, d.top_p);
        let u: f32 = rand::rngs::StdRng::seed_from_u64(self.seed.wrapping_add(offset)).random();
        let mut cumsum = 0.0f32;
        let mut token = dist.last().map_or(0, |&(t, _)| t);
        for &(t, p) in &dist {
            cumsum += p;
            if u < cumsum {
                token = t;
                break;
            }
        }
        let typical = TypicalAcceptance {
            epsilon: d.typical_eps,
            delta: d.typical_delta,
        };
        if d.typical_draft >= 0
            && typical_accepts_row(
                &row,
                d.temperature,
                d.top_k,
                d.top_p,
                d.typical_draft as u32,
                typical,
            )
        {
            token = d.typical_draft as u32;
        }
        Ok(token)
    }

    /// One launch over every entry and one readback of the tokens and the
    /// verdicts.
    #[cfg(feature = "cuda")]
    fn sample_cuda(
        &mut self,
        logits: &Tensor,
        dials: &[SeqDials],
        offsets: &[u64],
        vocab: usize,
        live: usize,
    ) -> Result<Vec<u32>> {
        if !logits.is_contiguous() {
            crate::bail!("RowSampler: the logits must be contiguous");
        }
        let n = dials.len();
        // `[offsets: 2n | dials | tokens: n | verdicts: n]`, in 4-byte words.
        // The offsets lead, so the kernel's `u64` reads are 8-byte aligned.
        let dial_words = SeqDials::words(dials);
        let dials_at = 2 * n;
        let tokens_at = dials_at + dial_words.len();
        let total = tokens_at + 2 * n;
        let mut words: Vec<u32> = Vec::with_capacity(tokens_at);
        for &o in offsets {
            words.push(o as u32);
            words.push((o >> 32) as u32);
        }
        words.extend(dial_words.iter().map(|&w| w as u32));

        let (storage, layout) = logits.storage_and_layout();
        let Storage::Cuda(cs) = &*storage else {
            crate::bail!("RowSampler: the logits are not on a card");
        };
        let device = &cs.device;
        let stream = device.cuda_stream();
        if !self.args.as_ref().is_some_and(|a| a.len() >= total) {
            let grown = self.args.as_ref().map_or(0, |a| a.len() * 2).max(total);
            // The old buffer is released on this stream, behind the readback
            // that ended the call it served.
            self.args = None;
            // SAFETY: every word a launch reads is uploaded below before the
            // kernel is queued, and the tail it reads back is written by it.
            self.args = Some(unsafe { Held::<u32>::alloc(device, grown) }?);
        }
        let args = self.args.as_mut().expect("sized above");
        stream
            .memcpy_htod(&words, &mut args.slice_mut(..words.len()))
            .w()?;
        let dtype = match &cs.slice {
            CudaStorageSlice::F32(_) => 0i32,
            CudaStorageSlice::F16(_) => 1,
            CudaStorageSlice::BF16(_) => 2,
            _ => crate::bail!("RowSampler: logits must be F32, F16 or BF16"),
        };
        let start = layout.start_offset() as u64 * logits.dtype().size_in_bytes() as u64;
        {
            let (base, _args_guard) = args.device_ptr_mut(&stream);
            let at = |word: usize| base + (word * 4) as u64;
            let (logits_base, _logits_guard) = match &cs.slice {
                CudaStorageSlice::F32(s) => s.device_ptr(&stream),
                CudaStorageSlice::F16(s) => s.device_ptr(&stream),
                CudaStorageSlice::BF16(s) => s.device_ptr(&stream),
                _ => unreachable!("the dtype was matched above"),
            };
            // SAFETY: the logits span `rows × vocab` elements from `start`;
            // every argument array lies inside `args`, uploaded above; the
            // scalar dials are ignored because the per-row dials are given.
            unsafe {
                candle_kernels::sampling::run_batched_sampling(
                    (logits_base + start) as *const std::ffi::c_void,
                    n as i32,
                    vocab as i32,
                    live as i32,
                    dtype,
                    0.0,
                    0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.75,
                    2,
                    0,
                    0.0,
                    -1,
                    0,
                    0,
                    0.0,
                    0.0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0.0,
                    -1,
                    0,
                    0,
                    0.0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0.0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    at(tokens_at) as *mut u32,
                    at(tokens_at + n) as *mut u32,
                    self.seed,
                    at(0) as *mut u64,
                    at(dials_at) as *const std::ffi::c_void,
                    stream.cu_stream() as *mut std::ffi::c_void,
                );
            }
        }
        // Queued behind the kernel; a copy into pageable memory returns only
        // once it has completed.
        let tail = stream.memcpy_dtov(&args.slice(tokens_at..total)).w()?;
        let (tokens, verdicts) = tail.split_at(n);
        if let Some(m) = verdicts.iter().position(|&v| v != 0) {
            crate::bail!("{}", refused(m, &dials[m]));
        }
        Ok(tokens.to_vec())
    }
}

/// Why entry `m` was refused.
fn refused(m: usize, d: &SeqDials) -> String {
    format!(
        "RowSampler: entry {m} (logits row {}) holds a NaN or +inf logit — a \
         broken forward, whose token would mean nothing",
        d.logits_row
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    fn devices() -> Vec<Device> {
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            devices.push(cuda);
        }
        devices
    }

    /// At temperature zero each entry is its row's argmax, the padded tail
    /// ignored, and an entry may name any row of the block in any order.
    #[test]
    fn a_cold_row_is_its_argmax_over_the_live_tokens() -> Result<()> {
        for dev in devices() {
            let logits = Tensor::new(&[[0.1f32, 3.0, 0.2, 9.0], [5.0, 1.0, 0.0, 0.0]], &dev)?;
            let dials = [
                SeqDials::plain(0.0, 0, 1.0, 1),
                SeqDials::plain(0.0, 0, 1.0, 0),
            ];
            let mut s = RowSampler::new(3, 42);
            assert_eq!(s.sample(&logits, &dials, &[0, 0])?, vec![0, 1]);
        }
        Ok(())
    }

    /// A row whose nucleus holds one token draws that token at any offset, and
    /// a draft the row gives enough mass is committed whatever the draw: row 0
    /// puts 0.5 on each of tokens 1 and 2, and a draft of either is taken.
    #[test]
    fn a_drafted_row_commits_a_draft_with_enough_mass() -> Result<()> {
        for dev in devices() {
            let logits = Tensor::new(&[[0.0f32, 100.0, 100.0], [100.0, 0.0, 0.0]], &dev)?;
            let m = TypicalAcceptance::MEDUSA;
            let dials = [
                SeqDials::plain(0.7, 0, 1.0, 0).with_draft(Some(1), m),
                SeqDials::plain(0.7, 0, 1.0, 0).with_draft(Some(2), m),
                SeqDials::plain(0.7, 0, 1.0, 1),
            ];
            let mut s = RowSampler::new(3, 42);
            for offset in [0u64, 1, 7, 1 << 40] {
                assert_eq!(
                    s.sample(&logits, &dials, &[offset; 3])?,
                    vec![1, 2, 0],
                    "{dev:?} at offset {offset}"
                );
            }
        }
        Ok(())
    }

    /// A draft outside the distribution is never committed: row 0's token 0
    /// sits past the dead zone, so the entry draws one of the other two.
    #[test]
    fn a_draft_outside_the_distribution_is_not_taken() -> Result<()> {
        for dev in devices() {
            let logits = Tensor::new(&[[0.0f32, 100.0, 100.0]], &dev)?;
            let dials =
                [SeqDials::plain(0.7, 0, 1.0, 0).with_draft(Some(0), TypicalAcceptance::MEDUSA)];
            let mut s = RowSampler::new(3, 42);
            for offset in 0..16u64 {
                let t = s.sample(&logits, &dials, &[offset])?[0];
                assert!(t == 1 || t == 2, "{dev:?} drew {t} at offset {offset}");
            }
        }
        Ok(())
    }

    /// The same seed and offsets give the same draws, call after call.
    #[test]
    fn draws_repeat_for_the_same_offsets() -> Result<()> {
        for dev in devices() {
            let logits = Tensor::new(&[[0.0f32; 8], [1.0f32; 8]], &dev)?;
            let dials: Vec<SeqDials> = (0..6)
                .map(|m| SeqDials::plain(1.0, 0, 1.0, m % 2))
                .collect();
            let offsets: Vec<u64> = (0..6).map(|m| m * 3 + 1).collect();
            let mut s = RowSampler::new(8, 7);
            let first = s.sample(&logits, &dials, &offsets)?;
            assert_eq!(s.sample(&logits, &dials, &offsets)?, first, "{dev:?}");
            assert!(first.iter().all(|&t| t < 8));
        }
        Ok(())
    }

    /// A row with a NaN among its live logits is refused rather than drawn.
    #[test]
    fn a_non_finite_row_is_refused() -> Result<()> {
        for dev in devices() {
            let logits = Tensor::new(&[[0.0f32, f32::NAN, 1.0]], &dev)?;
            let mut s = RowSampler::new(3, 42);
            for t in [0.0f32, 0.7] {
                let err = s
                    .sample(&logits, &[SeqDials::plain(t, 0, 1.0, 0)], &[0])
                    .unwrap_err();
                assert!(err.to_string().contains("NaN or +inf"), "{dev:?}: {err}");
            }
        }
        Ok(())
    }

    /// An entry naming a row outside the block is refused before any launch.
    #[test]
    fn an_entry_past_the_block_is_refused() -> Result<()> {
        let logits = Tensor::new(&[[0.0f32, 1.0]], &Device::Cpu)?;
        let mut s = RowSampler::new(2, 42);
        assert!(s
            .sample(&logits, &[SeqDials::plain(0.0, 0, 1.0, 1)], &[0])
            .is_err());
        Ok(())
    }
}
