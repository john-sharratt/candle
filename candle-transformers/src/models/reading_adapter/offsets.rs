//! The class offsets on the device (`docs/kv_placed_unmask_theory.md` §4,
//! Tier A): one buffer per KV layer, allocated once with the model on the
//! reservation's held ground, zero until fitted offsets are loaded into it in
//! place ([`OffsetsBuffer::load`]), and [`OffsetsBuffer::reset`] puts the zeros
//! back. Only fitted offsets bind to a launch ([`OffsetsBuffer::address`]): a
//! wave whose model has none runs the base kernels, bit for bit.

use std::sync::atomic::{AtomicBool, Ordering};

use candle::{Device, Result, Tensor};
use candle_nn::kv_cache::READING_ADAPTER_CLASSES as CLASSES;

use super::offsets_host::OffsetsHost;
use crate::models::held_tensor::{held_zeros, write_bytes};
use crate::models::slot_state::tensor_u8_device_ptr;

/// The model's class offsets.
pub struct OffsetsBuffer {
    n_kv_head: usize,
    head_dim: usize,
    layers: Vec<Tensor>,
    fitted: AtomicBool,
}

impl OffsetsBuffer {
    /// Zero offsets over `layers` KV layers of `n_kv_head` heads of
    /// `head_dim`, on `device`'s held ground, none fitted.
    pub fn zero(layers: usize, n_kv_head: usize, head_dim: usize, device: &Device) -> Result<Self> {
        let bytes = n_kv_head * CLASSES * head_dim * 2;
        let layers = (0..layers)
            .map(|_| held_zeros(bytes, candle::DType::U8, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            n_kv_head,
            head_dim,
            layers,
            fitted: AtomicBool::new(false),
        })
    }

    /// The bytes it holds, every layer.
    pub fn bytes(&self) -> usize {
        self.layers.len() * self.n_kv_head * CLASSES * self.head_dim * 2
    }

    /// The KV layers it holds.
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Whether fitted offsets are loaded.
    pub fn fitted(&self) -> bool {
        self.fitted.load(Ordering::Acquire)
    }

    /// Load `host` in place: its layers from the first, every later layer
    /// zero. Refused — the buffer left as it was — for offsets of other heads
    /// or of more layers than the model attends with.
    pub fn load(&self, host: &OffsetsHost) -> Result<()> {
        host.check(self.n_kv_head, self.head_dim)?;
        if host.layers.len() > self.layers.len() {
            candle::bail!(
                "class offsets of {} KV layers on a model of {}",
                host.layers.len(),
                self.layers.len()
            );
        }
        let zero = vec![0u8; host.layer_bytes()];
        for (l, buf) in self.layers.iter().enumerate() {
            write_bytes(buf, host.layers.get(l).unwrap_or(&zero))?;
        }
        self.fitted.store(true, Ordering::Release);
        Ok(())
    }

    /// Put the zeros back; no launch binds the buffer after it.
    pub fn reset(&self) -> Result<()> {
        self.fitted.store(false, Ordering::Release);
        let zero = vec![0u8; self.n_kv_head * CLASSES * self.head_dim * 2];
        for buf in &self.layers {
            write_bytes(buf, &zero)?;
        }
        Ok(())
    }

    /// KV layer `kv`'s device address, none before offsets are fitted or past
    /// the layers it holds.
    pub fn address(&self, kv: usize) -> Result<Option<u64>> {
        if !self.fitted() {
            return Ok(None);
        }
        self.layers.get(kv).map(tensor_u8_device_ptr).transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The buffer binds nothing until fitted, loads in place and resets**,
    /// and refuses offsets that do not fit it.
    #[test]
    fn the_buffer_binds_only_fitted_offsets() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let buf = OffsetsBuffer::zero(2, 2, 4, &device)?;
        assert_eq!(buf.bytes(), 2 * 2 * CLASSES * 4 * 2);
        assert_eq!(buf.address(0)?, None);
        let host = OffsetsHost {
            head_dim: 4,
            n_kv_head: 2,
            layers: vec![(0..2 * CLASSES * 4 * 2).map(|i| i as u8).collect()],
        };
        buf.load(&host)?;
        assert!(buf.address(0)?.is_some());
        assert!(buf.address(2)?.is_none());
        assert_eq!(buf.layers[0].to_vec1::<u8>()?, host.layers[0]);
        assert!(buf.layers[1].to_vec1::<u8>()?.iter().all(|&b| b == 0));
        let mut other = host.clone();
        other.n_kv_head = 1;
        assert!(buf.load(&other).is_err());
        buf.reset()?;
        assert_eq!(buf.address(0)?, None);
        assert!(buf.layers[0].to_vec1::<u8>()?.iter().all(|&b| b == 0));
        Ok(())
    }
}
