//! The reading adapter's weights on the device (`docs/kv_reading_adapter.md`
//! §3.3): one buffer per tensor per attention layer, allocated once with the
//! model on the reservation's held ground at the kernels' widest rank, and
//! filled with the identity — every weight zero, so the correction is nothing
//! and the attention reads base V. Every launch reads it. A fitted adapter is
//! loaded into it in place ([`AdapterBuffer::load`]), from the substrate or
//! from a calibration pass, and [`AdapterBuffer::reset`] puts the identity
//! back.
//!
//! An adapter fitted at a narrower rank `r` is loaded padded to the buffer's:
//! `A`'s rows past `r` and each core's rows past `r` are zero, which is the
//! same correction. A trunk layer it does not adapt keeps the identity.

use candle::{Device, Result, Tensor};
use candle_nn::kv_cache::{READING_ADAPTER_CLASSES as CLASSES, READING_ADAPTER_RANK_MAX};

use super::host::AdapterHost;
use crate::models::held_tensor::{held_zeros, write_bytes};
use crate::models::slot_state::tensor_u8_device_ptr;

/// The rank the buffer holds: the kernels' widest.
pub const BUFFER_RANK: usize = READING_ADAPTER_RANK_MAX;

/// One layer's three device buffers.
struct LayerBuffer {
    w_x: Tensor,
    a: Tensor,
    w_core: Tensor,
}

/// The model's adapter buffer.
pub struct AdapterBuffer {
    n_kv_head: usize,
    head_dim: usize,
    layers: Vec<LayerBuffer>,
}

/// One layer's three tensors' bytes at the buffer's rank: `w_x`, `a`,
/// `w_core`.
fn layer_bytes(n_kv_head: usize, head_dim: usize) -> [usize; 3] {
    let (d, kv, r) = (head_dim, n_kv_head, BUFFER_RANK);
    [kv * d * d * 2, kv * r * d * 2, kv * CLASSES * r * d * 2]
}

/// `host`'s layer `l` at the buffer's rank, its rows past `host.rank` zero:
/// `w_x` as it is, each head's `A` rows and each class core's rows padded.
pub fn padded_layer(host: &AdapterHost, l: usize) -> [Vec<u8>; 3] {
    let (d, kv, r) = (host.head_dim, host.n_kv_head, host.rank);
    let row = d * 2;
    let layer = &host.layers[l];
    let mut a = vec![0u8; kv * BUFFER_RANK * row];
    let mut w_core = vec![0u8; kv * CLASSES * BUFFER_RANK * row];
    for h in 0..kv {
        let src = &layer.a[h * r * row..(h + 1) * r * row];
        a[h * BUFFER_RANK * row..][..r * row].copy_from_slice(src);
        for c in 0..CLASSES {
            let src = &layer.w_core[(h * CLASSES + c) * r * row..][..r * row];
            w_core[(h * CLASSES + c) * BUFFER_RANK * row..][..r * row].copy_from_slice(src);
        }
    }
    [layer.w_x.clone(), a, w_core]
}

impl AdapterBuffer {
    /// The identity over `layers` attention layers of `n_kv_head` heads of
    /// `head_dim`, on `device`'s held ground.
    pub fn identity(
        layers: usize,
        n_kv_head: usize,
        head_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let [x, a, c] = layer_bytes(n_kv_head, head_dim);
        let zeros = |n| held_zeros(n, candle::DType::U8, device);
        let layers = (0..layers)
            .map(|_| {
                Ok(LayerBuffer {
                    w_x: zeros(x)?,
                    a: zeros(a)?,
                    w_core: zeros(c)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            n_kv_head,
            head_dim,
            layers,
        })
    }

    /// The bytes it holds, every layer.
    pub fn bytes(&self) -> usize {
        layer_bytes(self.n_kv_head, self.head_dim)
            .iter()
            .sum::<usize>()
            * self.layers.len()
    }

    /// Load `host` in place: its layers from the first, padded to the
    /// buffer's rank, every later layer the identity. Refused — leaving the
    /// buffer as it was — for an adapter of other heads, a rank past the
    /// buffer's, or more layers than the model attends with.
    pub fn load(&self, host: &AdapterHost) -> Result<()> {
        host.check(self.n_kv_head, self.head_dim)?;
        if host.layers.len() > self.layers.len() {
            candle::bail!(
                "a reading adapter of {} KV layers on a model of {} attention layers",
                host.layers.len(),
                self.layers.len()
            );
        }
        let [x, a, c] = layer_bytes(self.n_kv_head, self.head_dim);
        for (l, buf) in self.layers.iter().enumerate() {
            let [w_x, a_l, w_core] = if l < host.layers.len() {
                padded_layer(host, l)
            } else {
                [vec![0; x], vec![0; a], vec![0; c]]
            };
            write_bytes(&buf.w_x, &w_x)?;
            write_bytes(&buf.a, &a_l)?;
            write_bytes(&buf.w_core, &w_core)?;
        }
        Ok(())
    }

    /// Put the identity back.
    pub fn reset(&self) -> Result<()> {
        let [x, a, c] = layer_bytes(self.n_kv_head, self.head_dim);
        let (zx, za, zc) = (vec![0u8; x], vec![0u8; a], vec![0u8; c]);
        for buf in &self.layers {
            write_bytes(&buf.w_x, &zx)?;
            write_bytes(&buf.a, &za)?;
            write_bytes(&buf.w_core, &zc)?;
        }
        Ok(())
    }

    /// The KV layers it adapts, in order: the trunk's, then a draft head's.
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// The rank the kernels read it at.
    pub fn rank(&self) -> usize {
        BUFFER_RANK
    }

    /// Attention layer `kv`'s device addresses — `w_x`, `a`, `w_core` — none
    /// past the model's attention layers.
    pub fn addresses(&self, kv: usize) -> Result<Option<[u64; 3]>> {
        let Some(l) = self.layers.get(kv) else {
            return Ok(None);
        };
        Ok(Some([
            tensor_u8_device_ptr(&l.w_x)?,
            tensor_u8_device_ptr(&l.a)?,
            tensor_u8_device_ptr(&l.w_core)?,
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::reading_adapter::LayerHost;

    /// An adapter of rank 1, heads of 2, two heads: every value a distinct
    /// byte pair, so where each lands is read off it.
    fn host() -> AdapterHost {
        let (d, kv, r) = (2, 2, 1);
        let fill = |n: usize, base: u8| (0..n).map(|i| base.wrapping_add(i as u8)).collect();
        AdapterHost {
            head_dim: d,
            n_kv_head: kv,
            rank: r,
            layers: vec![LayerHost {
                w_x: fill(kv * d * d * 2, 0),
                a: fill(kv * r * d * 2, 100),
                w_core: fill(kv * CLASSES * r * d * 2, 0),
            }],
        }
    }

    /// **A narrower rank is padded with zero rows**: each head's `A` row then
    /// 31 zero rows, each class core's row then 31; `W_x` as it is.
    #[test]
    fn a_narrower_rank_pads_with_zero_rows() {
        let h = host();
        let [w_x, a, w_core] = padded_layer(&h, 0);
        assert_eq!(w_x, h.layers[0].w_x);
        let row = 4; // two dims of two bytes
        assert_eq!(a.len(), 2 * BUFFER_RANK * row);
        assert_eq!(&a[..row], &[100, 101, 102, 103]);
        assert!(a[row..BUFFER_RANK * row].iter().all(|&b| b == 0));
        assert_eq!(&a[BUFFER_RANK * row..][..row], &[104, 105, 106, 107]);
        // Head 1's class 3 core: source row (1·30 + 3), buffer row (1·30 + 3)·32.
        let src = &h.layers[0].w_core[(CLASSES + 3) * row..][..row];
        assert_eq!(&w_core[(CLASSES + 3) * BUFFER_RANK * row..][..row], src);
        assert_eq!(w_core.len(), 2 * CLASSES * BUFFER_RANK * row);
    }

    /// **The buffer starts as the identity, loads in place and resets**, and
    /// refuses an adapter that does not fit it.
    #[test]
    fn the_buffer_loads_in_place_and_resets() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let buf = AdapterBuffer::identity(2, 2, 2, &device)?;
        assert_eq!(buf.bytes(), 2 * (16 + 2 * 32 * 4 + 2 * CLASSES * 32 * 4));
        let read = |t: &Tensor| t.to_vec1::<u8>();
        assert!(read(&buf.layers[0].a)?.iter().all(|&b| b == 0));
        buf.load(&host())?;
        assert_eq!(read(&buf.layers[0].w_x)?, host().layers[0].w_x);
        assert_eq!(&read(&buf.layers[0].a)?[..4], &[100, 101, 102, 103]);
        assert!(
            read(&buf.layers[1].w_x)?.iter().all(|&b| b == 0),
            "a layer it does not adapt"
        );
        let mut other = host();
        other.n_kv_head = 1;
        assert!(buf.load(&other).is_err());
        buf.reset()?;
        assert!(read(&buf.layers[0].w_x)?.iter().all(|&b| b == 0));
        Ok(())
    }
}
