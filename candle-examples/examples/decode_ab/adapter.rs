//! The class bias in the harness (`docs/kv_placed_unmask.md` §9): a
//! scenario's class tables, seeded class K offsets, and the keys an FP32
//! reference reads in their place.
//!
//! A segmented scenario is a knowledge base: segment 0 is the first placed
//! section (not corrected), every later one a corrected member, its ordinal
//! the segment index less one. Each segment starts in a fresh chunk, so slice
//! `i` of a slot is chunk `i`; a slice past the segments (the writer) is
//! uncorrected. The offsets are seeded uniform values, BF16 on the device and
//! the same BF16-rounded values on the host.

use candle::{Device, Result, Tensor};
use candle_nn::kv_cache::CHUNK_SIZE;
use candle_transformers::models::prefill_utils::{
    class_of_byte, slice_byte, AdapterLaunch, CLASSES,
};
use candle_transformers::models::slot_state::tensor_u8_device_ptr;

use crate::scenarios::Scenario;

/// `v`'s BF16 bits, rounded to nearest even (no NaN reaches here).
fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The value BF16 bits `h` hold.
fn bf16_value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// A uniform draw in [-1, 1) from `(i, salt)`.
fn uniform(i: usize, salt: u64) -> f32 {
    let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// `n` seeded values of spread `scale`, rounded through BF16.
fn weights(n: usize, salt: u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| bf16_value(bf16_bits(uniform(i, salt) * scale)))
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect()
}

/// The harness's class bias: device buffers the launch points at, and the
/// host values the reference reads.
pub struct HarnessAdapter {
    pub launch: AdapterLaunch,
    /// Per slot, the class (`0..=CLASSES`) of each context token.
    pub token_class: Vec<Vec<usize>>,
    /// The class K offsets, per KV head `[CLASSES][d]`: a key of class `c`
    /// reads as `k − cls_k[c − 1]`.
    pub cls_k: Vec<f32>,
    // The device buffers the launch's addresses point into.
    _tables: Vec<Tensor>,
    _table_ptrs: Tensor,
    _offsets: Tensor,
}

/// The class tables of `sc`'s sections over `slices` slices per slot, the
/// class of each context token, and the device buffers: one table a slot and
/// the array of their addresses and lengths.
fn class_tables(
    sc: &Scenario,
    slices: usize,
    device: &Device,
) -> Result<(Vec<usize>, Vec<Tensor>, Tensor)> {
    let mut bytes = vec![0u8; slices];
    let mut classes = Vec::with_capacity(sc.ctx_len);
    let mut chunk = 0usize;
    for (i, &len) in sc.segments.iter().enumerate() {
        let chunks = len.div_ceil(CHUNK_SIZE);
        for c in 0..chunks {
            if i > 0 && chunk + c < slices {
                bytes[chunk + c] = slice_byte(i - 1, true, c == 0);
            }
        }
        for t in 0..len {
            let b = if i == 0 {
                0
            } else {
                slice_byte(i - 1, true, t < CHUNK_SIZE)
            };
            classes.push(class_of_byte(b, t % CHUNK_SIZE));
        }
        chunk += chunks;
    }
    let tables = (0..sc.num_slots)
        .map(|_| Tensor::from_vec(bytes.clone(), slices, device))
        .collect::<Result<Vec<_>>>()?;
    let ptrs: Vec<u8> = tables
        .iter()
        .map(tensor_u8_device_ptr)
        .collect::<Result<Vec<u64>>>()?
        .into_iter()
        .flat_map(|p| [p, slices as u64])
        .flat_map(u64::to_le_bytes)
        .collect();
    let table_ptrs = Tensor::from_vec(ptrs, sc.num_slots * 16, device)?;
    Ok((classes, tables, table_ptrs))
}

impl HarnessAdapter {
    /// The class bias of `sc`'s sections (`docs/kv_placed_unmask_theory.md`
    /// §4) over `slices` slices per slot: their class tables and seeded class
    /// K offsets in the dims that never rotate — each half-head's dims past
    /// its first `d/8`, as the Qwen4 lineage rotates 32 pairs of a 256-dim
    /// head — zero in the rotary pairs, sized so a class's bias moves the
    /// output well past the kernel's own rounding: the gate then tells the
    /// biased read from the plain one.
    pub fn build(sc: &Scenario, slices: usize, device: &Device) -> Result<Self> {
        if sc.segments.is_empty() {
            candle::bail!(
                "the class bias needs a segmented scenario: its sections are its classes"
            );
        }
        let d = sc.head_dim;
        let (classes, tables, table_ptrs) = class_tables(sc, slices, device)?;
        let half = d / 2;
        let pairs = d / 8;
        let raw = weights(sc.n_kv_head * CLASSES * d, 0xB1, 1.0);
        let cls_k: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(i, &v)| if (i % d) % half >= pairs { v } else { 0.0 })
            .collect();
        let offsets = Tensor::from_vec(bf16_bytes(&cls_k), cls_k.len() * 2, device)?;
        let launch = AdapterLaunch {
            slot_cls: tensor_u8_device_ptr(&table_ptrs)?,
            cls_k: tensor_u8_device_ptr(&offsets)?,
        };
        Ok(Self {
            launch,
            token_class: vec![classes; sc.num_slots],
            cls_k,
            _tables: tables,
            _table_ptrs: table_ptrs,
            _offsets: offsets,
        })
    }

    /// Slot `slot`'s context K/V as the class bias reads it: each corrected
    /// token's K less its class's offset (token-major `(ctx, n_kv_head, d)`).
    pub fn biased_context(
        &self,
        slot: usize,
        (mut k, v): (Vec<f32>, Vec<f32>),
        n_kv_head: usize,
        d: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        for (t, &c) in self.token_class[slot].iter().enumerate() {
            if c == 0 {
                continue;
            }
            for g in 0..n_kv_head {
                let off = &self.cls_k[(g * CLASSES + c - 1) * d..(g * CLASSES + c) * d];
                for (x, o) in k[(t * n_kv_head + g) * d..(t * n_kv_head + g + 1) * d]
                    .iter_mut()
                    .zip(off)
                {
                    *x -= o;
                }
            }
        }
        (k, v)
    }
}
