//! The reading adapter in the harness (`docs/kv_reading_adapter.md` §3.3):
//! a scenario's class tables, seeded weights, and the FP32 reference of the
//! correction a decode row should carry.
//!
//! A segmented scenario is a knowledge base: segment 0 is the first placed
//! section (not corrected), every later one a corrected member, its ordinal
//! the segment index less one. Each segment starts in a fresh chunk, so slice
//! `i` of a slot is chunk `i`; a slice past the segments (the writer) is
//! uncorrected. The weights are seeded uniform values, BF16 on the device and
//! the same BF16-rounded values on the host, sized so the correction is a
//! visible fraction of the row.

use candle::{DType, Device, Result, Tensor};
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

/// The core's rank.
pub const RANK: usize = 32;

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

/// The harness's adapter: device buffers the launch points at, and the host
/// values the reference reads.
pub struct HarnessAdapter {
    pub launch: AdapterLaunch,
    /// Per slot, the class (`0..=CLASSES`) of each context token.
    pub token_class: Vec<Vec<usize>>,
    /// Per KV head: `w_x` `[d][d]`, `a` `[r][d]`, `w_core` `[CLASSES][r][d]`.
    pub w_x: Vec<f32>,
    pub a: Vec<f32>,
    pub w_core: Vec<f32>,
    /// The class bias's offsets, per KV head `[CLASSES][d]` (empty for the
    /// class core): a key of class `c` reads as `k − cls_k[c − 1]`.
    pub cls_k: Vec<f32>,
    // The device buffers the launch's addresses point into.
    _tables: Vec<Tensor>,
    _table_ptrs: Tensor,
    _weights: Vec<Tensor>,
}

/// The class tables of `sc`'s sections over `slices` slices per slot (every
/// byte 0 with `empty`), the class of each context token, and the device
/// buffers: one table a slot and the array of their addresses and lengths.
fn class_tables(
    sc: &Scenario,
    slices: usize,
    empty: bool,
    device: &Device,
) -> Result<(Vec<usize>, Vec<Tensor>, Tensor)> {
    let mut bytes = vec![0u8; slices];
    let mut classes = vec![0usize; sc.ctx_len];
    if !empty {
        classes.clear();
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
    /// The adapter of `sc` over `slices` slices per slot: its sections' classes
    /// (segmented), or with `empty` none at all — every table byte 0, the
    /// adapter's kernels run with nothing to correct.
    pub fn build(sc: &Scenario, slices: usize, empty: bool, device: &Device) -> Result<Self> {
        if sc.segments.is_empty() && !empty {
            candle::bail!("the adapter needs a segmented scenario: its sections are its classes");
        }
        let d = sc.head_dim;
        let (classes, tables, table_ptrs) = class_tables(sc, slices, empty, device)?;
        let kv = sc.n_kv_head;
        let w_x = weights(kv * d * d, 0xA1, 0.5 / (d as f32).sqrt());
        let a = weights(kv * RANK * d, 0xA2, 1.0 / (d as f32).sqrt());
        let w_core = weights(kv * CLASSES * RANK * d, 0xA3, 0.5 / (RANK as f32).sqrt());
        let dev = |v: &[f32]| Tensor::from_vec(bf16_bytes(v), v.len() * 2, device);
        let tensors = [dev(&w_x)?, dev(&a)?, dev(&w_core)?];
        let launch = AdapterLaunch {
            slot_cls: tensor_u8_device_ptr(&table_ptrs)?,
            w_x: tensor_u8_device_ptr(&tensors[0])?,
            a: tensor_u8_device_ptr(&tensors[1])?,
            w_core: tensor_u8_device_ptr(&tensors[2])?,
            rank: RANK,
            cls_k: 0,
        };
        Ok(Self {
            launch,
            token_class: vec![classes; sc.num_slots],
            w_x,
            a,
            w_core,
            cls_k: Vec::new(),
            _tables: tables,
            _table_ptrs: table_ptrs,
            _weights: tensors.to_vec(),
        })
    }

    /// The class bias of `sc`'s sections (`docs/kv_placed_unmask_theory.md`
    /// §4): the same class tables, no class core, and seeded class K offsets
    /// in the dims that never rotate — each half-head's dims past its first
    /// `d/8`, as the Qwen4 lineage rotates 32 pairs of a 256-dim head — zero in the
    /// rotary pairs, sized so a class's bias moves the output well past the
    /// kernel's own rounding: the gate then tells the biased read from the
    /// plain one.
    pub fn build_bias(sc: &Scenario, slices: usize, device: &Device) -> Result<Self> {
        if sc.segments.is_empty() {
            candle::bail!(
                "the class bias needs a segmented scenario: its sections are its classes"
            );
        }
        let d = sc.head_dim;
        let (classes, tables, table_ptrs) = class_tables(sc, slices, false, device)?;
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
            w_x: 0,
            a: 0,
            w_core: 0,
            rank: 0,
            cls_k: tensor_u8_device_ptr(&offsets)?,
        };
        Ok(Self {
            launch,
            token_class: vec![classes; sc.num_slots],
            w_x: Vec::new(),
            a: Vec::new(),
            w_core: Vec::new(),
            cls_k,
            _tables: tables,
            _table_ptrs: table_ptrs,
            _weights: vec![offsets],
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

    /// The correction of one row reading KV head `kv`, from its per-class
    /// sums `x[c]` (normalised, `d` wide, index 0 the uncorrected tokens').
    pub fn correction(&self, kv: usize, x: &[Vec<f32>], d: usize) -> Vec<f32> {
        let w_x = &self.w_x[kv * d * d..(kv + 1) * d * d];
        let a = &self.a[kv * RANK * d..(kv + 1) * RANK * d];
        let w_core = &self.w_core[kv * CLASSES * RANK * d..(kv + 1) * CLASSES * RANK * d];
        let mut out = vec![0f32; d];
        let mut placed = vec![0f32; d];
        for (c, xc) in x.iter().enumerate().skip(1) {
            if xc.iter().all(|v| *v == 0.0) {
                continue;
            }
            for (p, v) in placed.iter_mut().zip(xc) {
                *p += v;
            }
            let core = &w_core[(c - 1) * RANK * d..c * RANK * d];
            for k in 0..RANK {
                let u: f32 = (0..d).map(|e| a[k * d + e] * xc[e]).sum();
                for (j, o) in out.iter_mut().enumerate() {
                    *o += core[k * d + j] * u;
                }
            }
        }
        for (e, p) in placed.iter().enumerate() {
            for (j, o) in out.iter_mut().enumerate() {
                *o += w_x[e * d + j] * p;
            }
        }
        out
    }
}

/// FP32 per-class sums of one decode row over a context: the row's softmax
/// weights (the context and the decode token, as `golden_decode` takes them)
/// times V, summed by token class and normalised; index 0 holds the
/// uncorrected tokens', the decode token's among them.
#[allow(clippy::too_many_arguments)]
pub fn class_sums(
    q: &[f32],
    k_ctx: &[f32],
    v_ctx: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    classes: &[usize],
    nkv: usize,
    g: usize,
    d: usize,
) -> Vec<Vec<f32>> {
    let ctx = classes.len();
    let scale = 1.0f32 / (d as f32).sqrt();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let mut logits: Vec<f32> = (0..ctx)
        .map(|t| dot(q, &k_ctx[(t * nkv + g) * d..(t * nkv + g + 1) * d]) * scale)
        .collect();
    logits.push(dot(q, k_new) * scale);
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let w: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
    let inv = 1.0 / w.iter().sum::<f32>();
    let mut x = vec![vec![0f32; d]; CLASSES + 1];
    for t in 0..ctx {
        let v = &v_ctx[(t * nkv + g) * d..(t * nkv + g + 1) * d];
        for (o, vi) in x[classes[t]].iter_mut().zip(v) {
            *o += w[t] * inv * vi;
        }
    }
    for (o, vi) in x[0].iter_mut().zip(v_new) {
        *o += w[ctx] * inv * vi;
    }
    x
}

/// The decode-step Q / k_new / v_new as `golden_decode` rounds them.
pub fn f16_rounded(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F16)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}
