//! Sealed chunks whose palettes hold different storage formats.
//!
//! The seal gives each of a head's four palettes its own format, so a chunk at
//! a compression level holds a mix. [`Mix`] names one, and [`Mix::seal`]
//! builds it: the context is sealed whole in each format the mix names, and
//! each chunk then takes palette `p` from the seal in `p`'s format. The dims
//! are routed to the palettes by a shuffled map, as the seal's own routing
//! (by magnitude) scatters them, so neighbouring dims sit in different
//! palettes; under the identity map a whole 32-dim window would sit in one.

use std::sync::Arc;

use candle::quantized::cuda::shuffled_pal_map;
use candle::quantized::pinned_staging::PinnedBuf;
use candle::{Device, Result};
use candle_nn::kv_cache::{
    lift_warm_to_gpu, quantize_sealed_in_place, ArenaFormatTag, ArenaLocation, ChunkedKvBacking,
    CompressionPolicy, HeadGids, KvFormat, QuantFormat, SealedChunk, SealedSequence, WarmLiftRing,
    N_PALETTE,
};

use crate::formats::{quant_format, quant_label};

/// Seed of the dim → palette routing, one map for every head and chunk.
const ROUTING_SEED: u64 = 0x4D49_5845;

/// The storage format of each palette of a head, per side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mix {
    pub k: [QuantFormat; N_PALETTE],
    pub v: [QuantFormat; N_PALETTE],
}

/// The commonest mixes of a level-5 seal of Qwen4-35B-A3B's own K and V.
pub const REAL_MIXES: [Mix; 3] = {
    use QuantFormat::*;
    [
        Mix {
            k: [Q4_1, Q5_0, Q5_1, Q8_0],
            v: [Q3_0, Q3_0, Q3_1, Q5_0],
        },
        Mix {
            k: [Q5_0, Q5_0, Q5_1, Q8_0],
            v: [Q2_A, Q3_0, Q3_0, Q5_0],
        },
        Mix {
            k: [Q4_1, Q5_0, Q5_0, Q8_0],
            v: [Q3_0, Q3_0, Q3_1, Q4_0],
        },
    ]
};

/// Q4_0 and Q4_1 by turns: a mix of almost exactly uniform Q4_0's bytes, so
/// what it costs over uniform Q4_0 is the mixing and not the storage.
pub const MIX_Q4: Mix = Mix {
    k: [
        QuantFormat::Q4_0,
        QuantFormat::Q4_1,
        QuantFormat::Q4_0,
        QuantFormat::Q4_1,
    ],
    v: [
        QuantFormat::Q4_1,
        QuantFormat::Q4_0,
        QuantFormat::Q4_1,
        QuantFormat::Q4_0,
    ],
};

/// The palette each dim of a head is routed to.
fn routing(head_dim: usize) -> Vec<usize> {
    let map = shuffled_pal_map(head_dim, ROUTING_SEED);
    (0..head_dim)
        .map(|d| ((map[d / 4] >> (2 * (d % 4))) & 3) as usize)
        .collect()
}

/// For each dim of a head sealed as a [`Mix`], the dim of the source context
/// whose values it holds: palette `p` is the source's `p`-th quarter, its
/// dims in order.
pub fn source_dims(head_dim: usize) -> Vec<usize> {
    let mut next: [usize; N_PALETTE] = std::array::from_fn(|p| p * (head_dim / N_PALETTE));
    routing(head_dim)
        .into_iter()
        .map(|p| {
            next[p] += 1;
            next[p] - 1
        })
        .collect()
}

impl Mix {
    /// `mix:` and each side's formats, K then V: `mix:q4_1.q5_0.q5_1.q8_0:q3_0.q3_0.q3_1.q5_0`.
    pub fn label(&self) -> String {
        let side = |f: [QuantFormat; N_PALETTE]| f.map(quant_label).join(".");
        format!("mix:{}:{}", side(self.k), side(self.v))
    }

    /// The mix a label names; `None` for anything else.
    pub fn parse(label: &str) -> Option<Mix> {
        let (k, v) = label.strip_prefix("mix:")?.split_once(':')?;
        let side = |s: &str| -> Option<[QuantFormat; N_PALETTE]> {
            s.split('.')
                .map(quant_format)
                .collect::<Option<Vec<_>>>()?
                .try_into()
                .ok()
        };
        Some(Mix {
            k: side(k)?,
            v: side(v)?,
        })
    }

    /// Seal `source` as this mix.
    pub fn seal(
        &self,
        backing: &ChunkedKvBacking,
        source: &SealedSequence,
        head_dim: usize,
        device: &Device,
    ) -> Result<SealedSequence> {
        let mut formats: Vec<QuantFormat> = Vec::new();
        for f in self.k.into_iter().chain(self.v) {
            if !formats.contains(&f) {
                formats.push(f);
            }
        }
        let seals = formats
            .iter()
            .map(|&f| {
                let policy = CompressionPolicy::new(5)
                    .with_override_k_quant(Some(f))
                    .with_override_v_quant(Some(f));
                quantize(backing, source, &policy, device)
            })
            .collect::<Result<Vec<_>>>()?;
        let seal_of = |f: QuantFormat| {
            &seals[formats
                .iter()
                .position(|&g| g == f)
                .expect("a seal in every format of the mix")]
        };
        let chunks = (0..source.chunks.len())
            .map(|c| self.chunk(|f| &seal_of(f).chunks[c], head_dim))
            .collect();
        let mixed = SealedSequence {
            chunks,
            token_count: source.token_count,
            chunk_size: source.chunk_size,
            location: ArenaLocation::Gpu,
        };
        // Down to the warm tier and back: the lift builds each chunk's
        // resident record, which the kernels read as they do production's.
        let warm = backing.migrate_sealed_to_cpu_batch(&[&mixed])?;
        device.synchronize()?;
        let mut ring = WarmLiftRing::new()?;
        let lifted = lift_warm_to_gpu(
            std::slice::from_ref(backing),
            &mut ring,
            device,
            &[warm.iter().collect()],
        )?;
        device.synchronize()?;
        let mut layers = lifted.layers;
        Ok(layers.remove(0).remove(0))
    }

    /// One chunk of the mix, from the same chunk sealed in each format.
    fn chunk<'a>(
        &self,
        sealed_in: impl Fn(QuantFormat) -> &'a SealedChunk,
        head_dim: usize,
    ) -> SealedChunk {
        let any = sealed_in(self.k[0]);
        let heads = any.gids.n_kv_head();
        let mut gids = Vec::new();
        for h in 0..heads {
            for p in 0..N_PALETTE {
                gids.push(sealed_in(self.k[p]).gids.k_gid_pal(h, p).clone());
                gids.push(sealed_in(self.v[p]).gids.v_gid_pal(h, p).clone());
            }
        }
        let tags = |side: [QuantFormat; N_PALETTE]| -> Arc<Vec<u8>> {
            let head = side.map(|f| ArenaFormatTag::from_kv_format(KvFormat::Quantized(f)).as_u8());
            Arc::new(head.repeat(heads))
        };
        let map = Arc::new(shuffled_pal_map(head_dim, ROUTING_SEED)[..head_dim / 4].repeat(heads));
        SealedChunk {
            gids: HeadGids::from_vec(gids),
            k_pal: map.clone(),
            v_pal: map,
            k_fmt: tags(self.k),
            v_fmt: tags(self.v),
            meta: None,
            ..any.clone()
        }
    }
}

/// `source` through the production quantize under `policy`.
pub fn quantize(
    backing: &ChunkedKvBacking,
    source: &SealedSequence,
    policy: &CompressionPolicy,
    device: &Device,
) -> Result<SealedSequence> {
    let Device::Cuda(cuda) = device else {
        candle::bail!("real-quant requires a CUDA device")
    };
    let mut scratch: Option<PinnedBuf> = None;
    let mut sealed = quantize_sealed_in_place(
        backing,
        &[source],
        policy,
        device,
        &cuda.cuda_stream(),
        &mut scratch,
    )?;
    Ok(sealed.remove(0))
}

/// How the palettes of `sealed`'s heads are stored, in one line: the share of
/// (chunk, head) sides whose four palettes share a format, and the share of
/// bands in each format, K then V.
pub fn census(sealed: &SealedSequence) -> String {
    let side = |tags: &dyn Fn(&SealedChunk) -> Arc<Vec<u8>>| -> String {
        let (mut uniform, mut heads) = (0usize, 0usize);
        let mut formats: Vec<(u8, usize)> = Vec::new();
        for chunk in &sealed.chunks {
            for head in tags(chunk).chunks(N_PALETTE) {
                heads += 1;
                uniform += usize::from(head.iter().all(|t| t == &head[0]));
                for &t in head {
                    match formats.iter_mut().find(|(f, _)| *f == t) {
                        Some((_, n)) => *n += 1,
                        None => formats.push((t, 1)),
                    }
                }
            }
        }
        formats.sort_by_key(|f| std::cmp::Reverse(f.1));
        let bands = (heads * N_PALETTE).max(1);
        let shares: Vec<String> = formats
            .iter()
            .map(|&(t, n)| format!("{:?} {}%", ArenaFormatTag::from_u8(t), 100 * n / bands))
            .collect();
        format!(
            "{}% of heads uniform ({})",
            100 * uniform / heads.max(1),
            shares.join(", ")
        )
    };
    format!(
        "K {}; V {}",
        side(&|c| c.k_fmt.clone()),
        side(&|c| c.v_fmt.clone())
    )
}
