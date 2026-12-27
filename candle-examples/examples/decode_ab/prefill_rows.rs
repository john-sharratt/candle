//! Prefill rows over one deep sealed context — the prefill kernel's cost by
//! the storage format of the keys it reads.
//!
//! Every row is a sequence of its own whose context is the same sealed chunks,
//! injected onto its slot rather than copied, so the footprint is one
//! context's however many rows read it. The rows read it through a selection
//! of a fixed budget of blocks spread over the whole depth, as an indexed
//! attention layer does. The geometry and the BF16 compute dtype are
//! Qwen4-35B-A3B's.

use candle::quantized::pinned_staging::PinnedStager;
use candle::{DType, Device, Result, Tensor};
use candle_nn::kv_cache::{ChunkedKvBacking, CompressionPolicy, KvCache, CHUNK_SIZE};
use candle_transformers::models::prefill_utils::paged_prefill_batched;
use candle_transformers::models::qsa_selection::QsaSelection;
use candle_transformers::models::qwen4exp::qsa_select::pack_entry;
use candle_transformers::models::rope_schedule::{RopeRungs, RopeSchedule};

use crate::fixture::{make_inv_freq, pseudo, Rope};
use crate::formats::ArenaFmt;
use crate::mix;
use crate::timing::gpu_timed;

const N_HEAD: usize = 16;
const N_KV_HEAD: usize = 2;
const HEAD_DIM: usize = 256;
/// Positions of an index block.
const RATIO: usize = 4;
/// Context tokens written to the arena at a time.
const WRITE_TOKENS: usize = 2048;

/// `rows` sequences of `tokens` fresh tokens each, over `depth` sealed ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub depth: usize,
    pub rows: usize,
    pub tokens: usize,
}

impl Shape {
    /// The shapes of `--depths a,b` × `--shapes ROWSxTOKENS,…`.
    pub fn parse(depths: &str, shapes: &str) -> std::result::Result<Vec<Shape>, String> {
        let number = |s: &str| {
            s.trim()
                .parse::<usize>()
                .map_err(|e| format!("{s:?} is not a count: {e}"))
        };
        let mut out = Vec::new();
        for depth in depths.split(',') {
            let depth = number(depth)?;
            for shape in shapes.split(',') {
                let (rows, tokens) = shape
                    .split_once('x')
                    .ok_or_else(|| format!("{shape:?} is not ROWSxTOKENS"))?;
                out.push(Shape {
                    depth,
                    rows: number(rows)?,
                    tokens: number(tokens)?,
                });
            }
        }
        Ok(out)
    }
}

/// What one (shape, format) cell measured.
pub struct PrefillRowsRow {
    pub shape: Shape,
    pub format: String,
    pub median_us: f64,
    pub least_us: f64,
    /// FNV-1a over the first launch's output bits: two builds of the kernel
    /// agree on this only if they agree on every bit.
    pub output_bits: u64,
}

/// Rows ready to prefill, their context sealed in one format.
pub struct PrefillRows {
    shape: Shape,
    backing: ChunkedKvBacking,
    caches: Vec<KvCache>,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rope: RopeRungs,
    sel: QsaSelection,
    /// How the context's palettes are stored ([`mix::census`]).
    pub census: String,
}

impl PrefillRows {
    /// The context sealed as `fmt` under every row of `shape`, each row
    /// reading `blocks` index blocks of it.
    pub fn build(shape: Shape, fmt: ArenaFmt, blocks: usize, device: &Device) -> Result<Self> {
        let Shape {
            depth,
            rows,
            tokens,
        } = shape;
        let max_seq = (depth + tokens).next_multiple_of(CHUNK_SIZE) + 2 * CHUNK_SIZE;
        // The rows' slots, and the one the context is written on.
        let backing =
            ChunkedKvBacking::new(rows + 1, N_KV_HEAD, HEAD_DIM, DType::BF16, device, max_seq)?;
        let bound = |slot: usize| -> Result<KvCache> {
            let mut cache = KvCache::new(2, max_seq);
            cache.force_dtype(DType::BF16);
            cache.set_chunked_backing(&backing, slot, None)?;
            Ok(cache)
        };
        let mut writer = bound(rows)?;
        backing.ensure_for_offset(rows, 0, depth)?;
        for at in (0..depth).step_by(WRITE_TOKENS) {
            let n = WRITE_TOKENS.min(depth - at);
            let (k, v) = (
                context(at, n, 0x222, device)?,
                context(at, n, 0x333, device)?,
            );
            backing.write_contiguous(rows, at, &k, &v)?;
            writer.commit_written_tokens(at, n)?;
        }
        let written = backing.record_turn(rows)?;
        if written.token_count != depth {
            candle::bail!("{} of {depth} context tokens recorded", written.token_count);
        }
        let sealed = match fmt {
            ArenaFmt::Float(DType::BF16) => written.clone(),
            ArenaFmt::RealQuant {
                level,
                override_fmt,
            } => {
                let policy = CompressionPolicy::new(level)
                    .with_override_k_quant(override_fmt)
                    .with_override_v_quant(override_fmt);
                mix::quantize(&backing, &written, &policy, device)?
            }
            ArenaFmt::Mixed(m) => m.seal(&backing, &written, HEAD_DIM, device)?,
            other => candle::bail!("{} is not a sealed BF16 context", other.label()),
        };
        device.synchronize()?;
        backing.truncate_sequence_to_blocks(rows, 0)?;
        drop(written);

        let mut caches = Vec::with_capacity(rows);
        for slot in 0..rows {
            let mut cache = bound(slot)?;
            backing.inject_sealed_at_tail(slot, &sealed)?;
            backing.push_empty_writer_chunk(slot)?;
            cache.set_current_seq_len(depth)?;
            caches.push(cache);
        }
        let total = rows * tokens;
        Ok(Self {
            shape,
            backing,
            caches,
            q: fresh(total, N_HEAD, 0x111, device)?,
            k: fresh(total, N_KV_HEAD, 0x444, device)?,
            v: fresh(total, N_KV_HEAD, 0x555, device)?,
            rope: RopeRungs::new(
                &RopeSchedule::stated(make_inv_freq(HEAD_DIM, Rope::Real), usize::MAX)?,
                device,
            )?,
            sel: selection(shape, blocks, device)?,
            census: mix::census(&sealed),
        })
    }

    /// One launch of every row at the same depth, its output and device time.
    fn launch(
        &mut self,
        device: &Device,
        stager: &PinnedStager,
    ) -> Result<(Tensor, std::time::Duration)> {
        let Shape {
            depth,
            rows,
            tokens,
        } = self.shape;
        for slot in 0..rows {
            self.backing.truncate_sequence_to_tokens(slot, depth)?;
            self.caches[slot].set_current_seq_len(depth)?;
        }
        let entries: Vec<(usize, usize)> = (0..rows).map(|s| (s, depth)).collect();
        self.backing.ensure_for_batch_entries(&entries, tokens)?;
        let generation = stager.begin_generation();
        let mut caches: Vec<&mut KvCache> = self.caches.iter_mut().collect();
        gpu_timed(device, || {
            paged_prefill_batched(
                None,
                &mut caches[..],
                &vec![depth; rows],
                &self.q,
                &self.k,
                &self.v,
                rows,
                &vec![tokens; rows],
                N_HEAD,
                N_KV_HEAD,
                HEAD_DIM,
                None,
                &self.rope,
                false,
                &generation,
                &std::cell::RefCell::new(None),
                Some(&self.sel),
            )
        })
    }

    /// `warmup` untimed launches and `iters` timed ones.
    pub fn measure(
        &mut self,
        format: String,
        warmup: usize,
        iters: usize,
        device: &Device,
        stager: &PinnedStager,
    ) -> Result<PrefillRowsRow> {
        let (out, _) = self.launch(device, stager)?;
        let output_bits = fnv1a(&out)?;
        drop(out);
        for _ in 0..warmup {
            self.launch(device, stager)?;
        }
        let mut us = (0..iters.max(1))
            .map(|_| {
                let (_, took) = self.launch(device, stager)?;
                Ok(took.as_secs_f64() * 1e6)
            })
            .collect::<Result<Vec<f64>>>()?;
        us.sort_by(f64::total_cmp);
        Ok(PrefillRowsRow {
            shape: self.shape,
            format,
            median_us: us[us.len() / 2],
            least_us: us[0],
            output_bits,
        })
    }
}

/// The value of token `t`, head `h`, dim `d`. A dim's magnitude is one of
/// eight octaves, as a real head's dims differ, so the seal at a level has
/// different formats to give its palettes.
fn value(t: usize, h: usize, d: usize, seed: u64) -> f32 {
    let octave = (pseudo(h, d, 7, seed) + 0.5) * 8.0;
    pseudo(t, h, d, seed) * 2f32.powi(-(octave as i32))
}

/// Context tokens `at .. at + n` of one side, `[1, heads, n, dim]`.
fn context(at: usize, n: usize, seed: u64, device: &Device) -> Result<Tensor> {
    let mut x = Vec::with_capacity(N_KV_HEAD * n * HEAD_DIM);
    for h in 0..N_KV_HEAD {
        for t in at..at + n {
            x.extend((0..HEAD_DIM).map(|d| value(t, h, d, seed)));
        }
    }
    bf16_on(x, &[1, N_KV_HEAD, n, HEAD_DIM], device)
}

/// `x` on the device as BF16, converted on the host: the FP32 values never
/// take device memory.
fn bf16_on(x: Vec<f32>, shape: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_vec(x, shape, &Device::Cpu)?
        .to_dtype(DType::BF16)?
        .to_device(device)
}

/// `n` fresh tokens packed, `[n, heads, dim]`.
fn fresh(n: usize, heads: usize, seed: u64, device: &Device) -> Result<Tensor> {
    let mut x = Vec::with_capacity(n * heads * HEAD_DIM);
    for t in 0..n {
        for h in 0..heads {
            x.extend((0..HEAD_DIM).map(|d| value(t, h, d, seed)));
        }
    }
    bf16_on(x, &[n, heads, HEAD_DIM], device)
}

/// Each query's `blocks` index blocks, spread evenly over what it can see and
/// ending with its own. Neighbouring queries' interior blocks sit half a
/// stride apart: the indexer scores each query on its own, and a kernel block
/// serving several walks the union of their sets.
fn selection(shape: Shape, blocks: usize, device: &Device) -> Result<QsaSelection> {
    let mut entries = Vec::with_capacity(shape.rows * shape.tokens * blocks);
    let mut counts = Vec::with_capacity(shape.rows * shape.tokens);
    for _ in 0..shape.rows {
        for t in 0..shape.tokens {
            let last = (shape.depth + t) / RATIO;
            let interior = (blocks - 1).min(last);
            let shift = (t & 1) * (last / interior.max(1) / 2);
            entries.extend(
                (0..interior).map(|i| pack_entry((i * last / interior + shift).min(last), RATIO)),
            );
            entries.push(pack_entry(last, (shape.depth + t) % RATIO + 1));
            entries.resize(entries.len() + blocks - 1 - interior, 0);
            counts.push(interior as u32 + 1);
        }
    }
    let queries = counts.len();
    QsaSelection::new(
        Tensor::from_vec(entries, (queries, blocks), device)?,
        Tensor::from_vec(counts, queries, device)?,
        RATIO,
    )
}

/// FNV-1a over the bits of `t`.
fn fnv1a(t: &Tensor) -> Result<u64> {
    let values = t
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h: u64, b| {
            (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
        }))
}
