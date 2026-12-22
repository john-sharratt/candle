//! GGUF loading for the qwen4exp oracle: split discovery, F32 assembly of
//! everything that fits memory, and on-demand disk sources for what does not.
//!
//! The weight split (`docs/qwen38_flash_next.md` §12.8):
//!
//! - **Dequantized F32 at load** (~19 GB on the real checkpoint): embeddings,
//!   the LM head, every HC module, the GDN and attention mixers, the indexer,
//!   the PLE projections, routers and shared experts.
//! - **Routed experts stay on disk**: each expert's rows are contiguous in
//!   the `[n_experts, …]` expert tensors, so one expert is one positioned
//!   read, requantized into a small `QTensor` and dequantized per use.
//! - **The PLE table stays on disk**: a row is a handful of quant blocks
//!   (170 bytes at Q8_0), gathered per token.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use candle::direct_io::{
    round_up_sector, AlignedScratch, DirectFile, StripeRead, DIRECT_IO_SECTOR,
};
use candle::quantized::ggml_file::qtensor_from_ggml;
use candle::quantized::gguf_file::{Content, TensorInfo, Value};
use candle::quantized::ko_quant::dequant_ko;
use candle::quantized::{GgmlDType, Int8Mode};
use candle::wave_provenance::WaveTicket;
use candle::{Device, Result, Tensor};

use super::config::Qwen4ExpConfig;
use super::hyper::HcWeights;
use super::model::{ExpertSource, LayerMix, PleSource, Qwen4ExpLayer, Qwen4ExpModel};
use super::ple::PleWeights;
#[cfg(feature = "cuda")]
use super::ple_cache::dequant_rows_on_device;
use super::ple_cache::{record_bytes_for, PleCacheStats, PleRowCache, PleRowFetch, PleRows};
use super::ple_cache_size::ple_cache_bytes;
use super::ple_resident::{fill_in_background, ResidentTable};
use super::ple_warm::PleWarmer;
use super::qsa::IndexerWeights;
use super::record_windows;
use crate::models::delta_net::{DeltaNetWeights, LayerKind};
use crate::models::dense_span::{bands_from_host, peak_load_pool_bytes};
use crate::models::latent_moe::GgufModel;
use crate::models::profile::span as profile_span;
use crate::models::qwen35::attention::{AttentionWeights, RopeTables};
use crate::models::qwen35::moe::FfnWeights;

/// A quantized tensor left on disk, addressed by ranges of its outermost
/// dimension. `dims` is the full candle shape (outermost first); a range of
/// `count` outer indices reads `count × inner/block × type_size` contiguous
/// bytes — the layout guarantee that makes an expert (or a table row) one
/// positioned read.
#[derive(Debug, Clone)]
struct DiskSlab {
    split: usize,
    /// Absolute file offset of the tensor's first byte.
    offset: u64,
    dtype: GgmlDType,
    dims: Vec<usize>,
    /// Bytes per outermost index.
    outer_bytes: usize,
}

impl DiskSlab {
    fn locate(gguf: &GgufModel, name: &str) -> Result<Self> {
        let (split, offset, info) = gguf
            .raw_location(name)
            .ok_or_else(|| candle::Error::Msg(format!("qwen4exp: missing tensor {name}")))?;
        let dims = info.shape.dims().to_vec();
        if dims.len() < 2 {
            candle::bail!("qwen4exp: {name} is not sliceable by outer index: {dims:?}");
        }
        let inner: usize = dims[1..].iter().product();
        let dtype = info.ggml_dtype;
        if !inner.is_multiple_of(dtype.block_size()) {
            candle::bail!("qwen4exp: {name} inner extent {inner} does not tile {dtype:?} blocks");
        }
        Ok(Self {
            split,
            offset,
            dtype,
            dims: dims.clone(),
            outer_bytes: inner / dtype.block_size() * dtype.type_size(),
        })
    }

    /// Read outer indices `[start, start + count)` and dequantize to F32.
    fn read_f32(
        &self,
        gguf: &GgufModel,
        start: usize,
        count: usize,
        device: &Device,
    ) -> Result<Tensor> {
        if start + count > self.dims[0] {
            candle::bail!(
                "qwen4exp: outer range {start}+{count} exceeds {} rows",
                self.dims[0]
            );
        }
        let mut buf = vec![0u8; count * self.outer_bytes];
        gguf.read_at(
            self.split,
            self.offset + (start * self.outer_bytes) as u64,
            &mut buf,
        )?;
        let mut dims = self.dims.clone();
        dims[0] = count;
        if self.dtype.is_ko() {
            // KO bytes are the lane-major GPU chunk layout; `qtensor_from_ggml`
            // refuses them on the CPU (there is no CPU block codec for that
            // layout), so the oracle decodes through `dequant_ko` — each outer
            // index is one whole 2-D KO image.
            let inner: Vec<usize> = dims[1..].to_vec();
            let (rows, cols) = match inner.len() {
                2 => (inner[0], inner[1]),
                other => {
                    candle::bail!("qwen4exp: a KO slab must be outer × 2-D, got {other}+1 dims")
                }
            };
            let per = self.outer_bytes;
            let mut vals = Vec::with_capacity(count * rows * cols);
            for c in 0..count {
                vals.extend(dequant_ko(
                    &buf[c * per..(c + 1) * per],
                    rows,
                    cols,
                    self.dtype,
                ));
            }
            return Tensor::from_vec(vals, dims, device);
        }
        qtensor_from_ggml(self.dtype, &buf, dims, device)?.dequantize(device)
    }
}

/// The routed experts of every layer, on disk. Layer `li`'s three slabs are
/// indexed by expert: `gate`/`up` are `[E, ffn, hidden]`, `down` is
/// `[E, hidden, ffn]`, so expert `e` is outer index `e` of each.
struct DiskExperts {
    gguf: Arc<GgufModel>,
    device: Device,
    /// `[layer] → (gate, up, down)`.
    slabs: Vec<(DiskSlab, DiskSlab, DiskSlab)>,
}

impl ExpertSource for DiskExperts {
    fn expert(&self, layer: usize, e: usize) -> Result<FfnWeights> {
        let (gate, up, down) = &self.slabs[layer];
        Ok(FfnWeights {
            gate: gate.read_f32(&self.gguf, e, 1, &self.device)?.squeeze(0)?,
            up: up.read_f32(&self.gguf, e, 1, &self.device)?.squeeze(0)?,
            down: down.read_f32(&self.gguf, e, 1, &self.device)?.squeeze(0)?,
        })
    }
}

/// The PLE table's disk half: one row's quantized record, read with direct I/O
/// — what the row cache calls on a miss.
///
/// **Direct, on handles of its own, never through the loader's buffered one.**
/// The table lives in the model pack beside the expert section, and on Windows
/// a file with any cached view open — a buffered handle that has read, or a
/// mapping — has its unbuffered reads served one at a time: measured on the
/// 16 GB laptop (`direct_io::tests::read_method_sweep`), the stager's expert
/// reads ran 6.5 GB/s on the pack alone and 4.1 GB/s beside a buffered handle
/// that had read its header. This fetch held the loader's `GgufModel` — and its
/// buffered handle — for the model's lifetime, which pinned every Flash-Next
/// prefill to the slower figure.
struct DiskPleFetch {
    file: DirectFile,
    slab: DiskSlab,
    /// [`Self::fetch_range`]'s aligned buffer, kept across the background
    /// fill's runs rather than allocated for each.
    range_scratch: Mutex<AlignedScratch>,
}

impl PleRowFetch for DiskPleFetch {
    fn fetch(&self, id: u32, dst: &mut [u8]) -> Result<()> {
        if id as usize >= self.slab.dims[0] {
            candle::bail!("ple: row {id} past the {}-row table", self.slab.dims[0]);
        }
        // The sectors holding the record: direct I/O reads whole, aligned
        // sectors, and a record is a few hundred bytes anywhere in one or two.
        let at = self.slab.offset + id as u64 * self.slab.outer_bytes as u64;
        let sector = DIRECT_IO_SECTOR as u64;
        let start = at / sector * sector;
        let span = round_up_sector((at - start) as usize + dst.len());
        let mut window = AlignedScratch::new();
        window.ensure(span).map_err(candle::Error::wrap)?;
        self.file
            .read_at(start, window.as_mut_slice(span))
            .map_err(|e| candle::Error::Msg(format!("ple: row {id} read: {e}")))?;
        let from = (at - start) as usize;
        dst.copy_from_slice(&window.as_slice(span)[from..from + dst.len()]);
        Ok(())
    }

    /// Rows `first..first + n` in long reads: the run's sector-aligned span cut
    /// into stripes of [`PLE_RANGE_STRIPE`], all in flight at once, copied out
    /// past the alignment.
    fn fetch_range(&self, first: u32, n: u32, dst: &mut [u8]) -> Result<()> {
        let rec = self.slab.outer_bytes;
        let (first, n) = (first as usize, n as usize);
        if first + n > self.slab.dims[0] || dst.len() != n * rec {
            candle::bail!(
                "ple: rows {first}+{n} ({} bytes) of a {}-row table",
                dst.len(),
                self.slab.dims[0]
            );
        }
        let sector = DIRECT_IO_SECTOR as u64;
        let at = self.slab.offset + (first * rec) as u64;
        let start = at / sector * sector;
        let span = round_up_sector((at - start) as usize + dst.len());
        let mut scratch = self
            .range_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        scratch.ensure(span).map_err(candle::Error::wrap)?;
        {
            let mut stripes: Vec<StripeRead<'_>> = scratch
                .as_mut_slice(span)
                .chunks_mut(PLE_RANGE_STRIPE)
                .enumerate()
                .map(|(i, dest)| StripeRead {
                    file_offset: start + (i * PLE_RANGE_STRIPE) as u64,
                    dest,
                })
                .collect();
            self.file
                .read_stripes_concurrent(&mut stripes)
                .map_err(|e| candle::Error::Msg(format!("ple: rows {first}+{n} read: {e}")))?;
        }
        let from = (at - start) as usize;
        dst.copy_from_slice(&scratch.as_slice(span)[from..from + dst.len()]);
        Ok(())
    }

    /// A gather's misses together: sorted into sector windows, records that
    /// share a sector read through one ([`record_windows`]), every window in
    /// flight at once across the file's handles
    /// ([`DirectFile::read_stripes_concurrent`]) — the drive's queue kept full
    /// rather than one round trip per row.
    fn fetch_many(&self, ids: &[u32], dst: &mut [u8]) -> Result<()> {
        let rec = self.slab.outer_bytes;
        if dst.len() != ids.len() * rec {
            candle::bail!("ple: {} bytes for {} rows of {rec}", dst.len(), ids.len());
        }
        let mut offsets = Vec::with_capacity(ids.len());
        for &id in ids {
            if id as usize >= self.slab.dims[0] {
                candle::bail!("ple: row {id} past the {}-row table", self.slab.dims[0]);
            }
            offsets.push(self.slab.offset + id as u64 * rec as u64);
        }
        let w = record_windows::plan(&offsets, rec, DIRECT_IO_SECTOR as u64, PLE_READ_WINDOW);
        let total: usize = w.spans.iter().map(|&(_, len)| len).sum();
        let mut scratch = AlignedScratch::new();
        scratch.ensure(total).map_err(candle::Error::wrap)?;
        {
            let mut rest = scratch.as_mut_slice(total);
            let mut stripes = Vec::with_capacity(w.spans.len());
            for &(file_offset, len) in &w.spans {
                let (dest, tail) = rest.split_at_mut(len);
                stripes.push(StripeRead { file_offset, dest });
                rest = tail;
            }
            self.file
                .read_stripes_concurrent(&mut stripes)
                .map_err(|e| candle::Error::Msg(format!("ple: batched row read: {e}")))?;
        }
        let read = scratch.as_slice(total);
        let mut base = Vec::with_capacity(w.spans.len());
        let mut at = 0usize;
        for &(_, len) in &w.spans {
            base.push(at);
            at += len;
        }
        for (i, &(window, offset)) in w.at.iter().enumerate() {
            let from = base[window] + offset;
            dst[i * rec..(i + 1) * rec].copy_from_slice(&read[from..from + rec]);
        }
        Ok(())
    }
}

/// One stripe of [`DiskPleFetch::fetch_range`]'s sequential reads: 4 MiB, a
/// multiple of the sector, sixteen to a 64 MiB run.
const PLE_RANGE_STRIPE: usize = 4 << 20;

/// The longest read [`DiskPleFetch::fetch_many`] merges neighbouring records
/// into. Records cluster only where hashed rows happen to fall near each other,
/// so most windows are a sector or two; the cap keeps a dense run from
/// becoming one long read that leaves the other handles idle.
const PLE_READ_WINDOW: usize = 64 * 1024;

/// The PLE table behind the §0.1 cache: NVMe records, a bounded non-pinned
/// RAM row cache, rows held and gathered **quantized** (the engine uploads
/// the gathered records and dequantizes on the card; the oracle widens the
/// same bytes host-side, so the two consume identical records).
struct CachedPle {
    /// The rows held: the whole table where this machine's share of RAM
    /// holds it ([`ResidentTable`]), else the bounded row cache.
    cache: Arc<dyn PleRows>,
    /// Reads a prompt's rows into `cache` ahead of its forward.
    warmer: PleWarmer,
    dtype: GgmlDType,
    head_dim: usize,
    device: Device,
}

impl PleSource for CachedPle {
    /// On the card the records are uploaded quantized and widened there, both
    /// on `root`'s arena when one is given, so neither the upload nor the F32
    /// rows the PLE block reads is a pool allocation per forward. The host
    /// oracle widens the same records with the CPU Q8_0 codec.
    fn rows(&self, ids: &[u32], root: Option<WaveTicket>) -> Result<Tensor> {
        let mut buf = Vec::new();
        {
            let _gather = profile_span("ple:gather");
            self.cache.gather(ids, &mut buf)?;
        }
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let _upload = profile_span("ple:upload");
            return dequant_rows_on_device(
                &self.device,
                buf,
                ids.len(),
                self.dtype,
                self.head_dim,
                root,
            );
        }
        let _ = root;
        qtensor_from_ggml(
            self.dtype,
            &buf,
            vec![ids.len(), self.head_dim],
            &self.device,
        )?
        .dequantize(&self.device)
    }

    fn cache_stats(&self) -> Option<PleCacheStats> {
        Some(self.cache.stats())
    }

    fn rows_ready(&self, prev: &[u32], tokens: &[u32], ids: &dyn Fn() -> Vec<u32>) -> bool {
        self.warmer.ready(prev, tokens, ids)
    }
}

/// Dequantize one whole tensor to F32.
fn f32t(gguf: &mut GgufModel, name: &str, device: &Device) -> Result<Tensor> {
    gguf.qtensor(name, device)?.dequantize(device)
}

/// Split a weight the converter writes fused as `[a | b]` along its output
/// dimension (candle axis 0) into `a` (the first `len_a` rows) and `b` (the
/// rest). Mirrors llama.cpp `create_merged` in `src/models/qwen4exp.cpp`: the
/// first tensor of the tuple occupies the low rows, the second the high rows.
fn split_out_dim(w: &Tensor, len_a: usize) -> Result<(Tensor, Tensor)> {
    let total = w.dim(0)?;
    if len_a == 0 || len_a >= total {
        candle::bail!("qwen4exp: merged weight out dim {total}, split at {len_a} out of range");
    }
    Ok((
        w.narrow(0, 0, len_a)?.contiguous()?,
        w.narrow(0, len_a, total - len_a)?.contiguous()?,
    ))
}

/// Load a `[a | b]` weight pair, preferring the fused tensor the current
/// converter writes and falling back to the separate `a`/`b` tensors an older
/// converter wrote (the Flash-Next pin predates the fusion). Both spellings are
/// real upstream artifacts, so this is format variance, not a feature flag.
fn load_merged(
    gguf: &mut GgufModel,
    fused: &str,
    name_a: &str,
    name_b: &str,
    len_a: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    if gguf.info(fused).is_some() {
        split_out_dim(&f32t(gguf, fused, device)?, len_a)
    } else {
        Ok((f32t(gguf, name_a, device)?, f32t(gguf, name_b, device)?))
    }
}

/// The n-gram (PLE) table's name in the artifact.
const PLE_TABLE: &str = "per_layer_token_embd.weight";

/// The token embedding's name in the artifact.
pub(crate) const TOKEN_EMBD: &str = "token_embd.weight";

/// The output head's name in the artifact; absent with tied embeddings.
const OUTPUT: &str = "output.weight";

/// A tensor's size in the file.
fn tensor_bytes(info: &TensorInfo) -> usize {
    info.shape.elem_count() / info.ggml_dtype.block_size() * info.ggml_dtype.type_size()
}

/// Mapped bytes outside the expert slabs that host RAM never serves after load
/// — the figure `ExpertCacheSetup::offloaded_bytes` takes, so the host budget
/// reserves only what this engine really keeps reading from the host.
///
/// Two kinds, and between them every non-expert byte but one arena:
///
/// - **The n-gram (PLE) table**, read only through the §0.1 row cache, so its
///   pages are that cache's to serve — less the cache's own arena, which is
///   real pageable RAM and stays reserved.
/// - **Every other tensor**, which the load reads once into device memory (the
///   dense block, or the pool for the embedding) through a per-tensor buffer
///   that is dropped at upload. Nothing reads them from the file again, so
///   their pages are the OS file cache's, not this engine's. Reserved, they
///   were 5.2 GiB of a 31.5 GiB box held back from the warm tier for weights
///   living on the card.
pub(crate) fn offloaded_bytes(content: &Content) -> Result<u64> {
    offloaded_bytes_with(content, ple_cache_bytes)
}

/// [`offloaded_bytes`] with the row cache's arena for a table of a given size
/// answered by `cache_for`.
fn offloaded_bytes_with(content: &Content, cache_for: impl Fn(u64) -> u64) -> Result<u64> {
    let table = content
        .tensor_infos
        .get(PLE_TABLE)
        .ok_or_else(|| candle::Error::Msg(format!("qwen4exp: no {PLE_TABLE}")))?;
    let device_resident: u64 = content
        .tensor_infos
        .iter()
        .filter(|(name, _)| name.as_str() != PLE_TABLE && !name.ends_with("_exps.weight"))
        .map(|(_, info)| tensor_bytes(info) as u64)
        .sum();
    let table = tensor_bytes(table) as u64;
    Ok(table.saturating_sub(cache_for(table)) + device_resident)
}

/// The driver's ground the engine's load needs — [`peak_load_pool_bytes`] over
/// every tensor the load reads to the device whole.
///
/// The span never grows, so this figure stays outside it for the life of the
/// process (`docs/driver_model.md` §4): every MiB here is a MiB of expert slots.
/// Three tensors are therefore left out, each because it never stands on the
/// card whole:
///
/// - the n-gram table, the checkpoint's largest 2-D tensor by two orders of
///   magnitude (54 GB against a ~1 GB head), which its row cache reads from
///   the file;
/// - the token embedding, copied from the host straight into the dense block
///   (`dense_span::place_host_in_dense`) — 644 MiB on Flash-Next, the largest
///   tensor the load reads;
/// - the output head, when its twin is repacked from the host a band at a time
///   (`dense_span::bands_from_host`) — 644 MiB again.
///
/// Bounded with the embedding and the head, Flash-Next's headroom was 1,384 MiB;
/// without them it is its largest attention projection (32 MiB) and the
/// repack's two bands, 128 MiB.
pub(crate) fn load_headroom_bytes(content: &Content, mode: Int8Mode) -> usize {
    let head = lm_head_name(content);
    peak_load_pool_bytes(
        content
            .tensor_infos
            .iter()
            .filter(|(name, info)| {
                let name = name.as_str();
                name != PLE_TABLE
                    && name != TOKEN_EMBD
                    && !(name == head && bands_from_host(info, mode))
            })
            .map(|(_, info)| info),
    )
}

/// The tensor the engine projects logits through: `output.weight`, or the
/// token embedding on a checkpoint with tied embeddings.
pub(crate) fn lm_head_name(content: &Content) -> &'static str {
    if content.tensor_infos.contains_key(OUTPUT) {
        OUTPUT
    } else {
        TOKEN_EMBD
    }
}

/// One HC module's four (or three, at the head) tensors.
fn hc_weights(
    gguf: &mut GgufModel,
    prefix: &str,
    with_inject: bool,
    hc: usize,
    device: &Device,
) -> Result<HcWeights> {
    // The inject rows are stacked under the down projection, exactly as the
    // engine loader does it — `HcWeights::down` says why. The oracle has to
    // build the same layout or it would not be reading the same weight.
    // The current converter fuses `down` and `inject` into one `[down | inject]`
    // tensor stacked on the output dim — exactly the layout this loader builds
    // by hand from the separate tensors an older converter wrote, so a fused
    // tensor is used directly. Only the per-layer HC modules carry inject;
    // `output_hc` has no inject and no fused form.
    let fused = format!("{prefix}_down_inject.weight");
    let down = if with_inject && gguf.info(&fused).is_some() {
        f32t(gguf, &fused, device)?
    } else {
        let down = f32t(gguf, &format!("{prefix}_down.weight"), device)?;
        if with_inject {
            let inject = f32t(gguf, &format!("{prefix}_inject.weight"), device)?;
            Tensor::cat(&[&down, &inject], 0)?.contiguous()?
        } else {
            down
        }
    };
    HcWeights::from_checkpoint(
        f32t(gguf, &format!("{prefix}_norm.weight"), device)?,
        down,
        f32t(gguf, &format!("{prefix}_up.weight"), device)?,
        hc,
    )
}

/// Load the oracle model from any member path of the split GGUF. Everything
/// lands on `device` (the oracle's home is the CPU).
pub fn load_oracle_model(one_split: &Path, device: &Device) -> Result<Qwen4ExpModel> {
    let paths = GgufModel::discover_splits(one_split)?;
    let mut gguf = GgufModel::open(&paths)?;

    match gguf.metadata.get("general.architecture") {
        Some(Value::String(a)) if a == "qwen4exp" => {}
        other => candle::bail!(
            "qwen4exp: general.architecture is {other:?}, not \"qwen4exp\" — wrong checkpoint"
        ),
    }
    let cfg = Qwen4ExpConfig::from_gguf_metadata(&gguf.metadata)?;

    let embed = f32t(&mut gguf, TOKEN_EMBD, device)?;
    let lm_head = if gguf.info("output.weight").is_some() {
        f32t(&mut gguf, "output.weight", device)?
    } else {
        embed.clone()
    };
    let hc = cfg.hc.count;
    let out_hc = hc_weights(&mut gguf, "output_hc", false, hc, device)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    let mut expert_slabs = Vec::with_capacity(cfg.num_layers);
    let mut ple_w: Option<PleWeights> = None;
    for li in 0..cfg.num_layers {
        let p = format!("blk.{li}");
        let g = &mut gguf;
        let hc_attn = hc_weights(g, &format!("{p}.hc_attn"), true, hc, device)?;
        let hc_ffn = hc_weights(g, &format!("{p}.hc_ffn"), true, hc, device)?;

        let mix = match cfg.layer_kinds[li] {
            LayerKind::DeltaNet => {
                let dn = &cfg.delta_net;
                let qkv_out = (2 * dn.n_k_heads + dn.n_v_heads) * dn.head_dim;
                let (wqkv, wz) = load_merged(
                    g,
                    &format!("{p}.attn_qkv_gate.weight"),
                    &format!("{p}.attn_qkv.weight"),
                    &format!("{p}.attn_gate.weight"),
                    qkv_out,
                    device,
                )?;
                let (w_beta, w_alpha) = load_merged(
                    g,
                    &format!("{p}.ssm_beta_alpha.weight"),
                    &format!("{p}.ssm_beta.weight"),
                    &format!("{p}.ssm_alpha.weight"),
                    dn.n_v_heads,
                    device,
                )?;
                LayerMix::DeltaNet(DeltaNetWeights {
                    wqkv,
                    wz,
                    w_beta,
                    w_alpha,
                    dt_bias: f32t(g, &format!("{p}.ssm_dt.bias"), device)?,
                    a: f32t(g, &format!("{p}.ssm_a"), device)?,
                    conv: f32t(g, &format!("{p}.ssm_conv1d.weight"), device)?,
                    norm: f32t(g, &format!("{p}.ssm_norm.weight"), device)?,
                    w_out: f32t(g, &format!("{p}.ssm_out.weight"), device)?,
                })
            }
            LayerKind::Attention => LayerMix::Attention {
                attn: AttentionWeights {
                    wq: f32t(g, &format!("{p}.attn_q.weight"), device)?,
                    wk: f32t(g, &format!("{p}.attn_k.weight"), device)?,
                    wv: f32t(g, &format!("{p}.attn_v.weight"), device)?,
                    wo: f32t(g, &format!("{p}.attn_output.weight"), device)?,
                    q_norm: f32t(g, &format!("{p}.attn_q_norm.weight"), device)?,
                    k_norm: f32t(g, &format!("{p}.attn_k_norm.weight"), device)?,
                },
                indexer: IndexerWeights {
                    q_proj: f32t(g, &format!("{p}.indexer.q_proj.weight"), device)?,
                    k_proj: f32t(g, &format!("{p}.indexer.k_proj.weight"), device)?,
                    q_norm: f32t(g, &format!("{p}.indexer.q_norm.weight"), device)?,
                    k_norm: f32t(g, &format!("{p}.indexer.k_norm.weight"), device)?,
                },
                compress_ratio: cfg.compress_ratios[li],
            },
        };

        if li == cfg.ple.layer {
            ple_w = Some(PleWeights {
                key: f32t(g, &format!("{p}.ple_key.weight"), device)?,
                value: f32t(g, &format!("{p}.ple_value.weight"), device)?,
                norm_key: f32t(g, &format!("{p}.ple_norm_key.weight"), device)?,
                norm_query: f32t(g, &format!("{p}.ple_norm_query.weight"), device)?,
                norm_conv: f32t(g, &format!("{p}.ple_norm_conv.weight"), device)?,
                conv: f32t(g, &format!("{p}.ple_conv1d.weight"), device)?,
            });
        }

        let router = f32t(g, &format!("{p}.ffn_gate_inp.weight"), device)?;
        let shared = FfnWeights {
            gate: f32t(g, &format!("{p}.ffn_gate_shexp.weight"), device)?,
            up: f32t(g, &format!("{p}.ffn_up_shexp.weight"), device)?,
            down: f32t(g, &format!("{p}.ffn_down_shexp.weight"), device)?,
        };
        let shared_gate = f32t(g, &format!("{p}.ffn_gate_inp_shexp.weight"), device)?
            .reshape((1, cfg.hidden_size))?;

        expert_slabs.push((
            DiskSlab::locate(&gguf, &format!("{p}.ffn_gate_exps.weight"))?,
            DiskSlab::locate(&gguf, &format!("{p}.ffn_up_exps.weight"))?,
            DiskSlab::locate(&gguf, &format!("{p}.ffn_down_exps.weight"))?,
        ));
        for (name, slab) in [
            ("gate", &expert_slabs[li].0),
            ("up", &expert_slabs[li].1),
            ("down", &expert_slabs[li].2),
        ] {
            if slab.dims[0] != cfg.moe.n_experts {
                candle::bail!(
                    "qwen4exp: blk.{li} ffn_{name}_exps has {} experts, metadata says {}",
                    slab.dims[0],
                    cfg.moe.n_experts
                );
            }
        }

        layers.push(Qwen4ExpLayer {
            hc_attn,
            hc_ffn,
            mix,
            router,
            shared,
            shared_gate,
        });
    }

    let ple_w = ple_w.ok_or_else(|| {
        candle::Error::Msg(format!(
            "qwen4exp: PLE layer {} produced no weights — schedule/tensor mismatch",
            cfg.ple.layer
        ))
    })?;

    let rope = RopeTables::new(
        cfg.rope_dim,
        cfg.rope_theta,
        cfg.max_position_embeddings.min(65_536),
        device,
    )?;

    let ple_table = open_cached_ple(&gguf, &cfg, device)?;
    let gguf = Arc::new(gguf);
    Ok(Qwen4ExpModel {
        embed,
        layers,
        ple_w,
        out_hc,
        lm_head,
        rope,
        experts: Box::new(DiskExperts {
            gguf,
            device: device.clone(),
            slabs: expert_slabs,
        }),
        ple_table,
        cfg,
    })
}

/// Open the §0.1 PLE source — the 320M-row table behind the bounded RAM row
/// cache — located through an open GGUF and read through direct-I/O handles of
/// its own ([`DiskPleFetch`]), so the caller's GGUF reader can be dropped once
/// loading is done. Shared by the oracle above and the GPU engine, so both
/// consume identical quantized records.
pub(crate) fn open_cached_ple(
    gguf: &GgufModel,
    cfg: &Qwen4ExpConfig,
    device: &Device,
) -> Result<Box<dyn PleSource>> {
    let ple_slab = DiskSlab::locate(gguf, PLE_TABLE)?;
    if ple_slab.dims[1] != cfg.ple.head_dim {
        candle::bail!(
            "qwen4exp: PLE table width {} != embedding_length_per_layer_input {}",
            ple_slab.dims[1],
            cfg.ple.head_dim
        );
    }
    // The card widens rows with a per-format kernel (Q8_0 or Q5_0) over whole
    // 32-element blocks; any other dtype or a record stride that disagrees with
    // the table's own width would be read as garbage, so refuse it here.
    if device.is_cuda() {
        let n_elems = ple_slab.dims[1];
        let kernel_dtype = matches!(ple_slab.dtype, GgmlDType::Q8_0 | GgmlDType::Q5_0);
        let want_bytes = record_bytes_for(ple_slab.dtype, n_elems);
        if !kernel_dtype || !n_elems.is_multiple_of(32) || ple_slab.outer_bytes != want_bytes {
            candle::bail!(
                "qwen4exp: the device PLE gather supports Q8_0 or Q5_0 tables in whole \
                 32-element blocks; got {:?} × {n_elems} ({} bytes/row, expected {want_bytes})",
                ple_slab.dtype,
                ple_slab.outer_bytes
            );
        }
    }
    let table_rows = ple_slab.dims[0] as u64;
    for (h, (&off, &vocab)) in cfg
        .ple
        .head_offsets
        .iter()
        .zip(&cfg.ple.head_vocab_sizes)
        .enumerate()
    {
        if off + vocab > table_rows {
            candle::bail!(
                "qwen4exp: PLE head {h} range {off}+{vocab} exceeds the {table_rows}-row table"
            );
        }
    }
    let ple_record_bytes = ple_slab.outer_bytes;
    let file = DirectFile::open(&gguf.paths()[ple_slab.split]).map_err(candle::Error::wrap)?;
    let dtype = ple_slab.dtype;
    let table_bytes = table_rows * ple_record_bytes as u64;
    let arena = ple_cache_bytes(table_bytes);
    let fetch = DiskPleFetch {
        file,
        slab: ple_slab,
        range_scratch: Mutex::new(AlignedScratch::new()),
    };
    // A share of RAM that holds the whole table holds it by row, read in
    // whole from the moment it opens; a smaller one caches the rows read.
    let cache: Arc<dyn PleRows> = if arena >= table_bytes {
        let table = Arc::new(ResidentTable::new(
            fetch,
            ple_record_bytes,
            table_rows as usize,
        )?);
        fill_in_background(Arc::clone(&table));
        table
    } else {
        Arc::new(PleRowCache::new(fetch, ple_record_bytes, arena as usize)?)
    };
    Ok(Box::new(CachedPle {
        dtype,
        head_dim: cfg.ple.head_dim,
        device: device.clone(),
        warmer: PleWarmer::new(Arc::clone(&cache)),
        cache,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4exp::ple_cache_size::{
        ple_cache_bytes_for, PLE_CACHE_MIN, PLE_CACHE_SHARE,
    };
    use candle::quantized::cuda::REPACK_BAND_BYTES;
    use candle::quantized::gguf_file::VersionedMagic;
    use std::collections::HashMap;

    fn info(dtype: GgmlDType, dims: &[usize]) -> TensorInfo {
        TensorInfo {
            ggml_dtype: dtype,
            shape: dims.into(),
            offset: 0,
        }
    }

    fn content(tensors: &[(&str, TensorInfo)]) -> Content {
        Content {
            magic: VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: tensors
                .iter()
                .map(|(n, i)| (n.to_string(), i.clone()))
                .collect(),
            tensor_data_offset: 0,
        }
    }

    /// The headroom is the largest 2-D tensor the load reads to the device
    /// whole, plus the repack's two bands — and nothing for the n-gram table,
    /// which never leaves the file, or the embedding, which is copied from the
    /// host into the dense block. A head the KO matmul cannot tile is read
    /// whole in any mode, so it is counted.
    #[test]
    fn the_headroom_counts_only_what_stands_on_the_card_whole() {
        let content = content(&[
            // 32 × 64 Q8_0: 64 blocks of 34 bytes, larger than the head — and
            // left out.
            (TOKEN_EMBD, info(GgmlDType::Q8_0, &[32, 64])),
            // 16 × 64 Q8_0: 32 blocks — the largest tensor read whole.
            (OUTPUT, info(GgmlDType::Q8_0, &[16, 64])),
            // 8 × 64 Q8_0: 16 blocks.
            ("blk.0.attn_q.weight", info(GgmlDType::Q8_0, &[8, 64])),
            // Larger than all of them, and left out.
            (PLE_TABLE, info(GgmlDType::Q8_0, &[1000, 64])),
            // 3-D, so never repacked through the pool.
            (
                "blk.0.ffn_up_exps.weight",
                info(GgmlDType::Q8_0, &[4, 64, 64]),
            ),
        ]);
        for mode in [Int8Mode::Off, Int8Mode::Performance, Int8Mode::Precision] {
            assert_eq!(
                load_headroom_bytes(&content, mode),
                32 * 34 + 2 * REPACK_BAND_BYTES,
                "{mode:?}"
            );
        }
    }

    /// A head the KO matmul tiles is repacked from the host under an int8 mode
    /// and left out; at `Off` it has no twin, is read whole, and is counted.
    /// With tied embeddings the head is the embedding, left out either way.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_banded_head_is_left_out_of_the_headroom() {
        // 64 × 256 Q8_0: 512 blocks of 34 bytes.
        let head = info(GgmlDType::Q8_0, &[64, 256]);
        // 8 × 64 Q8_0: 16 blocks.
        let q = info(GgmlDType::Q8_0, &[8, 64]);
        let untied = content(&[(OUTPUT, head.clone()), ("blk.0.attn_q.weight", q.clone())]);
        assert_eq!(
            load_headroom_bytes(&untied, Int8Mode::Performance),
            16 * 34 + 2 * REPACK_BAND_BYTES
        );
        assert_eq!(
            load_headroom_bytes(&untied, Int8Mode::Off),
            512 * 34 + 2 * REPACK_BAND_BYTES
        );
        let tied = content(&[(TOKEN_EMBD, head), ("blk.0.attn_q.weight", q)]);
        assert_eq!(lm_head_name(&tied), TOKEN_EMBD);
        assert_eq!(
            load_headroom_bytes(&tied, Int8Mode::Off),
            16 * 34 + 2 * REPACK_BAND_BYTES
        );
    }

    /// Offloaded is every non-expert tensor the load puts on the device, plus
    /// the n-gram table less the row cache's arena — and never an expert slab,
    /// which the pack serves and the expert cache already subtracts.
    #[test]
    fn offloaded_counts_the_device_residents_and_the_table_past_its_cache() {
        // A table bigger than the cache arena: 2 GiB + 68 000 bytes of Q8_0.
        let arena = PLE_CACHE_MIN as usize;
        let table_rows = arena / 68 + 1000;
        let tensor_infos: HashMap<String, TensorInfo> = [
            (TOKEN_EMBD, info(GgmlDType::Q8_0, &[8, 64])),
            ("output.weight", info(GgmlDType::Q8_0, &[16, 64])),
            (PLE_TABLE, info(GgmlDType::Q8_0, &[table_rows, 64])),
            (
                "blk.0.ffn_up_exps.weight",
                info(GgmlDType::Q8_0, &[4, 64, 64]),
            ),
        ]
        .into_iter()
        .map(|(n, i)| (n.to_string(), i))
        .collect();
        let content = Content {
            magic: VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos,
            tensor_data_offset: 0,
        };
        let table = (table_rows * 68) as u64;
        assert_eq!(
            offloaded_bytes_with(&content, |t| ple_cache_bytes_for(16 << 30, t)).unwrap(),
            table - arena as u64 + (8 + 16) * 68
        );
        // A machine whose share is bigger keeps that much more reserved.
        let share = (186u64 << 30) / PLE_CACHE_SHARE;
        assert_eq!(
            offloaded_bytes_with(&content, |t| ple_cache_bytes_for(186 << 30, t)).unwrap(),
            table.saturating_sub(share) + (8 + 16) * 68
        );
    }

    /// An artifact with no n-gram table is not this engine's; the figure is
    /// refused rather than guessed.
    #[test]
    fn offloaded_requires_the_ngram_table() {
        let content = Content {
            magic: VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: HashMap::new(),
            tensor_data_offset: 0,
        };
        assert!(offloaded_bytes(&content).is_err());
    }

    /// The fused-weight split takes the first `len_a` output rows as `a` and the
    /// rest as `b` — the order and axis llama.cpp's `create_merged` uses. A
    /// wrong axis or order here is wrong attention with no error, so assert the
    /// exact rows, not just the shapes.
    #[test]
    fn split_out_dim_is_first_a_then_b_on_axis_0() -> Result<()> {
        let dev = &Device::Cpu;
        // out = 5 (a = 2, b = 3), in = 2. Row r holds [2r, 2r+1].
        let w = Tensor::from_vec(
            (0..10u32).map(|x| x as f32).collect::<Vec<_>>(),
            (5, 2),
            dev,
        )?;
        let (a, b) = split_out_dim(&w, 2)?;
        assert_eq!(a.dims(), &[2, 2]);
        assert_eq!(b.dims(), &[3, 2]);
        assert_eq!(a.flatten_all()?.to_vec1::<f32>()?, vec![0., 1., 2., 3.]);
        assert_eq!(
            b.flatten_all()?.to_vec1::<f32>()?,
            vec![4., 5., 6., 7., 8., 9.]
        );
        // Out-of-range splits are refused rather than producing an empty tensor.
        assert!(split_out_dim(&w, 0).is_err());
        assert!(split_out_dim(&w, 5).is_err());
        Ok(())
    }
}
