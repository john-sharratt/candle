//! The reading adapter applied to a placed section's V
//! (`docs/kv_reading_adapter.md` §3.3).
//!
//! A placed section's chunks are spliced into a reader's slot from storage.
//! Where the model carries a reading adapter, each chunk's V is read from its
//! stored bands, multiplied through `I + B·A` of its KV head, and written into
//! bands the returned sequence owns — the formats, palette maps and outer
//! scales of the stored ones, so the attention kernels read it as they read
//! any chunk. Its K is the stored chunk's own, shared. The stored chunks are
//! read and never written: every other slot, and the corpus, read them as
//! they were.
//!
//! One launch converts the whole sequence's V, one job per `(chunk, head)`,
//! on the device; nothing comes back to the host.

use std::collections::HashSet;

use super::*;
use candle::quantized::cuda::{adapter_len, palette4_adapt_v_buffered, ADAPTER_MAX_RANK};
use candle::{Storage, Tensor};

/// One KV layer's reading adapter, on the device: per KV head, A
/// (`rank × head_dim`) then B (`head_dim × rank`), row-major f32 over the
/// head's logical dims (`docs/kv_reading_adapter.md` §3.2).
#[derive(Debug, Clone)]
pub struct LayerAdapter {
    rank: usize,
    n_kv_head: usize,
    head_dim: usize,
    weights: Tensor,
}

impl LayerAdapter {
    /// The adapter of `weights`, laid out as above for `n_kv_head` heads of
    /// `head_dim` at `rank`, uploaded to `device`.
    pub fn new(
        rank: usize,
        n_kv_head: usize,
        head_dim: usize,
        weights: Vec<f32>,
        device: &Device,
    ) -> Result<Self> {
        if !(1..=ADAPTER_MAX_RANK).contains(&rank) {
            candle::bail!("a reading adapter of rank {rank}: 1..={ADAPTER_MAX_RANK} are applied");
        }
        let want = adapter_len(n_kv_head, head_dim, rank);
        if weights.len() != want {
            candle::bail!(
                "a reading adapter of {} floats: {n_kv_head} heads of {head_dim} at rank \
                 {rank} take {want}",
                weights.len()
            );
        }
        Ok(Self {
            rank,
            n_kv_head,
            head_dim,
            weights: Tensor::from_vec(weights, want, device)?,
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }
}

/// `seq` with every chunk's V multiplied through `adapter`, into V bands the
/// returned sequence alone holds; K, formats, palette maps, scales and
/// windows are the stored chunks'. A chunk that holds no token is the stored
/// one. `seq` must be on the device.
pub fn adapt_sealed_values(
    backing: &ChunkedKvBacking,
    seq: &SealedSequence,
    adapter: &LayerAdapter,
) -> Result<SealedSequence> {
    let Device::Cuda(cuda_dev) = &backing.inner.device else {
        candle::bail!("adapt_sealed_values: requires a CUDA device");
    };
    let n_kv_head = backing.n_kv_head();
    let head_dim = backing.head_dim();
    if (adapter.n_kv_head, adapter.head_dim) != (n_kv_head, head_dim) {
        candle::bail!(
            "adapt_sealed_values: an adapter of {} heads of {} for a layer of {n_kv_head} of \
             {head_dim}",
            adapter.n_kv_head,
            adapter.head_dim
        );
    }
    if seq.location != ArenaLocation::Gpu {
        candle::bail!("adapt_sealed_values: the sequence is not on the device");
    }
    let jobs: Vec<usize> = (0..seq.chunks.len())
        .filter(|&c| seq.chunks[c].token_count > 0)
        .collect();
    if jobs.is_empty() {
        return Ok(seq.clone());
    }

    // A V band per `(chunk, head, palette)`, in the class of the stored
    // band's format. A refusal drops what was claimed.
    let mut v_gids: Vec<Vec<ChunkGid>> = Vec::with_capacity(jobs.len());
    for &c in &jobs {
        let (_, v_fmt) = seq.chunks[c].format_tags()?;
        let gids = v_fmt
            .iter()
            .map(|&tag| {
                let format = KvFormat::from_tag(tag).ok_or_else(|| {
                    candle::Error::Msg(format!("a V band of unrecognised format tag {tag}"))
                })?;
                let key = backing.inner.arena_key_for(format, ArenaLocation::Gpu)?;
                backing.alloc_chunk_for_key(key)
            })
            .collect::<Result<Vec<ChunkGid>>>()?;
        v_gids.push(gids);
    }

    let descs = backing.inner.storage.read(|storage| {
        let mut descs: Vec<PalHeadDesc> = Vec::with_capacity(jobs.len() * n_kv_head);
        for (j, &c) in jobs.iter().enumerate() {
            descs.extend(adapt_descs(
                storage,
                &seq.chunks[c],
                &v_gids[j],
                n_kv_head,
                head_dim,
            )?);
        }
        Ok::<_, candle::Error>(descs)
    })??;

    let (weights, _) = adapter.weights.storage_and_layout();
    let Storage::Cuda(weights) = &*weights else {
        candle::bail!("adapt_sealed_values: the adapter is not on the device");
    };
    let generation = backing.begin_stager_generation_required();
    let stream = cuda_dev.cuda_stream();
    palette4_adapt_v_buffered(
        head_dim,
        &descs,
        n_kv_head,
        jobs.len(),
        weights.as_cuda_slice::<f32>()?,
        adapter.rank,
        &generation,
        &stream,
    )?;
    drop(generation);

    let mut chunks: Vec<SealedChunk> = seq.chunks.clone();
    for (j, &c) in jobs.iter().enumerate() {
        let stored = &seq.chunks[c];
        let mut gids: Vec<ChunkGid> = Vec::with_capacity(n_kv_head * GIDS_PER_HEAD);
        for h in 0..n_kv_head {
            for p in 0..N_PALETTE {
                gids.push(stored.gids.k_gid_pal(h, p).clone());
                gids.push(v_gids[j][h * N_PALETTE + p].clone());
            }
        }
        chunks[c].gids = HeadGids::from_vec(gids);
        chunks[c].meta = None;
    }

    // Each adapted chunk's device record, at its own V bands, in one upload.
    let needed: HashSet<usize> = jobs
        .iter()
        .flat_map(|&c| chunks[c].gids.as_slice().iter().map(|g| g.arena_idx()))
        .collect();
    let arena_infos = backing.resolve_arena_info_for(&needed)?;
    let metas = {
        let refs: Vec<ChunkRecordSrc<'_>> = jobs
            .iter()
            .map(|&c| {
                let chunk = &chunks[c];
                ChunkRecordSrc {
                    gids: &chunk.gids,
                    k_pal: chunk.k_pal.as_slice(),
                    v_pal: chunk.v_pal.as_slice(),
                    k_scale: chunk.k_scale.as_slice(),
                    v_scale: chunk.v_scale.as_slice(),
                    k_fmt: chunk.k_fmt.as_slice(),
                    v_fmt: chunk.v_fmt.as_slice(),
                }
            })
            .collect();
        backing.build_meta_records(&refs, &arena_infos)?
    };
    for (&c, meta) in jobs.iter().zip(metas) {
        chunks[c].meta = meta;
    }

    Ok(SealedSequence {
        chunks,
        token_count: seq.token_count,
        chunk_size: seq.chunk_size,
        location: seq.location,
    })
}

/// The convert descriptors of one chunk's heads: V read from `stored`'s bands
/// and written into `v_dst` (`h * N_PALETTE + p`), in the same formats, maps
/// and scales; K named as the stored chunk holds it, and left alone.
fn adapt_descs(
    storage: &ArenaStorageState,
    stored: &SealedChunk,
    v_dst: &[ChunkGid],
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Vec<PalHeadDesc>> {
    let (k_fmt, v_fmt) = stored.format_tags()?;
    let pal_bytes = head_dim / 4;
    let head_pal = |pal: &[u8], h: usize| {
        let mut map = identity_pal_map(head_dim);
        if pal.len() >= (h + 1) * pal_bytes {
            map[..pal_bytes].copy_from_slice(&pal[h * pal_bytes..(h + 1) * pal_bytes]);
        }
        map
    };
    let window = (i32::from(stored.offset) << 8) | i32::from(stored.token_count);
    let mut descs = Vec::with_capacity(n_kv_head);
    for h in 0..n_kv_head {
        let mut k_ptrs = [0u64; N_PALETTE];
        let mut v_src = [0u64; N_PALETTE];
        let mut v_out = [0u64; N_PALETTE];
        let mut k_fmts = [GgmlDType::F16; N_PALETTE];
        let mut v_fmts = [GgmlDType::F16; N_PALETTE];
        let mut k_scales = [1.0f32; N_PALETTE];
        let mut v_scales = [1.0f32; N_PALETTE];
        for p in 0..N_PALETTE {
            let b = h * N_PALETTE + p;
            k_ptrs[p] = band_ptr(storage, stored.gids.k_gid_pal(h, p), "stored K")?;
            v_src[p] = band_ptr(storage, stored.gids.v_gid_pal(h, p), "stored V")?;
            v_out[p] = band_ptr(storage, &v_dst[b], "adapted V")?;
            k_fmts[p] = band_ggml_dtype(k_fmt[b])?;
            v_fmts[p] = band_ggml_dtype(v_fmt[b])?;
            k_scales[p] = stored.k_scale.get(b).copied().unwrap_or(1.0);
            v_scales[p] = stored.v_scale.get(b).copied().unwrap_or(1.0);
        }
        let k_pal = head_pal(&stored.k_pal, h);
        let v_pal = head_pal(&stored.v_pal, h);
        descs.push(PalHeadDesc {
            k_src_arena_ptrs: k_ptrs,
            v_src_arena_ptrs: v_src,
            k_src_fmts: k_fmts,
            v_src_fmts: v_fmts,
            k_src_pal_map: k_pal,
            v_src_pal_map: v_pal,
            k_src_scales: k_scales,
            v_src_scales: v_scales,
            k_dst_arena_ptrs: k_ptrs,
            v_dst_arena_ptrs: v_out,
            k_dst_fmts: k_fmts,
            v_dst_fmts: v_fmts,
            k_dst_pal_map: k_pal,
            v_dst_pal_map: v_pal,
            k_dst_scales: k_scales,
            v_dst_scales: v_scales,
            valid_range: window,
        });
    }
    Ok(descs)
}
