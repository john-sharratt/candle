//! A section's stored keys at the signed layers, from the log, on the host.
//!
//! A section stream's chunk records are laid `chunk_index = layer ×
//! chunks_per_layer + chunk`, one record a KV layer's 32-token chunk holding
//! every head's bands. Its chunks per layer are the records it takes to cover
//! the section's tokens; its layer count is its records over that — the
//! capture layers, then the MTP draft head's. Signed layer `l` is KV capture
//! layer `params.capture[l]` (`SigParams::capture`), so each is read as its
//! own one-layer run of indices (`read_stream_chunks_batched`), then decoded
//! for every format the arenas store (`decode_cold_keys`).

use std::collections::HashSet;
use std::ops::Range;

use anyhow::Context;
use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::streams::{StreamDecl, StreamId};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::{history_len, SigParams, SIG_LAYERS};
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::{decode_cold_keys, ColdChunk};

use crate::attention::{HEAD_DIM, LH, N_KV_HEAD};

/// One section of a file, as the log holds it.
#[derive(Debug, Clone)]
pub struct SectionStream {
    pub path: String,
    pub stream: StreamId,
    /// Its tokens: one signature each.
    pub tokens: usize,
}

/// A knowledge-base section's file path, from its stream's debug name
/// (`shared/files/<path>@<digest>#<range>`).
pub fn section_path(debug_name: &str) -> &str {
    let name = debug_name
        .strip_prefix("shared/files/")
        .unwrap_or(debug_name);
    name.split(['@', '#']).next().unwrap_or(name)
}

/// The sections of the knowledge base that hold signatures, those of
/// `paths` alone when it is given.
pub fn section_streams(sub: &Substrate, paths: Option<&HashSet<String>>) -> Vec<SectionStream> {
    let mut out = Vec::new();
    for (sid, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        if !d.debug_name.starts_with("shared/files/") {
            continue;
        }
        let path = section_path(&d.debug_name);
        if paths.is_some_and(|p| !p.contains(path)) {
            continue;
        }
        let Some(tokens) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| history_len(&b))
        else {
            continue;
        };
        if tokens == 0 {
            continue;
        }
        out.push(SectionStream {
            path: path.to_string(),
            stream: sid,
            tokens,
        });
    }
    out
}

/// Chunks per layer: the records, in index order, whose token counts first
/// sum to `tokens`. `None` when they never do.
pub fn chunks_per_layer(token_counts: &[u64], tokens: usize) -> Option<usize> {
    let mut sum = 0u64;
    for (i, &n) in token_counts.iter().enumerate() {
        sum += n;
        if sum as usize == tokens {
            return Some(i + 1);
        }
        if sum as usize > tokens {
            return None;
        }
    }
    None
}

/// The signed layers' keys of one section, `[layer-head][token][dim]` — signed
/// layer `l` at KV layer `params.capture[l]` — and its token count.
pub fn read_signed_keys(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    s: &SectionStream,
    params: &SigParams,
    buf: &mut Vec<u8>,
) -> anyhow::Result<Vec<f32>> {
    let stream = sub
        .stream_of(s.stream)
        .with_context(|| format!("{}: no stream", s.path))?;
    let counts: Vec<u64> = stream.chunks.values().map(|l| l.token_count).collect();
    let cpl = chunks_per_layer(&counts, s.tokens)
        .with_context(|| format!("{}: chunks never cover its {} tokens", s.path, s.tokens))?;
    let layers = counts.len() / cpl;
    anyhow::ensure!(
        counts.len() == cpl * layers,
        "{}: {} records are not whole layers of {cpl}",
        s.path,
        counts.len()
    );
    let per_layer = N_KV_HEAD * s.tokens * HEAD_DIM;
    let mut out = vec![0f32; LH * s.tokens * HEAD_DIM];
    for l in 0..SIG_LAYERS {
        let kv = params.capture[l] as usize;
        anyhow::ensure!(kv < layers, "{}: no KV layer {kv} of {layers}", s.path);
        let k = read_layer(sp, sub, s, &counts, cpl, kv..kv + 1, buf)?;
        out[l * per_layer..(l + 1) * per_layer].copy_from_slice(&k);
    }
    Ok(out)
}

/// One section's chunk records at signed layer `l`, each with the tokens it
/// holds, in token order — the stored bands as the log holds them, undecoded.
pub fn read_signed_records(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    s: &SectionStream,
    params: &SigParams,
    l: usize,
    buf: &mut Vec<u8>,
) -> anyhow::Result<Vec<(ChunkPayload, u64)>> {
    let stream = sub
        .stream_of(s.stream)
        .with_context(|| format!("{}: no stream", s.path))?;
    let counts: Vec<u64> = stream.chunks.values().map(|l| l.token_count).collect();
    let cpl = chunks_per_layer(&counts, s.tokens)
        .with_context(|| format!("{}: chunks never cover its {} tokens", s.path, s.tokens))?;
    let kv = params.capture[l] as usize;
    anyhow::ensure!(
        (kv + 1) * cpl <= counts.len(),
        "{}: no KV layer {kv} of {}",
        s.path,
        counts.len() / cpl
    );
    let first = kv * cpl;
    let read =
        sp.read_stream_chunks_batched(sub, s.stream, first as u64..(first + cpl) as u64, buf)?;
    anyhow::ensure!(
        read.len() == cpl,
        "{}: read {} of {cpl} records",
        s.path,
        read.len()
    );
    Ok(read
        .into_iter()
        .zip(&counts[first..first + cpl])
        .map(|((_, p), &n)| (p, n))
        .collect())
}

/// One section's keys at KV `layers`, `[layer][head][token][dim]`.
fn read_layer(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    s: &SectionStream,
    counts: &[u64],
    cpl: usize,
    layers: Range<usize>,
    buf: &mut Vec<u8>,
) -> anyhow::Result<Vec<f32>> {
    let first = layers.start * cpl;
    let read =
        sp.read_stream_chunks_batched(sub, s.stream, first as u64..(layers.end * cpl) as u64, buf)?;
    anyhow::ensure!(
        read.len() == layers.len() * cpl,
        "{}: read {} of {} records",
        s.path,
        read.len(),
        layers.len() * cpl
    );
    let mut out = vec![0f32; layers.len() * N_KV_HEAD * s.tokens * HEAD_DIM];
    for (g, layer) in read.chunks(cpl).enumerate() {
        let mut at = 0usize;
        let layer_counts = &counts[first + g * cpl..first + (g + 1) * cpl];
        for ((idx, payload), &count) in layer.iter().zip(layer_counts) {
            let k = decode_cold_keys(&cold_view(payload, count), N_KV_HEAD, HEAD_DIM)
                .with_context(|| format!("{}: chunk {idx}", s.path))?;
            let n = count as usize;
            for h in 0..N_KV_HEAD {
                let dst = ((g * N_KV_HEAD + h) * s.tokens + at) * HEAD_DIM;
                out[dst..dst + n * HEAD_DIM]
                    .copy_from_slice(&k[h * n * HEAD_DIM..(h + 1) * n * HEAD_DIM]);
            }
            at += n;
        }
    }
    Ok(out)
}

/// A record as the K decoder reads it.
pub fn cold_view(p: &ChunkPayload, token_count: u64) -> ColdChunk<'_> {
    ColdChunk {
        offset: p.offset,
        token_count: token_count as u16,
        k_fmt: &p.k_formats,
        v_fmt: &p.v_formats,
        k_pal: &p.k_pal,
        v_pal: &p.v_pal,
        k_scale: &p.k_scale,
        v_scale: &p.v_scale,
        kv_bytes: &p.kv_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layer is the records that cover the section's tokens.** 70 tokens
    /// over 32 + 32 + 6 is three records; counts that step past it name no
    /// layer.
    #[test]
    fn a_layer_is_the_records_that_cover_the_tokens() {
        let counts = [32, 32, 6, 32, 32, 6];
        assert_eq!(chunks_per_layer(&counts, 70), Some(3));
        assert_eq!(chunks_per_layer(&counts, 60), None);
        assert_eq!(chunks_per_layer(&[], 1), None);
    }

    /// **A section's path is its debug name's, without the store prefix, the
    /// digest or the range.**
    #[test]
    fn a_sections_path_is_its_debug_names() {
        assert_eq!(
            section_path("shared/files/candle/docs/x.md@abc#1-6"),
            "candle/docs/x.md"
        );
        assert_eq!(section_path("candle/Cargo.toml#0"), "candle/Cargo.toml");
    }
}
