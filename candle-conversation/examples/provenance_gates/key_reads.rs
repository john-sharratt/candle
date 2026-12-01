//! A section's stored keys at the read layers, from the log, on the host.
//!
//! A section stream's chunk records are laid `chunk_index = layer ×
//! chunks_per_layer + chunk`, one record a KV layer's 32-token chunk holding
//! every head's bands. Its chunks per layer are the records it takes to cover
//! the section's tokens; its layer count is its records over that — the
//! capture layers, then the MTP draft head's ([`DRAFT_LAYERS`]). The read
//! groups ([`qk_score::GROUPS`]) are the stack's top two capture layers, so
//! their records are one run of indices just below the draft head's — read in
//! one ranged, stripe-coalesced pass (`read_stream_chunks_batched`), never
//! mapped, then decoded for every format the arenas store
//! (`decode_cold_keys`).

use std::collections::HashSet;
use std::ops::Range;

use anyhow::Context;
use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::streams::{StreamDecl, StreamId};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::decode_wide_sigs;
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::{decode_cold_keys, ColdChunk};

use crate::battery_common::section_path;
use crate::qk_score::{GROUPS, HEAD_DIM, N_KV_HEAD};

/// One section of a file, as the log holds it.
#[derive(Debug, Clone)]
pub struct SectionStream {
    pub path: String,
    pub stream: StreamId,
    /// Its tokens: one signature each.
    pub tokens: usize,
}

/// The sections of `paths` that hold signatures.
pub fn section_streams(sub: &Substrate, paths: &HashSet<String>) -> Vec<SectionStream> {
    let mut out = Vec::new();
    for (sid, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        let path = section_path(&d.debug_name);
        if !paths.contains(path) {
            continue;
        }
        let Some(tokens) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| decode_wide_sigs(&b))
            .map(|s| s.len())
        else {
            continue;
        };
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

/// A section stream's chunks per layer and layer count, as its records lay
/// them out.
pub fn layout(sub: &Substrate, s: &SectionStream) -> anyhow::Result<(usize, usize)> {
    let stream = sub
        .stream_of(s.stream)
        .with_context(|| format!("{}: no stream", s.path))?;
    let counts: Vec<u64> = stream.chunks.values().map(|l| l.token_count).collect();
    let cpl = chunks_per_layer(&counts, s.tokens)
        .with_context(|| format!("{}: chunks never cover its {} tokens", s.path, s.tokens))?;
    Ok((cpl, counts.len() / cpl))
}

/// KV layers a stream holds past its capture layers: the MTP draft head's,
/// last. Its keys describe the head's speculative continuation, not the
/// content, and no signature group is folded from it
/// (`Scheduler::gather_wide_sigs`).
pub const DRAFT_LAYERS: usize = 1;

/// The read groups' keys of one section, `[group][head][token][dim]`, and
/// its token count — the stream's top two capture layers, below the draft
/// head's. `qk-self` measures the pairing: each group's own section ranks
/// first by attention at exactly these layers and at chance at every other.
pub fn read_keys(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    s: &SectionStream,
    buf: &mut Vec<u8>,
) -> anyhow::Result<(Vec<f32>, usize)> {
    let (_, layers) = layout(sub, s)?;
    anyhow::ensure!(
        layers >= GROUPS.len() + DRAFT_LAYERS,
        "{}: {layers} layers",
        s.path
    );
    let top = layers - DRAFT_LAYERS;
    read_layer_keys(sp, sub, s, top - GROUPS.len()..top, buf)
}

/// One section's keys at KV layers `layers`, `[layer][head][token][dim]`,
/// and its token count — the tokens the records hold, which is the section's
/// own count when the stream is whole.
pub fn read_layer_keys(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    s: &SectionStream,
    layers: Range<usize>,
    buf: &mut Vec<u8>,
) -> anyhow::Result<(Vec<f32>, usize)> {
    let stream = sub
        .stream_of(s.stream)
        .with_context(|| format!("{}: no stream", s.path))?;
    let counts: Vec<u64> = stream.chunks.values().map(|l| l.token_count).collect();
    let (cpl, total) = layout(sub, s)?;
    anyhow::ensure!(
        counts.len() == cpl * total && layers.end <= total,
        "{}: {} records are not {total} whole layers of {cpl}, or hold no layer {}",
        s.path,
        counts.len(),
        layers.end - 1
    );
    let n_layers = layers.len();
    let first = layers.start * cpl;
    let read =
        sp.read_stream_chunks_batched(sub, s.stream, first as u64..(layers.end * cpl) as u64, buf)?;
    anyhow::ensure!(
        read.len() == n_layers * cpl,
        "{}: read {} of {} records",
        s.path,
        read.len(),
        n_layers * cpl
    );
    let mut out = vec![0f32; n_layers * N_KV_HEAD * s.tokens * HEAD_DIM];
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
    Ok((out, s.tokens))
}

/// A record as the K decoder reads it.
fn cold_view(p: &ChunkPayload, token_count: u64) -> ColdChunk<'_> {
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
}
