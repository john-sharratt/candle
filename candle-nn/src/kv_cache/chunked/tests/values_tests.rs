//! Tests for reading a sealed sequence's V back in logical dim order
//! (`ChunkedKvBacking::read_sealed_values`, `docs/kv_reading_adapter.md` §5).
//!
//! The production policy stores a chunk's K and V in formats chosen apart, so
//! a chunk can hold float K bands beside quantized V bands. Such a chunk is
//! built here from a float sequence's K and a quantized sequence's V, and its
//! V must read as the quantized sequence's does. CUDA-only; they skip on a
//! machine without a device.

#![cfg(feature = "cuda")]

use candle::quantized::pinned_staging::PinnedBuf;

use super::compress_tests::{
    cuda_backing_with_policy, cuda_device_or_skip, cuda_stream, seed_f16_sealed, HEAD_DIM,
    N_KV_HEAD,
};
use crate::kv_cache::arena_table::N_PALETTE;
use crate::kv_cache::chunked::head_gids::HeadGids;
use crate::kv_cache::chunked::CompressionPolicy;
use crate::kv_cache::{quantize_sealed_in_place, QuantFormat, SealedChunk, SealedSequence};

/// `float`'s K bands with `quantized`'s V bands, chunk by chunk.
fn mixed(float: &SealedSequence, quantized: &SealedSequence) -> SealedSequence {
    let chunks = float
        .chunks
        .iter()
        .zip(&quantized.chunks)
        .map(|(f, q)| {
            let mut gids = Vec::with_capacity(q.gids.as_slice().len());
            for h in 0..N_KV_HEAD {
                for p in 0..N_PALETTE {
                    gids.push(f.gids.k_gid_pal(h, p).clone());
                    gids.push(q.gids.v_gid_pal(h, p).clone());
                }
            }
            SealedChunk {
                gids: HeadGids::from_vec(gids),
                k_pal: f.k_pal.clone(),
                k_scale: f.k_scale.clone(),
                k_fmt: f.k_fmt.clone(),
                ..q.clone()
            }
        })
        .collect();
    SealedSequence {
        chunks,
        ..quantized.clone()
    }
}

/// **A chunk of float K and quantized V reads its V** — through the convert,
/// exactly as the chunk its V bands came from reads.
#[test]
fn float_k_beside_quantized_v_reads_its_v() {
    let Some((device, _gpu)) = cuda_device_or_skip() else {
        return;
    };
    let policy = CompressionPolicy::new(0).with_override_k_quant(Some(QuantFormat::Q8_0));
    let backing = cuda_backing_with_policy(&device, &policy);
    let float = seed_f16_sealed(&backing, &device, 64, 1);
    let mut pinned: Option<PinnedBuf> = None;
    let copy_stream = cuda_stream(&device);
    let quantized = quantize_sealed_in_place(
        &backing,
        &[&float],
        &policy,
        &device,
        &copy_stream,
        &mut pinned,
    )
    .expect("quantize")
    .remove(0);

    let mixed = mixed(&float, &quantized);
    let got = backing
        .read_sealed_values(&mixed)
        .expect("read the mixed chunk's V");
    assert_eq!(got, backing.read_sealed_values(&quantized).unwrap());
}

/// **A quantized chunk holding a window of tokens reads that window** — the
/// rows the same chunk reads in full at those slots, head by head.
#[test]
fn a_quantized_window_reads_its_rows() {
    let Some((device, _gpu)) = cuda_device_or_skip() else {
        return;
    };
    let policy = CompressionPolicy::new(0).with_override_k_quant(Some(QuantFormat::Q8_0));
    let backing = cuda_backing_with_policy(&device, &policy);
    let float = seed_f16_sealed(&backing, &device, 32, 1);
    let mut pinned: Option<PinnedBuf> = None;
    let copy_stream = cuda_stream(&device);
    let quantized = quantize_sealed_in_place(
        &backing,
        &[&float],
        &policy,
        &device,
        &copy_stream,
        &mut pinned,
    )
    .expect("quantize")
    .remove(0);
    let full = backing.read_sealed_values(&quantized).unwrap().remove(0);

    let (offset, tokens) = (5usize, 3usize);
    let mut windowed = quantized.clone();
    windowed.chunks[0].offset = offset as u16;
    windowed.chunks[0].token_count = tokens as u16;
    windowed.token_count = tokens;
    let got = backing
        .read_sealed_values(&windowed)
        .expect("read the window")
        .remove(0);

    let mut want = Vec::new();
    for h in 0..N_KV_HEAD {
        let head = &full.values[h * 32 * HEAD_DIM..(h + 1) * 32 * HEAD_DIM];
        want.extend_from_slice(&head[offset * HEAD_DIM..(offset + tokens) * HEAD_DIM]);
    }
    assert_eq!(got.tokens, tokens);
    assert_eq!(got.values, want);
}
