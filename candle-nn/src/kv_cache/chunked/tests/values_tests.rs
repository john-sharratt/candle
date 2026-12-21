//! Tests for reading a sealed sequence's K and V back in logical dim order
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
use crate::kv_cache::{
    quantize_sealed_in_place, ChunkWrite, KvSide, QuantFormat, SealedChunk, SealedSequence,
};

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
        .read_sealed_values(&mixed, KvSide::V)
        .expect("read the mixed chunk's V");
    assert_eq!(
        got,
        backing.read_sealed_values(&quantized, KvSide::V).unwrap()
    );
    // And its K reads as the float chunk its K bands came from: K is read
    // from K's gids, formats and palette maps, never V's.
    let k = backing
        .read_sealed_values(&mixed, KvSide::K)
        .expect("read the mixed chunk's K");
    assert_eq!(k, backing.read_sealed_values(&float, KvSide::K).unwrap());
    assert_ne!(k, got, "the two sides are different bands");
}

/// **A float copy reads what was written over it, and its source as it
/// was**: one chunk's K written over the copy of a quantized sequence reads
/// back exactly (quarters, exact in F16), its V and the other chunks as the
/// source's; and a write onto a chunk whose bands are all float lands in a
/// copy of its own, the source's bands as they were.
#[test]
fn a_float_copy_reads_what_was_written_over_it() {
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
    let source_k = backing.read_sealed_values(&quantized, KvSide::K).unwrap();
    let source_v = backing.read_sealed_values(&quantized, KvSide::V).unwrap();
    let n = N_KV_HEAD * 32 * HEAD_DIM;
    let written: Vec<f32> = (0..n).map(|i| (i % 64) as f32 * 0.25 - 8.0).collect();
    let (copy, refused) = backing
        .float_copy_with(
            &quantized,
            &[ChunkWrite {
                chunk: 1,
                side: KvSide::K,
                values: written.clone(),
            }],
        )
        .expect("the copy");
    assert_eq!(refused, 0);
    let k = backing.read_sealed_values(&copy, KvSide::K).unwrap();
    assert_eq!(k[1].values, written);
    assert_eq!(k[0], source_k[0]);
    assert_eq!(
        backing.read_sealed_values(&copy, KvSide::V).unwrap(),
        source_v
    );
    assert_eq!(
        backing.read_sealed_values(&quantized, KvSide::K).unwrap(),
        source_k,
        "the source is untouched"
    );

    let float_k = backing.read_sealed_values(&float, KvSide::K).unwrap();
    let float_v = backing.read_sealed_values(&float, KvSide::V).unwrap();
    let (copy, refused) = backing
        .float_copy_with(
            &float,
            &[ChunkWrite {
                chunk: 0,
                side: KvSide::K,
                values: written.clone(),
            }],
        )
        .expect("the float copy");
    assert_eq!(refused, 0);
    assert!(
        !copy.chunks[0].gids.is_same_alloc(&float.chunks[0].gids),
        "the written chunk has bands of its own"
    );
    assert_eq!(
        backing.read_sealed_values(&copy, KvSide::K).unwrap()[0].values,
        written
    );
    assert_eq!(
        backing.read_sealed_values(&copy, KvSide::V).unwrap(),
        float_v
    );
    assert_eq!(
        backing.read_sealed_values(&float, KvSide::K).unwrap(),
        float_k,
        "the source is untouched"
    );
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
    let full = backing
        .read_sealed_values(&quantized, KvSide::V)
        .unwrap()
        .remove(0);

    let (offset, tokens) = (5usize, 3usize);
    let mut windowed = quantized.clone();
    windowed.chunks[0].offset = offset as u16;
    windowed.chunks[0].token_count = tokens as u16;
    windowed.token_count = tokens;
    let got = backing
        .read_sealed_values(&windowed, KvSide::V)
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
