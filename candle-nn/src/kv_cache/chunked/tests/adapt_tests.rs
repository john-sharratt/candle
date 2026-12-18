//! Tests for the reading adapter's V transform (`adapt_sealed_values`,
//! `docs/kv_reading_adapter.md` §3.3, §9 step 4).
//!
//! A sealed sequence is quantized as the corpus stores it — V in the
//! selection's formats under its own palette maps, K at Q8_0 so every band
//! decodes through the convert — then adapted, and both are read back in
//! logical dim order (`read_sealed_values`). CUDA-only; they skip on a
//! machine without a device.

#![cfg(feature = "cuda")]

use candle::quantized::pinned_staging::PinnedBuf;

use super::compress_tests::{
    cuda_backing_with_policy, cuda_device_or_skip, cuda_stream, seed_f16_sealed, HEAD_DIM,
    N_KV_HEAD,
};
use crate::kv_cache::chunked::{ChunkedKvBacking, CompressionPolicy};
use crate::kv_cache::{
    adapt_sealed_values, quantize_sealed_in_place, LayerAdapter, QuantFormat, SealedSequence,
};

/// The adapter used throughout, at rank 2: A reads logical dims 0 and 1, and
/// B adds half of each into dims 2 and 3 — `v'[2] = v[2] + v[0]/2`,
/// `v'[3] = v[3] + v[1]/2`, every other dim unchanged. Head 1's B is doubled,
/// so a head read with the other's adapter shows.
fn adapter_weights() -> Vec<f32> {
    let (rank, d) = (2, HEAD_DIM);
    let mut out = Vec::new();
    for h in 0..N_KV_HEAD {
        let gain = 0.5 * (h + 1) as f32;
        let mut a = vec![0.0f32; rank * d];
        a[0] = 1.0; // A[0][0]
        a[d + 1] = 1.0; // A[1][1]
        let mut b = vec![0.0f32; d * rank];
        b[2 * rank] = gain; // B[2][0]
        b[3 * rank + 1] = gain; // B[3][1]
        out.extend(a);
        out.extend(b);
    }
    out
}

/// `values` (`[head][token][dim]`) through [`adapter_weights`].
fn expected(values: &[f32], tokens: usize) -> Vec<f32> {
    let mut out = values.to_vec();
    for h in 0..N_KV_HEAD {
        let gain = 0.5 * (h + 1) as f32;
        for t in 0..tokens {
            let row = (h * tokens + t) * HEAD_DIM;
            out[row + 2] += gain * values[row];
            out[row + 3] += gain * values[row + 1];
        }
    }
    out
}

/// A 64-token sequence stored quantized, on `backing`.
fn stored(backing: &ChunkedKvBacking, policy: &CompressionPolicy) -> SealedSequence {
    let device = backing.device().clone();
    let src = seed_f16_sealed(backing, &device, 64, 1);
    let mut pinned: Option<PinnedBuf> = None;
    let copy_stream = cuda_stream(&device);
    quantize_sealed_in_place(backing, &[&src], policy, &device, &copy_stream, &mut pinned)
        .expect("quantize the stored sequence")
        .remove(0)
}

fn policy() -> CompressionPolicy {
    CompressionPolicy::new(0).with_override_k_quant(Some(QuantFormat::Q8_0))
}

/// **An adapted chunk reads as `(I + B·A)·v` of the stored one**, head by
/// head and dim by dim in logical order, whatever palette maps the stored
/// chunk's V is held under — to within one Q8_0 step of the larger value.
#[test]
fn adapted_values_are_the_transform_of_the_stored() {
    let Some((device, _gpu)) = cuda_device_or_skip() else {
        return;
    };
    let policy = policy();
    let backing = cuda_backing_with_policy(&device, &policy);
    let stored = stored(&backing, &policy);
    let adapter = LayerAdapter::new(2, N_KV_HEAD, HEAD_DIM, adapter_weights(), &device).unwrap();

    let adapted = adapt_sealed_values(&backing, &stored, &adapter).expect("adapt");
    let before = backing.read_sealed_values(&stored).unwrap();
    let after = backing.read_sealed_values(&adapted).unwrap();
    assert_eq!(after.len(), before.len());
    for (b, a) in before.iter().zip(&after) {
        assert_eq!(a.tokens, b.tokens);
        let want = expected(&b.values, b.tokens);
        for (i, (&got, &w)) in a.values.iter().zip(&want).enumerate() {
            // Re-encoding rounds to half a Q8_0 step of the block, at most
            // max|v'| / 254; the adapted values reach ~16, so 0.1 bounds it,
            // and a mis-placed dim — an error of half a value or more — does
            // not fit under it past the first tokens.
            assert!(
                (got - w).abs() <= 0.1,
                "value {i}: {got} read, {w} expected (stored {})",
                b.values[i]
            );
        }
    }
}

/// **The stored chunks are read and never written**: their V reads the same
/// after the adapter as before it, bit for bit.
#[test]
fn the_stored_chunks_are_untouched() {
    let Some((device, _gpu)) = cuda_device_or_skip() else {
        return;
    };
    let policy = policy();
    let backing = cuda_backing_with_policy(&device, &policy);
    let stored = stored(&backing, &policy);
    let before = backing.read_sealed_values(&stored).unwrap();
    let adapter = LayerAdapter::new(2, N_KV_HEAD, HEAD_DIM, adapter_weights(), &device).unwrap();
    let _adapted = adapt_sealed_values(&backing, &stored, &adapter).expect("adapt");
    let again = backing.read_sealed_values(&stored).unwrap();
    assert_eq!(again, before);
}

/// **K is shared, V is the adapted copy's own**: every K band names the
/// stored chunk's slot, every V band a slot of its own; formats, maps,
/// scales and windows are the stored chunk's.
#[test]
fn k_is_shared_and_v_is_owned() {
    let Some((device, _gpu)) = cuda_device_or_skip() else {
        return;
    };
    let policy = policy();
    let backing = cuda_backing_with_policy(&device, &policy);
    let stored = stored(&backing, &policy);
    let adapter = LayerAdapter::new(2, N_KV_HEAD, HEAD_DIM, adapter_weights(), &device).unwrap();
    let adapted = adapt_sealed_values(&backing, &stored, &adapter).expect("adapt");
    assert_eq!(adapted.token_count, stored.token_count);
    for (s, a) in stored.chunks.iter().zip(&adapted.chunks) {
        assert_eq!((a.offset, a.token_count), (s.offset, s.token_count));
        assert_eq!(a.k_fmt, s.k_fmt);
        assert_eq!(a.v_fmt, s.v_fmt);
        assert_eq!(a.v_pal, s.v_pal);
        assert_eq!(a.v_scale, s.v_scale);
        for h in 0..N_KV_HEAD {
            for p in 0..4 {
                let (sk, ak) = (s.gids.k_gid_pal(h, p), a.gids.k_gid_pal(h, p));
                assert_eq!(
                    (ak.arena_idx(), ak.chunk_idx()),
                    (sk.arena_idx(), sk.chunk_idx())
                );
                let (sv, av) = (s.gids.v_gid_pal(h, p), a.gids.v_gid_pal(h, p));
                assert_ne!(
                    (av.arena_idx(), av.chunk_idx()),
                    (sv.arena_idx(), sv.chunk_idx())
                );
            }
        }
    }
}

/// **An adapter of another layer's shape is refused**, before anything is
/// claimed.
#[test]
fn an_adapter_of_another_shape_is_refused() {
    let Some((device, _gpu)) = cuda_device_or_skip() else {
        return;
    };
    let policy = policy();
    let backing = cuda_backing_with_policy(&device, &policy);
    let stored = stored(&backing, &policy);
    let wide = LayerAdapter::new(2, N_KV_HEAD, 256, vec![0.0; 2 * 2 * 2 * 256], &device).unwrap();
    assert!(adapt_sealed_values(&backing, &stored, &wide).is_err());
}

/// **A rank the kernel does not apply, or weights of the wrong length, are
/// refused** when the adapter is made.
#[test]
fn an_adapter_is_checked_when_made() {
    let cpu = candle::Device::Cpu;
    assert!(LayerAdapter::new(0, 2, 128, Vec::new(), &cpu).is_err());
    assert!(LayerAdapter::new(65, 2, 128, vec![0.0; 2 * 2 * 65 * 128], &cpu).is_err());
    assert!(LayerAdapter::new(2, 2, 128, vec![0.0; 7], &cpu).is_err());
    assert!(LayerAdapter::new(2, 2, 128, vec![0.0; 2 * 2 * 2 * 128], &cpu).is_ok());
}
