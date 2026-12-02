//! Signature layer parts through the gap (`docs/kv_quantize_in_the_gap.md`
//! §3.3, `docs/provenance_selection_v2.md` §9.1a): Q lives inside the R16 K
//! band, so the gap captures each signed-layer job's parts before its convert
//! replaces the band, and the catch-up hands each chunk its parts. Read after
//! the gap, a converted block's parts must be exactly the parts the capture
//! read from its Q before it — and a layer the capture does not sign carries
//! none.

use std::sync::Arc;

use candle::{DType, Device};
use half::f16;

use super::super::compression_policy::CompressionPolicy;
use super::super::sig_capture::SigCapture;
use super::super::types::ProvSource;
use super::super::ChunkedKvBacking;
use super::codes::CodeTables;
use super::install::catch_up;
use super::install_tests::take_jobs;
use super::launch::{GapDevice, GapGroup};
use super::launch_tests::{
    backing, cuda, lease_for, stack, write_turn, ARENA_CAPACITY, HEAD_DIM, LAYERS, N_KV_HEAD,
};
use crate::kv_cache::arena_table::N_PALETTE;
use crate::kv_cache::{KvFormat, QuantFormat};

/// A layer whose native K is R16 — F16 with the Q capture beside it — as a
/// quantizing model's is.
fn r16_backing(device: &Device, policy: &CompressionPolicy) -> ChunkedKvBacking {
    let b = ChunkedKvBacking::new_with_format(
        4,
        N_KV_HEAD,
        HEAD_DIM,
        KvFormat::Quantized(QuantFormat::R16),
        KvFormat::Float(DType::F16),
        device,
        ARENA_CAPACITY,
    )
    .expect("backing");
    b.keep_reserves(Some(policy)).expect("reserves");
    b
}

/// A capture signing `table_of`'s layers over `HEAD_DIM` dims: each table a
/// rotation of the identity, so the tables differ; 16 rotary pairs and 32
/// singles, the 128-dim head's share of the 256-dim layout.
fn capture(table_of: Vec<Option<u8>>) -> SigCapture {
    let tables = table_of.iter().flatten().count();
    SigCapture {
        places: (0..tables)
            .flat_map(|t| (0..HEAD_DIM).map(move |d| ((d + 3 * t) % HEAD_DIM) as u16))
            .collect(),
        table_of,
        n_kv_head: N_KV_HEAD,
        head_dim: HEAD_DIM,
        pairs: 16,
        singles: 32,
        tau_q: 6,
    }
}

/// Write a Q into every R16 block of `layer`'s `slot`: a band's Q for dim
/// `d` is the 32 tokens' f16 at `base + d · 128 + 64`. The values hash
/// `seed`, the block, the band and the token, so no two layers, blocks or
/// bands share one.
fn write_q(layer: &ChunkedKvBacking, cuda: &candle::CudaDevice, slot: usize, seed: u64) {
    use candle::cuda_backend::cudarc::driver::result::memcpy_htod_async;

    let sub = HEAD_DIM / N_PALETTE;
    let stream = cuda.cuda_stream();
    for (block, source) in layer.provenance_sources(slot, None).unwrap() {
        let ProvSource::Q(ptrs) = source else {
            continue;
        };
        for (band, &base) in ptrs.iter().enumerate() {
            for d in 0..sub {
                let row: Vec<f16> = (0..32u64)
                    .map(|t| {
                        let mut x = seed
                            .wrapping_mul(1_000_003)
                            .wrapping_add((block * 64 + band) as u64 * 7_919)
                            .wrapping_add(d as u64 * 131 + t);
                        x ^= x >> 13;
                        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        x ^= x >> 29;
                        f16::from_f32(((x % 129) as f32 - 64.0) / 8.0)
                    })
                    .collect();
                let at = (base + d as i64 * 128 + 64) as u64;
                // SAFETY: `at` is dim `d`'s Q row of a live R16 block of this
                // backing, 64 bytes; `row` outlives the copy, which the
                // synchronise below waits for.
                unsafe { memcpy_htod_async(at, &row, stream.cu_stream()) }.unwrap();
                stream.synchronize().unwrap();
            }
        }
    }
}

/// Each block's parts on `layer`, as the seal reads them now: the capture
/// over a block's Q, or the parts it carries.
fn parts_now(
    layer: &ChunkedKvBacking,
    cap: &SigCapture,
    l: usize,
    slot: usize,
) -> Vec<(usize, bool, Vec<u8>)> {
    layer
        .provenance_sources(slot, None)
        .unwrap()
        .into_iter()
        .filter_map(|(block, source)| match source {
            ProvSource::Q(ptrs) => {
                let table = cap.table(l)?;
                let parts = layer.run_prov_sig_layer(cap, &ptrs, &[table]).unwrap();
                assert_eq!(parts.len(), SigCapture::block_bytes());
                Some((block, false, parts))
            }
            ProvSource::Signed(parts) => Some((block, true, parts.to_vec())),
        })
        .collect()
}

/// Gap every block of `layers` under `cap`.
fn gap_all(
    layers: &[ChunkedKvBacking],
    cuda: &candle::CudaDevice,
    policy: &CompressionPolicy,
    cap: Option<Arc<SigCapture>>,
    slot: usize,
) {
    let jobs = take_jobs(layers, slot);
    let n = jobs.len();
    let refs: Vec<&ChunkedKvBacking> = layers.iter().collect();
    let groups = [GapGroup { policy, jobs: 0..n }];
    let mut lease = lease_for(&layers[0], policy, |_| n * N_KV_HEAD * 2 * N_PALETTE);
    let codes = CodeTables::new(layers[0].elems_per_chunk()).unwrap();
    let mut gap = GapDevice::new(cuda, N_KV_HEAD, HEAD_DIM, n, cap).unwrap();
    gap.launch(&refs, &jobs, &groups, &stack(&lease), 1)
        .unwrap();
    gap.wait().unwrap();
    gap.order_compute_after().unwrap();
    let finished = gap.finished().expect("complete");
    let done = catch_up(&finished, jobs, &groups, &refs, &mut lease, &codes).unwrap();
    assert_eq!((done.installed, done.stale), (n, 0));
}

#[test]
fn a_converted_block_carries_the_parts_its_q_had() {
    let policy = CompressionPolicy::new(5);
    let Some((device, cuda, _gpu)) = cuda() else {
        return;
    };
    let mut layers = vec![r16_backing(&device, &policy)];
    for l in 1..LAYERS {
        let next = layers[0].new_layer(l, 4, ARENA_CAPACITY);
        layers.push(next);
    }
    let slots: Vec<usize> = layers
        .iter()
        .enumerate()
        .map(|(l, b)| write_turn(b, &device, (l as u32 + 1) * 1000))
        .collect();
    let slot = slots[0];
    assert!(slots.iter().all(|&s| s == slot));
    for (l, layer) in layers.iter().enumerate() {
        write_q(layer, &cuda, slot, l as u64 + 1);
    }
    // Layers 0 and 2 signed, with different tables; layer 1 not.
    let cap = capture(vec![Some(0), None, Some(1)]);

    let before: Vec<_> = (0..LAYERS)
        .map(|l| parts_now(&layers[l], &cap, l, slot))
        .collect();
    assert_eq!(before[0].len(), 3, "every block reads its Q");
    assert_eq!(before[2].len(), 3, "every block reads its Q");
    assert!(
        before[1].is_empty(),
        "an unsigned layer has no parts to read"
    );
    assert_ne!(before[0][0].2[80..88], [0u8; 8], "a real Q has an RMS");
    assert_ne!(before[0][0].2, before[2][0].2, "the tables differ");

    gap_all(&layers, &cuda, &policy, Some(Arc::new(cap.clone())), slot);

    for l in [0, 2] {
        let after = parts_now(&layers[l], &cap, l, slot);
        assert_eq!(after.len(), 3, "layer {l}: every block still has its parts");
        for ((block, signed, parts), (want_block, _, want)) in after.iter().zip(&before[l]) {
            assert_eq!(block, want_block);
            assert!(
                signed,
                "layer {l} block {block}: converted, so its own parts"
            );
            assert_eq!(parts, want, "layer {l} block {block}: the parts its Q had");
        }
    }
    assert!(
        parts_now(&layers[1], &cap, 1, slot).is_empty(),
        "the gap took no parts on the unsigned layer"
    );
}

#[test]
fn a_block_with_no_q_carries_no_parts() {
    // F16 natives have no Q band: the gap captures nothing, and the seal
    // finds nothing for the converted blocks.
    let policy = CompressionPolicy::new(5);
    let Some((device, cuda, _gpu)) = cuda() else {
        return;
    };
    let layers = vec![backing(&device, &policy)];
    let slot = write_turn(&layers[0], &device, 1000);
    let cap = capture(vec![Some(0)]);
    assert!(parts_now(&layers[0], &cap, 0, slot).is_empty());
    gap_all(&layers, &cuda, &policy, Some(Arc::new(cap.clone())), slot);
    assert!(parts_now(&layers[0], &cap, 0, slot).is_empty());
}
