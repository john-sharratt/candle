//! What a draft walk hands each step about where its rows are, against a
//! session with a hole in one sequence's position space.
//!
//! The step is a recorder: it writes nothing and proposes token 0, so the walk
//! runs its own machinery — the pre-ensure, the per-step headers, the cache
//! advance, the rollback and the readback — around a step that only notes the
//! places it was given.

use std::cell::RefCell;

use candle::{DType, Device, Result, Tensor};
use candle_nn::kv_cache::SealedSequence;

use super::batched_inference::{BatchedConfig, BatchedInferenceSession, KvLayers};
use super::draft_walk::draft_walk;

const LAYERS: usize = 2;
const VOCAB: usize = 8;

/// A sealed piece of `tokens` tokens, recorded off a slot of its own on every
/// layer.
fn piece(s: &mut BatchedInferenceSession, tokens: usize) -> Result<Vec<SealedSequence>> {
    let src = s.create_sequence()?;
    s.ensure_capacity(&[src], tokens)?;
    for b in s.backings() {
        b.set_len(src, tokens);
    }
    s.advance_sequence(src, tokens)?;
    s.snapshot_sequence_per_layer(src)
}

/// **Each step reads at the position and writes at the offset.** One sequence
/// holds 40 tokens behind a 100-position hole and then 7 more; the other holds
/// 47 with none. A three-deep walk hands the step offsets 47, 48, 49 for both,
/// and positions 147, 148, 149 for the first — the place its index cache's live
/// tail opens past the hole — and 47, 48, 49 for the second. Handed the offset
/// as its position, the first sequence's query landed in the hole, where it has
/// no block of its own.
#[test]
fn a_walk_hands_each_step_the_rows_offsets_and_positions() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        return Ok(());
    };
    let mut s = BatchedInferenceSession::new(
        KvLayers::stream_only(LAYERS),
        2,
        16,
        &device,
        BatchedConfig::default()
            .with_initial_seq_len(64)
            .with_dtype(DType::F32),
    )?;
    let (a, b) = (piece(&mut s, 40)?, piece(&mut s, 7)?);
    let holed = s.create_sequence()?;
    s.inject_sealed_at_tail(holed, &a)?;
    s.push_sequence_position_gap(holed, 100)?;
    s.inject_sealed_at_tail(holed, &b)?;
    let c = piece(&mut s, 47)?;
    let whole = s.create_sequence()?;
    s.inject_sealed_at_tail(whole, &c)?;
    assert_eq!(s.sequence_offset(holed), Some(47));
    assert_eq!(s.sequence_position(holed), Some(147));
    assert_eq!(s.sequence_position(whole), Some(47));

    let seqs = [holed, whole];
    let seeds = Tensor::zeros((2, 4), DType::F32, &device)?;
    let seen: RefCell<Vec<(Vec<usize>, Vec<usize>)>> = RefCell::new(Vec::new());
    let mut step = |_ids: &Tensor,
                    h: &Tensor,
                    _caches: &mut [&mut candle_nn::kv_cache::KvCache],
                    at: &[usize],
                    positions: &[usize],
                    _headers: (&candle::quantized::pinned_staging::GpuBuf, u64),
                    _generation: &candle::quantized::pinned_staging::Generation|
     -> Result<(Tensor, Tensor)> {
        seen.borrow_mut().push((at.to_vec(), positions.to_vec()));
        Ok((
            h.clone(),
            Tensor::zeros((at.len(), VOCAB), DType::F32, h.device())?,
        ))
    };
    let picks = draft_walk(&mut s, &seqs, LAYERS - 1, &[0, 0], &seeds, 3, &mut step)?;

    assert_eq!(picks, vec![vec![0, 0, 0], vec![0, 0, 0]]);
    assert_eq!(
        seen.into_inner(),
        vec![
            (vec![47, 47], vec![147, 47]),
            (vec![48, 48], vec![148, 48]),
            (vec![49, 49], vec![149, 49]),
        ]
    );
    // The walk leaves the head's layer where it found it.
    assert_eq!(s.sequence_offset(holed), Some(47));
    assert_eq!(s.sequence_position(holed), Some(147));
    Ok(())
}
