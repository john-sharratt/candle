//! Tests for sealing: signature runs with a reasoning span removed, seal ranges,
//! and captured signature parts assembling into the records the CPU signs.
//!
//! A signature run is checked by identity rather than by length, so a filter that
//! drops the wrong tokens cannot pass. A seal range clamps to the shorter of the
//! slot and the snapshot, and it is `None` when empty rather than a zero-width
//! range. An ephemeral seal skips the state export by design, so only a requested
//! snapshot can count as missing. The records assembled from a scope's captured
//! parts are compared with the CPU's records of the same Q, byte for byte.

use super::*;

// •••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••
// Scheduler unit tests
// •••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••
//
// The `DummyModel` is a minimal `ManagedBatchedModel` that returns dummy CPU
// tensors so no GPU is needed. `BatchedInferenceSession` is constructed on
// `Device::Cpu` with tiny arena dimensions so these tests run without CUDA.

#[cfg(test)]
pub(super) mod tests {
    // Expected token totals are written as the sum of the per-item terms they
    // came from, including the zero ones, so the arithmetic under test is
    // visible in the assertion.
    #![allow(clippy::identity_op)]

    use super::*;

    /// A signature run with the reasoning span cut out of it.
    ///
    /// The run is 1:1 with the turn's grid, so the assertion is identity-based:
    /// each sig is tagged with its own grid index, and the survivors must be
    /// exactly the non-reasoning indices, in order. A length check alone would
    /// pass on a filter that removed the wrong tokens.
    #[test]
    fn sigs_without_span_drops_exactly_the_reasoning_tokens() {
        let run = |n: usize| -> Vec<usize> { (0..n).collect() };

        // Reasoning at grid [3, 6) of a 10-token turn.
        assert_eq!(sigs_without_span(run(10), 3..6), vec![0, 1, 2, 6, 7, 8, 9]);
        // Abutting the start, and running to the end.
        assert_eq!(sigs_without_span(run(5), 0..2), vec![2, 3, 4]);
        assert_eq!(sigs_without_span(run(5), 2..5), vec![0, 1]);
        // An empty span is a no-op, not an off-by-one.
        assert_eq!(sigs_without_span(run(4), 2..2), vec![0, 1, 2, 3]);
    }

    /// A span past the end of the run leaves it untouched.
    ///
    /// Not hypothetical: the last generated token is never forwarded, so a turn
    /// whose final token is `</think>` has a layout span one wider than the
    /// signature run the seal gathered. Clamping rather than truncating is what
    /// keeps that from silently eating the answer.
    #[test]
    fn sigs_without_span_clamps_a_span_past_the_run() {
        let run: Vec<usize> = (0..3).collect();
        assert_eq!(sigs_without_span(run.clone(), 5..9).len(), 3);
        // Overlapping the end: only the in-range part goes.
        assert_eq!(sigs_without_span(run, 2..9).len(), 2);
    }

    /// A seal is the tail of its slot: it runs from its start to the slot's
    /// last block.
    #[test]
    fn a_seal_takes_everything_from_its_start() {
        assert_eq!(resolve_seal_range(4, 10, 10), Some((4, 10)));
        assert_eq!(resolve_seal_range(0, 10, 10), Some((0, 10)));
    }

    /// The snapshot is taken a moment before the range resolves, so it can be
    /// the shorter of the two. The end clamps to it — indexing
    /// `snapshot.chunks[from..to]` past its end would panic the seal.
    #[test]
    fn the_range_clamps_to_the_shorter_of_slot_and_snapshot() {
        // Snapshot shorter than the slot.
        assert_eq!(resolve_seal_range(0, 10, 6), Some((0, 6)));
        // Slot shorter than the snapshot.
        assert_eq!(resolve_seal_range(0, 6, 10), Some((0, 6)));
    }

    /// An empty range is `None`, never `Some((n, n))` — the caller warns and
    /// skips on it, and a zero-width range that reached the gather would seal a
    /// turn with no K/V and an empty gallery window.
    #[test]
    fn an_empty_range_is_none_not_a_zero_width_range() {
        // Start at or past the end.
        assert_eq!(resolve_seal_range(10, 10, 10), None);
        assert_eq!(resolve_seal_range(11, 10, 10), None);
        // An empty slot has nothing to seal.
        assert_eq!(resolve_seal_range(0, 0, 0), None);
    }

    #[test]
    fn carve_ms_redistributes_and_bounds() {
        // Carves in priority order, draining each bucket before the next.
        let (mut a, mut b) = (100u64, 50u64);
        let taken = carve_ms(120, &mut [&mut a, &mut b]);
        assert_eq!((taken, a, b), (120, 0, 30)); // 100 from a, 20 from b

        // Bounded by what the buckets hold — never carves more than available, so a
        // segment can't push the stack past the window.
        let (mut a, mut b) = (10u64, 5u64);
        let taken = carve_ms(1000, &mut [&mut a, &mut b]);
        assert_eq!((taken, a, b), (15, 0, 0));

        // Sum preservation: carved segment + remaining buckets == original total,
        // for any request. This is the invariant the phase decomposition relies on.
        for req in [0u64, 7, 33, 80, 200] {
            let orig = 80u64;
            let mut only = orig;
            let seg = carve_ms(req, &mut [&mut only]);
            assert_eq!(seg + only, orig, "req={req}");
        }
    }

    /// **An ephemeral seal skips the export, and that is not a missing hook.**
    /// Judged as one, every calibration seal of a recurrent model reported a
    /// wiring gap — 93 tool sections' worth at each fresh boot of Qwen3.6.
    #[test]
    fn only_a_requested_snapshot_can_be_missing() {
        assert!(missing_recurrent_hook(false, true), "asked for, and absent");
        assert!(!missing_recurrent_hook(true, true), "skipped by design");
        assert!(
            !missing_recurrent_hook(false, false),
            "a model with no such state"
        );
        assert!(!missing_recurrent_hook(true, false));
    }

    /// **A scope's captured parts assemble into each real token's record, in
    /// token order, carrying its id** — exactly the record the CPU signs from
    /// the same Q. Two blocks: the first holding real tokens at slots 0..5,
    /// the second an interior partial chunk holding them at 3..5; the slots
    /// outside each window hold another token's parts, which must contribute
    /// nothing. Tokens that do not line up with the records give every record
    /// no id; parts of another table count give no records at all.
    #[test]
    fn captured_parts_assemble_into_each_real_tokens_record() {
        use crate::provenance::sig_v2::capture::{layer_part, sign_token};
        use crate::provenance::sig_v2::fixtures::seeded_q;
        use crate::provenance::sig_v2::models::qwen4exp;

        use super::super::provenance_capture::{records_of, UNKNOWN_TOKEN};

        let params = qwen4exp::params();
        let chunk = candle_nn::CHUNK_SIZE;
        // (block index, real-token window) of each captured block.
        let windows = [(0usize, 0usize..5usize), (1, 3..5)];
        let seed = |b: usize, slot: usize| (b * 1_000 + slot) as u64;
        let mut parts = vec![0u8; SIG_LAYERS * windows.len() * chunk * SIG_PART_BYTES];
        for l in 0..SIG_LAYERS {
            for (pos, _) in windows.iter().enumerate() {
                for slot in 0..chunk {
                    let q = seeded_q(seed(pos, slot));
                    let at = ((l * windows.len() + pos) * chunk + slot) * SIG_PART_BYTES;
                    parts[at..at + SIG_PART_BYTES]
                        .copy_from_slice(&layer_part(&params, l, &q[l]).to_bytes());
                }
            }
        }
        let captured = ProvSigParts {
            parts,
            block_indices: windows.iter().map(|(b, _)| *b).collect(),
            n_tables: SIG_LAYERS,
        };
        let layout = vec![(0u16, 5u16, 0usize), (3, 2, 5)];
        let tokens: Vec<u32> = (0..7).map(|i| 500 + i).collect();

        let want: Vec<SigRecord> = windows
            .iter()
            .enumerate()
            .flat_map(|(pos, (_, w))| w.clone().map(move |slot| (pos, slot)))
            .zip(&tokens)
            .map(|((pos, slot), &tok)| {
                let q = seeded_q(seed(pos, slot));
                sign_token(&params, [&q[0], &q[1], &q[2]], tok)
            })
            .collect();
        assert_eq!(records_of(&captured, &layout, &tokens), want);

        let unnamed = records_of(&captured, &layout, &tokens[..6]);
        assert_eq!(unnamed.len(), 7);
        assert!(unnamed.iter().all(|r| r.token() == UNKNOWN_TOKEN));

        let other = ProvSigParts {
            n_tables: 2,
            ..captured
        };
        assert!(records_of(&other, &layout, &tokens).is_empty());
    }

    #[test]
    fn pending_prefill_backlog_sums_remaining_tokens() {
        // queued (offset 0), partially-advanced, and fully-consumed units.
        let items = [
            (512, 0),   // queued: all 512 pending
            (300, 120), // in-flight: 180 remaining
            (64, 64),   // finished but not yet drained: 0 remaining
            (0, 0),     // empty unit
        ];
        assert_eq!(sum_pending_prefill_tokens(items), 512 + 180 + 0 + 0);
        // Empty backlog.
        assert_eq!(sum_pending_prefill_tokens(std::iter::empty()), 0);
        // Defensive: consumed > total (should never happen) saturates to 0, not
        // underflow.
        assert_eq!(sum_pending_prefill_tokens([(10, 25)]), 0);
    }
}
