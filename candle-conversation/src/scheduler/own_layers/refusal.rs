//! Which failures of the sections' own prefill wait for ground.
//!
//! A pass of the own prefill is a forward like any other, and the device can
//! refuse it room: a transient tier with no ground below the weight floor, a
//! full span, the KV budget, an arena laid out for another plan, an expert
//! still on its way. None of these is the section's fault, and each clears as
//! other work finishes, so the sections the pass carried seal once there is
//! room rather than failing. Anything else is a fault and fails them.

use candle_nn::kv_cache::{is_arena_exhausted, is_ground_refusal_message};
use candle_transformers::models::expert_lre::is_expert_stall;

/// Whether `e`, met by a pass of the own prefill or by a twin claiming its
/// recurrent store, is the device having no room now rather than a fault.
pub(in super::super) fn waits_for_ground(e: &candle::Error) -> bool {
    is_ground_refusal_message(&e.to_string()) || is_arena_exhausted(e) || is_expert_stall(e)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(s: &str) -> candle::Error {
        candle::Error::Msg(s.to_string())
    }

    /// The refusal WhiteWorld's own prefill met on 2026-12-22, a full span and
    /// the KV budget wait; a fault does not.
    #[test]
    fn no_room_now_waits_and_a_fault_fails() {
        assert!(waits_for_ground(&msg(
            "wave too wide for the partition: short by 67108864 B — its transient tier \
             needs 67108864 B below the weight floor and is 4 regions into ground live KV \
             arenas hold, which cannot move"
        )));
        assert!(waits_for_ground(&msg(
            "slot arena: no region for recurrent state after 20 of 36 slots — no tier \
             stands, so the span is genuinely full"
        )));
        assert!(waits_for_ground(&msg("kv-cache GPU VRAM budget exceeded")));
        assert!(waits_for_ground(&msg(
            "wave arena exhausted: forward phase"
        )));
        assert!(!waits_for_ground(&msg(
            "rows_scatter: launch failed with CUDA error 9"
        )));
        assert!(!waits_for_ground(&msg(
            "own KV layer 0: the section's own prefill left 3 rows of 4"
        )));
    }
}
