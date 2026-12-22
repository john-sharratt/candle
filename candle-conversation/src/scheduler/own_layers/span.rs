//! The model layers a section's own KV layers are prefilled through.

/// The KV layers each section holds as its own, prefilled from it alone: the
/// first two. Taken alone they read best of what was measured but for a third,
/// one draw more inside a draw's flip at half again the prefill; taken alone at
/// every layer, a section reads worst (`docs/kv_placed_unmask.md` §12.3, §13).
pub(crate) const OWN_KV_LAYERS: usize = 2;

/// The model layers `[0, end)` that write the first [`OWN_KV_LAYERS`] KV
/// layers, from the stack's KV geometry: KV layer `i` is model layer
/// `capture_first + i · capture_step`. `None` for a stack with no recurrent
/// block below its first attention layer, whose first KV layers carry no state
/// from what precedes the section, and for one with no KV layer above its own.
pub(in super::super) fn own_layer_end(
    carries_recurrent_state: bool,
    capture_first: usize,
    capture_step: usize,
    kv_layers: usize,
) -> Option<usize> {
    if !carries_recurrent_state || capture_first == 0 || kv_layers <= OWN_KV_LAYERS {
        return None;
    }
    Some(capture_first + (OWN_KV_LAYERS - 1) * capture_step + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4: three Gated DeltaNet blocks, then an attention layer every four,
    /// ten KV layers. KV layer 1 is model layer 7, so the prefill runs `[0, 8)`.
    #[test]
    fn a_hybrid_prefills_through_its_second_attention_layer() {
        assert_eq!(own_layer_end(true, 3, 4, 10), Some(8));
    }

    /// A uniform transformer's first KV layer is its first layer: nothing
    /// carries state into it.
    #[test]
    fn a_stack_with_nothing_below_its_first_attention_layer_has_none() {
        assert_eq!(own_layer_end(false, 0, 1, 32), None);
        assert_eq!(own_layer_end(true, 0, 1, 32), None);
    }

    /// A stack whose KV layers are all its own would be prefilled alone
    /// whole, which reads worst.
    #[test]
    fn a_stack_of_two_kv_layers_has_none() {
        assert_eq!(own_layer_end(true, 3, 4, 2), None);
        assert_eq!(own_layer_end(true, 3, 4, 3), Some(8));
    }
}
