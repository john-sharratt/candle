//! What a raw decode takes from a described slot before its user half: the
//! captured K/V of its prompt, the captured index pages, or both.

use crate::KvSide;

/// A described slot's capture ([`crate::SlotLayout::capture`]) and what of it
/// to take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransplantFrom {
    pub capture: u64,
    /// Take the captured slot's K/V for the prompt in place of the slot's own.
    pub kv: bool,
    /// Take the captured slot's index pages in place of the slot's own.
    pub index: bool,
    /// The prompt's last pieces left out of the transplant: prefilled after
    /// it, live over the K/V and index it put in place, as production
    /// prefills what follows the sealed sections it places.
    pub live_tail: usize,
    /// With `kv`, the prompt's chunks, by index, that keep the slot's own K/V
    /// instead of taking the capture's: the anchors of a section — its first
    /// and last tokens — computed in the prompt's context, the rest of it as
    /// sealed. Empty takes every chunk.
    pub own_chunks: Vec<usize>,
    /// The KV layers `own_chunks` are kept on: those below this one, every
    /// layer above taking the capture's. A layer's K/V depends on no layer
    /// above it, so the slot then holds what a prefill run through the lowest
    /// layers alone would leave. `None` keeps them on every layer.
    pub own_layers: Option<usize>,
    /// With `kv`, the side every chunk it takes keeps of the slot's own: the
    /// patching run's split (`docs/archived/kv_reading_adapter.md` §4) — the slot's own
    /// K under the capture's V tells the damage V carries, its own V under the
    /// capture's K the damage K carries. `None` takes both sides.
    pub kept_side: Option<KvSide>,
}
