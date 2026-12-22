//! Write access to the arenas' slot bytes that cannot change the arena set.
//!
//! [`ArenaStorageState`](super::arena::ArenaStorageState) caches every arena's
//! resolved geometry until the set changes. Writing a slot changes no arena's
//! geometry, so a slot writer is handed this view of the map, which lends each
//! arena by index and has no way to insert or remove one: the cache stays
//! standing across the writes a decode step makes on every recycled chunk.

use super::arena::Arena;
use ahash::AHashMap;

/// The arena map lent for slot writes: arenas by index, the set fixed.
pub(crate) struct ArenaSlots<'a>(&'a mut AHashMap<usize, Arena>);

impl<'a> ArenaSlots<'a> {
    pub(super) fn new(arenas: &'a mut AHashMap<usize, Arena>) -> Self {
        Self(arenas)
    }

    /// Every arena, to read.
    pub(crate) fn arenas(&self) -> &AHashMap<usize, Arena> {
        self.0
    }

    /// The arena at `idx`.
    pub(crate) fn get(&self, idx: &usize) -> Option<&Arena> {
        self.0.get(idx)
    }

    /// The arena at `idx`, to write its slots.
    pub(crate) fn get_mut(&mut self, idx: &usize) -> Option<&mut Arena> {
        self.0.get_mut(idx)
    }
}
