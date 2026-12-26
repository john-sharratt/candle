//! Where a row stands inside a slot that others share.

/// One row: its tokens stand at `[token, token + len)` of the slot, the first
/// read at `position`, which is `token` and the holes before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedRow {
    pub token: usize,
    pub position: usize,
    pub len: usize,
}

impl SharedRow {
    pub fn end(&self) -> usize {
        self.token + self.len
    }
}
