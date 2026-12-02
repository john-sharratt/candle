//! A small on-disk substrate the scheduler's tests open.

use std::path::Path;

use crate::persistence::SubstratePersistence;
use crate::projection::Conversation;
use crate::substrate::Substrate;

/// A fresh substrate under `dir`.
pub(super) fn open(dir: &Path) -> Conversation {
    let mut substrate = Substrate::new();
    let persistence = SubstratePersistence::open_in_with_substrate(dir, &mut substrate).unwrap();
    Conversation::from_parts(substrate, persistence)
}
