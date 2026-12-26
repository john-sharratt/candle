//! Who a conversation's knowledge base is chosen for: which files of the
//! workspace it may be shown (`docs/zen_memory_and_guides.md` D2). The memory's
//! files belong to groups and people, and a file the conversation's reader
//! does not read is never placed in its prompt, however well it answers.
//!
//! The embedder installs a reader for each conversation before its turn
//! (`Substrate::set_files_reader`). A conversation with none installed is
//! chosen nothing ([`Conversation::choose_files`]): a reader left out fails
//! closed.
//!
//! [`Conversation::choose_files`]: crate::projection::Conversation::choose_files

use std::fmt::Debug;

use crate::projection::TimelineId;

/// Which workspace files a conversation may be shown.
pub trait FilesReader: Debug + Send + Sync {
    /// Whether the conversation may be shown the file at the workspace path
    /// `path` (`<repo>/<path>`).
    fn reads(&self, path: &str) -> bool;

    /// Whether the conversation draws on what conversation `source` learned
    /// (`docs/conversation_experience.md` §3).
    fn draws_on(&self, source: TimelineId) -> bool;
}
