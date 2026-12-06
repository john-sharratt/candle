//! The knowledge base's file records as the conversation holds them
//! (`docs/provenance_system_collection.md` §4).

use super::*;
use crate::files::FileRecord;

impl Conversation {
    /// Every live file record of the knowledge base.
    pub fn files_records(&self) -> Vec<Arc<FileRecord>> {
        self.inner.read().file_records()
    }
}
