//! Which build sealed a file's record, and whether this process yields to it
//! (`docs/provenance_system_collection.md` §12 D15).
//!
//! A member's address names the prompt it was sealed behind, and a build that
//! changes the knowledge base's prompt seals every file behind a prompt of its
//! own. During a rollout the two builds run side by side: each sealed the whole
//! knowledge base again behind its prompt, its record replaced the other's, and
//! both copies replicated to both members (BlackWorld and WhiteWorld,
//! 2026-12-22). So a record carries the build count that sealed it, and a
//! member running an older build restores a newer build's record as it stands
//! instead of sealing the file again. The newer build's seal is the one the
//! rollout ends with.

use candle_conversation::files::FileRecord;

/// The build count this process stamps on the records it seals.
pub fn this_build() -> u32 {
    cluster::version::this_build().count
}

/// Whether `record` was sealed by a build newer than `build`.
pub fn sealed_by_newer(record: &FileRecord, build: u32) -> bool {
    record.sealed_by > build
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::FileUnit;

    use super::*;

    fn sealed_by(build: u32) -> FileRecord {
        FileRecord {
            content_key: "v8:candle/a.rs@b".into(),
            path: "candle/a.rs".into(),
            blob: "b".into(),
            unit: FileUnit::File,
            lines: 1,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: Vec::new(),
            sealed_by: build,
            groups: None,
            headers: None,
        }
    }

    /// **Only a newer build's record is yielded to**: build 6541's record is,
    /// to a member at 6540; its own build's and an older one's are not, nor a
    /// record from before builds were named.
    #[test]
    fn only_a_newer_builds_record_is_yielded_to() {
        assert!(sealed_by_newer(&sealed_by(6541), 6540));
        assert!(!sealed_by_newer(&sealed_by(6540), 6540));
        assert!(!sealed_by_newer(&sealed_by(6539), 6540));
        assert!(!sealed_by_newer(&sealed_by(0), 6540));
    }
}
