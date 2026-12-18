//! zend's projection for the reading adapter (`docs/kv_reading_adapter.md`
//! §5.1): the sealed side of a sealed-fresh run is production's knowledge
//! base placed under a reader text, and its fresh side is the reading
//! adapter's ([`ReadingPair`]). What a run draws from is every recorded file
//! ([`ZendSession::recorded_files`]): a file is recorded once it is read,
//! whether or not it has been calibrated. A process that runs no ingest pass
//! places a recorded file once it has restored it
//! ([`ZendSession::restore_recorded_files`]), as the pass does first, and a
//! draw restores only the files it places.

use std::collections::BTreeMap;

use anyhow::Context;
use candle_conversation::files::{FileRecord, FileUnit};
use candle_conversation::members_frame_of;
use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::reading_adapter::bolt_on::FITTED_COLLECTION;
use candle_conversation::reading_adapter::ReadingPair;

use super::sealed_fresh::{seed_paths, SealedHalf};
use super::ZendSession;
use crate::code_read::boot_restore::restore_recorded;
use crate::files::records;
use crate::ingest::IngestMode;

/// A file the knowledge base records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedFile {
    /// Its workspace path, repository first.
    pub path: String,
    /// Its members' tokens.
    pub tokens: usize,
    /// Whether it is a folder's listing.
    pub folder: bool,
}

/// One version of each path among `records`, in path order: the first
/// recorded.
fn one_of_each_path(records: Vec<FileRecord>) -> Vec<RecordedFile> {
    let mut by_path: BTreeMap<String, RecordedFile> = BTreeMap::new();
    for r in records {
        if !by_path.contains_key(&r.path) {
            by_path.insert(
                r.path.clone(),
                RecordedFile {
                    tokens: r.tokens() as usize,
                    folder: r.unit == FileUnit::Folder,
                    path: r.path,
                },
            );
        }
    }
    by_path.into_values().collect()
}

/// The reader texts a draw reads over a placed file, `{}` its path: what a
/// user asks of a file, so the reader's rows attend the placed sections as a
/// turn's do. Nothing is decoded or scored from them.
pub const READER_TEXTS: [&str; 6] = [
    "What does {} do?",
    "Summarise {} for me.",
    "Explain how {} works and what it depends on.",
    "I am about to change {}. What should I know first?",
    "Where is {} used, and what would break if it were removed?",
    "Walk me through {} from top to bottom.",
];

/// Reader text `which` (taken modulo their count) over `path`.
pub fn reader_text(which: usize, path: &str) -> String {
    READER_TEXTS[which % READER_TEXTS.len()].replace("{}", path)
}

impl ZendSession {
    /// Restore the recorded files of `paths` this process does not hold yet,
    /// from their records, on each file layer's ingest base: what the
    /// ingest's pass does before it reads anything, for a process that runs
    /// no pass. A draw restores only what it places — the whole knowledge
    /// base restored at once holds more than the host has. A layer out of
    /// service (`--disable-layer`) has its base all the same, and is restored.
    /// Returns how many were restored whole.
    pub fn restore_recorded_files(&self, paths: &[String]) -> anyhow::Result<usize> {
        let state = self
            .inference
            .load_full()
            .context("the model is not loaded")?;
        let conversation = state.engine.conversation();
        let keys: Vec<String> = paths
            .iter()
            .flat_map(|p| records::of_path(&conversation, p))
            .map(|r| r.content_key)
            .collect();
        if keys.is_empty() {
            return Ok(0);
        }
        let mut restored = 0;
        for layer in &state.ingest_layers {
            if layer.mode == IngestMode::Files {
                restored += restore_recorded(&state.engine, state.ingest_base(&layer.name)?, &keys);
            }
        }
        Ok(restored)
    }

    /// Read placed sections base from the next projection on, the engine's
    /// reading adapter let go: a fit compares the V stored with the V read
    /// fresh, never with an adapter's.
    pub fn read_placed_base(&self) -> anyhow::Result<()> {
        let state = self
            .inference
            .load_full()
            .context("the model is not loaded")?;
        state.engine.uninstall_reading_adapter()?;
        Ok(())
    }

    /// What an adapter fitted here is fitted against: the model's trunk, and
    /// the frame its knowledge base is addressed behind, when one is
    /// recorded. `None` while the model is not loaded.
    pub fn fitted_against(&self) -> Option<([u8; 32], Option<ContentHash>)> {
        let state = self.inference.load_full()?;
        let frame = members_frame_of(&state.engine.conversation().shared(), FITTED_COLLECTION);
        Some((state.engine.model_key().trunk, frame))
    }

    /// Every recorded file, one version of each path, in path order: what a
    /// draw chooses among, restoring what it chose
    /// ([`Self::restore_recorded_files`]). `None` while the model is not
    /// loaded.
    pub fn recorded_files(&self) -> Option<Vec<RecordedFile>> {
        let state = self.inference.load_full()?;
        Some(one_of_each_path(records::all(&state.engine.conversation())))
    }

    /// The seed's files, under either tools mode: what every draw places
    /// ahead of its needle. `None` while the model is not loaded.
    pub fn seed_files(&self) -> Option<Vec<String>> {
        let state = self.inference.load_full()?;
        let mut paths = seed_paths(&state.branch_ingest.seed_read(true));
        for p in seed_paths(&state.branch_ingest.seed_read(false)) {
            if !paths.contains(&p) {
                paths.push(p);
            }
        }
        Some(paths)
    }
}

impl SealedHalf {
    /// The reading adapter's pair over this sealed side: the same prompt
    /// prefilled fresh, its placed sections matched against this slot.
    pub fn reading_pair(&self) -> anyhow::Result<ReadingPair<'_>> {
        ReadingPair::new(
            &self.state.engine,
            &self.dump,
            &self.layout,
            &self.user_half,
        )
    }
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::{ChunkRecord, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;

    use super::*;

    fn record(path: &str, blob: &str, unit: FileUnit, tokens: &[u32]) -> FileRecord {
        FileRecord {
            content_key: format!("v1:{path}@{blob}"),
            path: path.into(),
            blob: blob.into(),
            unit,
            lines: 1,
            lang: "rs".into(),
            branches: vec![],
            chunks: tokens
                .iter()
                .map(|&tokens| ChunkRecord {
                    lines: LineSpan { first: 1, last: 1 },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash::ZERO,
                            section_hash: ContentHash::ZERO,
                        },
                        tokens,
                    },
                })
                .collect(),
        }
    }

    /// **One version of each path, in path order**: the first recorded, its
    /// members' tokens summed, a folder marked.
    #[test]
    fn one_recorded_version_of_each_path() {
        let records = vec![
            record("b.rs", "new", FileUnit::File, &[7, 3]),
            record("b.rs", "old", FileUnit::File, &[5]),
            record("a/", "l", FileUnit::Folder, &[4]),
        ];
        assert_eq!(
            one_of_each_path(records),
            vec![
                RecordedFile {
                    path: "a/".into(),
                    tokens: 4,
                    folder: true,
                },
                RecordedFile {
                    path: "b.rs".into(),
                    tokens: 10,
                    folder: false,
                },
            ]
        );
    }

    /// **A reader text names its file**, and the choice wraps.
    #[test]
    fn a_reader_text_names_its_file() {
        assert_eq!(reader_text(0, "candle/a.rs"), "What does candle/a.rs do?");
        assert_eq!(
            reader_text(READER_TEXTS.len() + 1, "x"),
            "Summarise x for me."
        );
    }
}
