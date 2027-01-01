//! The addresses of a workspace's files (`docs/world_workspace.md` §6.1).
//!
//! npcd judges nothing of a path, nor who may write it: each call names the character
//! it is made for, and the world answers or refuses.

use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::calls::{Failed, Workspace};

/// A file as a list has it, or a folder, whose path ends in `/`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Entry {
    pub path: String,
    /// In bytes.
    #[serde(default)]
    pub size: Option<u64>,
    /// Whether the character may write it.
    #[serde(default)]
    pub writable: bool,
    /// What it is for, in a line.
    #[serde(default)]
    pub about: Option<String>,
}

#[derive(Deserialize)]
struct Entries {
    entries: Vec<Entry>,
}

/// Some lines of a file.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Read {
    pub text: String,
    /// Which version it is: a word only the world reads.
    pub version: String,
    /// How many lines the file has.
    pub lines: u64,
}

/// A line that holds what was looked for.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Line {
    pub path: String,
    pub line: u64,
    pub text: String,
}

/// The lines found.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Lines {
    pub lines: Vec<Line>,
    /// How many were left out.
    #[serde(default)]
    pub more: u64,
}

/// A file that is about what was looked for.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct About {
    pub path: String,
    #[serde(default)]
    pub about: Option<String>,
}

/// The files found.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Files {
    pub files: Vec<About>,
    /// How many were left out.
    #[serde(default)]
    pub more: u64,
}

/// Something that is wrong with a file as it was saved.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Fault {
    #[serde(default)]
    pub line: Option<u64>,
    pub text: String,
}

/// A file as it was saved.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Saved {
    pub version: String,
    /// What the world found wrong with it; `None` when it did not look.
    #[serde(default)]
    pub faults: Option<Vec<Fault>>,
}

#[derive(Deserialize)]
struct Gone {
    #[serde(rename = "version")]
    _version: String,
}

/// How many lines a search by text gives.
const MOST_FOUND: u64 = 100;

/// How many files a search by subject gives.
const MOST_ABOUT: u64 = 20;

impl Workspace {
    pub async fn files_in(&self, path: &str) -> Result<Vec<Entry>, Failed> {
        let entries: Entries = self.ask("files/list", json!({ "path": path })).await?;
        Ok(entries.entries)
    }

    /// `lines` lines of the file at `path`, the first of them being `from`.
    pub async fn read_file(&self, path: &str, from: u64, lines: u64) -> Result<Read, Failed> {
        let fields = json!({ "path": path, "from": from, "lines": lines });
        self.ask("files/read", fields).await
    }

    /// The lines that hold `pattern`, in the files whose path begins with `prefix`.
    pub async fn grep_files(&self, pattern: &str, prefix: &str) -> Result<Lines, Failed> {
        let fields = json!({ "path": prefix, "pattern": pattern, "most": MOST_FOUND });
        self.ask("files/grep", fields).await
    }

    /// The files that are about `words`, of those whose path begins with `prefix`.
    pub async fn search_files(&self, words: &str, prefix: &str) -> Result<Files, Failed> {
        let fields = json!({ "path": prefix, "words": words, "most": MOST_ABOUT });
        self.ask("files/search", fields).await
    }

    /// Write `text` at `path`. With `after`, the version last seen of it, it is refused
    /// when somebody has written it since.
    pub async fn write_file(
        &self,
        path: &str,
        text: &str,
        after: Option<&str>,
    ) -> Result<Saved, Failed> {
        let mut fields = Map::new();
        fields.insert("path".into(), json!(path));
        fields.insert("text".into(), json!(text));
        if let Some(after) = after {
            fields.insert("version".into(), json!(after));
        }
        self.ask("files/write", Value::Object(fields)).await
    }

    /// Put `new` in place of `old`, which stands there once, or everywhere with `all`.
    pub async fn edit_file(
        &self,
        path: &str,
        old: &str,
        new: &str,
        all: bool,
    ) -> Result<Saved, Failed> {
        let fields = json!({ "path": path, "old": old, "new": new, "all": all });
        self.ask("files/edit", fields).await
    }

    pub async fn delete_file(&self, path: &str) -> Result<(), Failed> {
        let _gone: Gone = self.ask("files/delete", json!({ "path": path })).await?;
        Ok(())
    }
}
