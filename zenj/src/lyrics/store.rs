//! The words found, by the song's Spotify id, in ZenJ's data folder
//! (`lyrics.json`): one search a song, kept, so a run that stopped goes on
//! where it was.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// The file's name in the data folder.
pub const FILE: &str = "lyrics.json";

/// What was found of a song's words.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Found {
    /// Its words with their times: the entry they are from, and its LRC.
    Timed {
        entry: u64,
        lrc: String,
    },
    /// Its words, untimed.
    Untimed {
        words: String,
    },
    /// Timed words of an edit of another length, `seconds`, alone.
    OtherLength {
        seconds: f64,
    },
    /// It has none: an instrumental.
    Instrumental,
    Missing,
}

/// The words kept, by Spotify id.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Lyrics(pub BTreeMap<String, Found>);

impl Lyrics {
    /// Those kept at `path`; none when it is not there yet.
    pub fn load(path: &Path) -> Result<Lyrics, String> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Lyrics::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// Kept at `path`, whole or not at all.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let part = path.with_extension("part");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&part, text)
            .and_then(|()| fs::rename(&part, path))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **What is kept reads back as it was**, and a folder with none yet
    /// holds none.
    #[test]
    fn what_is_kept_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        assert_eq!(Lyrics::load(&path), Ok(Lyrics::default()));
        let mut l = Lyrics::default();
        l.0.insert(
            "a1".into(),
            Found::Timed {
                entry: 7,
                lrc: "[00:01.00] x".into(),
            },
        );
        l.0.insert("b2".into(), Found::Instrumental);
        l.save(&path).unwrap();
        assert_eq!(Lyrics::load(&path), Ok(l));
    }
}
