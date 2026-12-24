//! An entry of LRCLIB taken by hand as a song's words, where no search finds
//! it as the song's own: another name for the same recording, an edit cut from
//! one end alone, or the song a mashup is made of.

use super::lrc::{parse, written, Line};
use super::lrclib::Entry;
use super::store::Found;

/// What is taken of an entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Take {
    /// Its words with their times, sung `shift_ms` later.
    Timed { shift_ms: i64 },
    /// Its words alone.
    Words,
}

/// What `entry` gives a song, taken so; an error when it has no such words.
pub fn taken(entry: &Entry, how: Take) -> Result<Found, String> {
    let lines = parse(entry.synced_lyrics.as_deref().unwrap_or_default());
    match how {
        Take::Timed { .. } if lines.is_empty() => {
            Err(format!("entry {} has no timed words", entry.id))
        }
        Take::Timed { shift_ms } => Ok(Found::Timed {
            entry: entry.id,
            lrc: written(&shifted(&lines, shift_ms)),
        }),
        Take::Words => {
            let plain = entry.plain_lyrics.clone().unwrap_or_else(|| {
                let words: Vec<&str> = lines.iter().map(|l| l.words.as_str()).collect();
                words.join("\n")
            });
            match plain.trim().is_empty() {
                true => Err(format!("entry {} has no words", entry.id)),
                false => Ok(Found::Untimed { words: plain }),
            }
        }
    }
}

/// `lines` sung `shift_ms` later; those that would be before the song are let
/// go.
fn shifted(lines: &[Line], shift_ms: i64) -> Vec<Line> {
    lines
        .iter()
        .filter_map(|l| {
            Some(Line {
                at_ms: u32::try_from(i64::from(l.at_ms) + shift_ms).ok()?,
                words: l.words.clone(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(synced: Option<&str>, plain: Option<&str>) -> Entry {
        Entry {
            id: 7,
            track_name: "B".into(),
            artist_name: "A".into(),
            duration: Some(60.0),
            instrumental: false,
            synced_lyrics: synced.map(str::to_string),
            plain_lyrics: plain.map(str::to_string),
        }
    }

    /// **Timed words are taken as they are or moved**, a line before the song
    /// let go.
    #[test]
    fn timed_words_are_moved() {
        let e = entry(Some("[00:01.00] one\n[00:05.50] two"), None);
        let at = |shift_ms| match taken(&e, Take::Timed { shift_ms }) {
            Ok(Found::Timed { entry: 7, lrc }) => lrc,
            other => panic!("{other:?}"),
        };
        assert_eq!(at(0), "[00:01.00] one\n[00:05.50] two\n");
        assert_eq!(at(57_500), "[00:58.50] one\n[01:03.00] two\n");
        assert_eq!(at(-2_000), "[00:03.50] two\n");
    }

    /// **Words alone are the entry's plain ones**, or its timed ones' without
    /// their times; an entry without them gives none.
    #[test]
    fn words_are_taken_alone() {
        let words = |w: &str| Ok(Found::Untimed { words: w.into() });
        let synced = Some("[00:01.00] one\n[00:05.50] two");
        assert_eq!(taken(&entry(synced, Some("x")), Take::Words), words("x"));
        assert_eq!(taken(&entry(synced, None), Take::Words), words("one\ntwo"));
        assert!(taken(&entry(None, None), Take::Words).is_err());
        assert!(taken(&entry(None, Some("x")), Take::Timed { shift_ms: 0 }).is_err());
    }
}
