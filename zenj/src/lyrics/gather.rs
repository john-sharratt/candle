//! Every studied song's words found, one search at a time with a pause
//! between, what is found kept as it goes. A song already found is not asked
//! for again; one with none, only another edit's, or words the voice heard
//! in it casts doubt on is, as people add to LRCLIB daily.

use std::path::Path;
use std::time::Duration;

use tokio::time::sleep;

use super::lrc::{parse, sung};
use super::lrclib::{Lrclib, Sought};
use super::store::{Found, Lyrics};
use crate::ascent::agree::{better, doubtful};
use crate::ascent::ranking::artists_of;
use crate::ascent::studied::Studied;

/// The pause between two songs: LRCLIB is free and asks for no more than
/// good manners.
const PAUSE: Duration = Duration::from_millis(1500);

/// The search for `s`: its title and each of its artists, once its length is
/// known.
fn sought(s: &Studied) -> Option<Sought> {
    let (_, title) = s.song.split_once(" – ")?;
    Some(Sought {
        title: title.to_string(),
        artists: artists_of(&s.song),
        length_ms: s.length_ms?,
        heard: heard(s).to_vec(),
    })
}

/// The stretches rekordbox heard a voice in `s`.
fn heard(s: &Studied) -> &[(u32, u32)] {
    let heard = s.analysis.as_ref().and_then(|m| m.sung.as_deref());
    heard.unwrap_or_default()
}

/// Whether what was found of a song a voice was `heard` in is worth asking
/// for again.
fn again(found: &Found, heard: &[(u32, u32)]) -> bool {
    match found {
        Found::Missing | Found::OtherLength { .. } | Found::Untimed { .. } => true,
        Found::Timed { lrc, .. } => doubtful(&sung(&parse(lrc)), heard),
        Found::Instrumental => false,
    }
}

/// What is kept of a song that had `was` and is now `found`: timed words give
/// way only to those the voice `heard` bears out better, and untimed ones only
/// to words.
fn kept_of(was: Option<&Found>, found: Found, heard: &[(u32, u32)]) -> Found {
    let had = match (was, &found) {
        (Some(Found::Timed { lrc, .. }), _) => lrc,
        (Some(Found::Untimed { words }), Found::Missing | Found::OtherLength { .. }) => {
            return Found::Untimed {
                words: words.clone(),
            }
        }
        _ => return found,
    };
    match &found {
        Found::Timed { lrc, .. } if better(&sung(&parse(lrc)), &sung(&parse(had)), heard) => found,
        _ => was.cloned().unwrap_or(found),
    }
}

/// The words of each of `studied` found and kept at `path`, each song told
/// what was; `said` hears of each. The songs LRCLIB would not answer for.
pub async fn gather(
    lrclib: &Lrclib,
    studied: &mut [Studied],
    path: &Path,
    mut said: impl FnMut(String),
) -> Result<Vec<String>, String> {
    let mut kept = Lyrics::load(path)?;
    let mut failed = Vec::new();
    for s in studied.iter_mut() {
        let Some(id) = s.id.clone() else { continue };
        if let Some(found) = kept.0.get(&id).filter(|f| !again(f, heard(s))) {
            s.hear(found);
            continue;
        }
        let Some(song) = sought(s) else { continue };
        match lrclib.find(&song).await {
            Ok(found) => {
                let found = kept_of(kept.0.get(&id), found, heard(s));
                s.hear(&found);
                said(format!("{}: {:?}", s.song, s.words));
                kept.0.insert(id, found);
                kept.save(path)?;
            }
            Err(e) => {
                said(format!("{}: {e}", s.song));
                failed.push(s.song.clone());
            }
        }
        sleep(PAUSE).await;
    }
    Ok(failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A song is sought by its title and every artist, at its length**;
    /// one whose length is not known is not.
    #[test]
    fn a_song_is_sought_whole() {
        let mut s = Studied {
            song: "Anyma, Argy – Voices In My Head".into(),
            ..Studied::default()
        };
        assert_eq!(sought(&s), None);
        s.length_ms = Some(146_000);
        assert_eq!(
            sought(&s),
            Some(Sought {
                title: "Voices In My Head".into(),
                artists: vec!["anyma".into(), "argy".into()],
                length_ms: 146_000,
                heard: Vec::new(),
            })
        );
    }

    /// **Only what may yet be found is asked for again.**
    #[test]
    fn what_is_found_is_not_asked_again() {
        assert!(again(&Found::Missing, &[]));
        assert!(again(&Found::OtherLength { seconds: 3.0 }, &[]));
        assert!(!again(&Found::Instrumental, &[]));
        let timed = |entry, at: &str| Found::Timed {
            entry,
            lrc: format!("[{at}] a b c d e f g h i j k l m n o p"),
        };
        let (wrong, right) = (timed(1, "00:01.00"), timed(2, "01:01.00"));
        let heard = [(60_000, 72_000)];
        assert!(!again(&wrong, &[]) && !again(&right, &heard));
        assert!(again(&wrong, &heard));
    }

    /// **Timed words give way only to better ones.**
    #[test]
    fn timed_words_give_way_only_to_better() {
        let timed = |entry, at: &str| Found::Timed {
            entry,
            lrc: format!("[{at}] a b c d e f g h i j k l m n o p"),
        };
        let (wrong, right) = (timed(1, "00:01.00"), timed(2, "01:01.00"));
        let heard = [(60_000, 72_000)];
        let of = |was: &Found, found: &Found| kept_of(Some(was), found.clone(), &heard);
        assert_eq!(of(&wrong, &right), right);
        assert_eq!(of(&right, &wrong), right);
        assert_eq!(of(&right, &Found::Missing), right);
        assert_eq!(of(&Found::Missing, &wrong), wrong);
        let words = Found::Untimed { words: "a".into() };
        assert_eq!(of(&words, &Found::Missing), words);
        assert_eq!(of(&words, &Found::OtherLength { seconds: 9.0 }), words);
        assert_eq!(of(&words, &right), right);
        assert_eq!(kept_of(None, Found::Missing, &heard), Found::Missing);
    }
}
