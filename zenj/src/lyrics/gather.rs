//! Every studied song's words found, one search at a time with a pause
//! between, what is found kept as it goes. A song already found is not asked
//! for again; one with none, or only another edit's, is, as people add to
//! LRCLIB daily.

use std::path::Path;
use std::time::Duration;

use tokio::time::sleep;

use super::lrclib::{Lrclib, Sought};
use super::store::{Found, Lyrics};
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
    })
}

/// Whether what was found of a song is worth asking for again.
fn again(found: &Found) -> bool {
    matches!(
        found,
        Found::Missing | Found::OtherLength { .. } | Found::Untimed { .. }
    )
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
        if let Some(found) = kept.0.get(&id).filter(|f| !again(f)) {
            s.hear(found);
            continue;
        }
        let Some(song) = sought(s) else { continue };
        match lrclib.find(&song).await {
            Ok(found) => {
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
            })
        );
    }

    /// **Only what may yet be found is asked for again.**
    #[test]
    fn what_is_found_is_not_asked_again() {
        assert!(again(&Found::Missing));
        assert!(again(&Found::OtherLength { seconds: 3.0 }));
        assert!(!again(&Found::Instrumental));
        assert!(!again(&Found::Timed {
            entry: 1,
            lrc: String::new()
        }));
    }
}
