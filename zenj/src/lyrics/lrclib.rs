//! LRCLIB (`lrclib.net`): searched by a song's title and artist, no account
//! needed. It holds many entries of one song, some of another edit, whose
//! times are all wrong for ours: only one as long as our recording is taken
//! ([`choose`]).

use std::time::Duration;

use serde::Deserialize;

use super::store::Found;
use crate::library::matching::{normal, same_song, LENGTH_SLACK_MS};

const SEARCH: &str = "https://lrclib.net/api/search";
/// What it is asked as: the program, and nothing of whose it is.
const AGENT: &str = concat!("zenj/", env!("CARGO_PKG_VERSION"));
const WITHIN: Duration = Duration::from_secs(30);
/// Tries of one search, the wait after each longer.
const TRIES: u32 = 4;

/// One entry, as a search answers it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Entry {
    pub id: u64,
    #[serde(default)]
    pub track_name: String,
    #[serde(default)]
    pub artist_name: String,
    /// Seconds.
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default)]
    pub instrumental: bool,
    #[serde(default)]
    pub synced_lyrics: Option<String>,
    #[serde(default)]
    pub plain_lyrics: Option<String>,
}

/// The song looked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Sought {
    pub title: String,
    pub artists: Vec<String>,
    pub length_ms: u64,
}

impl Entry {
    /// How far its length is from ours, in milliseconds.
    fn off(&self, length_ms: u64) -> Option<u64> {
        let ms = (self.duration? * 1000.0).round();
        Some((ms.max(0.0) as u64).abs_diff(length_ms))
    }
}

/// What `entries` say of `song`: the timed words of the entry of our length
/// nearest to it, else that it is instrumental, else its words untimed; none
/// when no entry is this song. Timed words of another length alone are said
/// to be so.
pub fn choose(song: &Sought, entries: &[Entry]) -> Found {
    let ours: Vec<&Entry> = entries
        .iter()
        .filter(|e| same_song(&e.track_name, &e.artist_name, &song.title, &song.artists))
        .collect();
    let near = |e: &&&Entry| {
        e.off(song.length_ms)
            .is_some_and(|off| off <= LENGTH_SLACK_MS)
    };
    let text = |t: &Option<String>| t.clone().filter(|t| !t.trim().is_empty());
    let nearest = ours
        .iter()
        .filter(near)
        .filter_map(|e| Some((e.off(song.length_ms)?, e.id, text(&e.synced_lyrics)?)))
        .min();
    if let Some((_, entry, lrc)) = nearest {
        return Found::Timed { entry, lrc };
    }
    if ours.iter().filter(near).any(|e| e.instrumental) {
        return Found::Instrumental;
    }
    let other = ours
        .iter()
        .filter(|e| text(&e.synced_lyrics).is_some())
        .filter_map(|e| Some((e.off(song.length_ms)?, e.duration?)))
        .min_by_key(|(off, _)| *off);
    if let Some((_, seconds)) = other {
        return Found::OtherLength { seconds };
    }
    match ours.iter().find_map(|e| text(&e.plain_lyrics)) {
        Some(words) => Found::Untimed { words },
        None => Found::Missing,
    }
}

pub struct Lrclib {
    http: reqwest::Client,
}

impl Lrclib {
    pub fn new() -> Result<Lrclib, String> {
        let http = reqwest::Client::builder()
            .user_agent(AGENT)
            .timeout(WITHIN)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Lrclib { http })
    }

    async fn search(&self, title: &str, artist: &str) -> Result<Vec<Entry>, String> {
        let mut why = String::new();
        for tried in 0..TRIES {
            if tried > 0 {
                tokio::time::sleep(Duration::from_secs(5 << tried)).await;
            }
            let asked = self
                .http
                .get(SEARCH)
                .query(&[("track_name", title), ("artist_name", artist)])
                .send()
                .await
                .and_then(|r| r.error_for_status());
            match asked {
                Ok(r) => match r.json().await {
                    Ok(entries) => return Ok(entries),
                    Err(e) => why = e.to_string(),
                },
                Err(e) => why = e.to_string(),
            }
        }
        Err(format!("LRCLIB did not answer: {why}"))
    }

    /// What LRCLIB has of `song`: searched by its title as given, then by it
    /// bare of its version, under each of its first two artists, until its
    /// timed words are found; else the most any search said.
    pub async fn find(&self, song: &Sought) -> Result<Found, String> {
        let bare = normal(&song.title);
        let mut best = Found::Missing;
        for artist in song.artists.iter().take(2) {
            for title in [song.title.as_str(), bare.as_str()] {
                let found = choose(song, &self.search(title, artist).await?);
                if matches!(found, Found::Timed { .. } | Found::Instrumental) {
                    return Ok(found);
                }
                if best == Found::Missing || matches!(found, Found::OtherLength { .. }) {
                    best = found;
                }
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: u64, seconds: f64, synced: Option<&str>) -> Entry {
        Entry {
            id,
            track_name: "Gypsy Woman (Radio Edit)".into(),
            artist_name: "Crystal Waters".into(),
            duration: Some(seconds),
            instrumental: false,
            synced_lyrics: synced.map(str::to_string),
            plain_lyrics: Some("words".into()),
        }
    }

    fn song() -> Sought {
        Sought {
            title: "Gypsy Woman (La Da Dee)".into(),
            artists: vec!["Crystal Waters".into()],
            length_ms: 226_000,
        }
    }

    /// **The timed words nearest our length are taken, within the slack**;
    /// another edit's are not, only said.
    #[test]
    fn only_words_of_our_length_are_taken() {
        let long = entry(1, 385.0, Some("[00:01.00] a"));
        let near = entry(2, 228.0, Some("[00:02.00] b"));
        let nearer = entry(3, 226.4, Some("[00:03.00] c"));
        assert_eq!(
            choose(&song(), &[long.clone(), near, nearer]),
            Found::Timed {
                entry: 3,
                lrc: "[00:03.00] c".into()
            }
        );
        assert_eq!(
            choose(&song(), &[long]),
            Found::OtherLength { seconds: 385.0 }
        );
    }

    /// **An instrumental is said to be one, words without times are kept,
    /// and another song is none.**
    #[test]
    fn what_has_no_times_is_said() {
        let mut e = entry(1, 226.0, None);
        assert_eq!(
            choose(&song(), &[e.clone()]),
            Found::Untimed {
                words: "words".into()
            }
        );
        e.instrumental = true;
        assert_eq!(choose(&song(), &[e.clone()]), Found::Instrumental);
        e.track_name = "100% Pure Love".into();
        assert_eq!(choose(&song(), &[e]), Found::Missing);
    }

    /// **An answer is read as LRCLIB writes it**, nulls and fields not used
    /// here included.
    #[test]
    fn an_answer_is_read() {
        let e: Vec<Entry> = serde_json::from_str(
            "[{\"id\":7,\"name\":\"x\",\"trackName\":\"T\",\"artistName\":\"A\",\"albumName\":null,\
             \"duration\":214.0,\"instrumental\":false,\"plainLyrics\":null,\"syncedLyrics\":null}]",
        )
        .unwrap();
        assert_eq!((e[0].id, e[0].duration), (7, Some(214.0)));
        assert_eq!(e[0].synced_lyrics, None);
    }
}
