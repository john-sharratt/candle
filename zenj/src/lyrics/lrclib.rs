//! LRCLIB (`lrclib.net`): searched by a song's title and artist, no account
//! needed. It holds many entries of one song, some of another edit, whose
//! times are all wrong for ours: only one as long as our recording is taken
//! ([`choose`]). A search answers with twenty at most, so of a song with many
//! entries ours is asked for by its length as well.

use std::time::Duration;

use reqwest::StatusCode;
use serde::de::DeserializeOwned;
use serde::Deserialize;

use tokio::time::sleep;

use super::lrc::{parse, sung};
use super::store::Found;
use crate::ascent::agree::{better, doubtful};
use crate::library::matching::{same_song, LENGTH_SLACK_MS};

const SEARCH: &str = "https://lrclib.net/api/search";
/// The one entry of a title, an artist and a length, or 404.
const GET: &str = "https://lrclib.net/api/get";
/// What it is asked as: the program, and nothing of whose it is.
const AGENT: &str = concat!("zenj/", env!("CARGO_PKG_VERSION"));
const WITHIN: Duration = Duration::from_secs(30);
/// Tries of one search, the wait after each longer.
const TRIES: u32 = 4;
/// The pause between two questions of one song.
const PAUSE: Duration = Duration::from_millis(500);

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
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sought {
    pub title: String,
    pub artists: Vec<String>,
    pub length_ms: u64,
    /// The stretches a voice was heard in it, none when it is not known.
    pub heard: Vec<(u32, u32)>,
}

impl Entry {
    /// How far its length is from ours, in milliseconds.
    fn off(&self, length_ms: u64) -> Option<u64> {
        let ms = (self.duration? * 1000.0).round();
        Some((ms.max(0.0) as u64).abs_diff(length_ms))
    }
}

/// What `entries` say of `song`: the timed words of the entry of our length
/// nearest to it, or of another of our length the voice heard in the song
/// bears out better, as many an entry has our length and a shorter edit's
/// times; else that it is instrumental, else its words untimed; none when no
/// entry is this song. Timed words of another length alone are said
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
    let mut timed: Vec<(u64, u64, String)> = ours
        .iter()
        .filter(near)
        .filter_map(|e| Some((e.off(song.length_ms)?, e.id, text(&e.synced_lyrics)?)))
        .collect();
    timed.sort();
    let best = timed.into_iter().reduce(|best, e| {
        match better(&sung(&parse(&e.2)), &sung(&parse(&best.2)), &song.heard) {
            true => e,
            false => best,
        }
    });
    if let Some((_, entry, lrc)) = best {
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

    /// What `question` is answered with; none when there is no such entry.
    async fn ask<T: DeserializeOwned>(&self, question: &Question) -> Result<Option<T>, String> {
        let mut why = String::new();
        for tried in 0..TRIES {
            if tried > 0 {
                sleep(Duration::from_secs(5 << tried)).await;
            }
            let asked = self
                .http
                .get(&question.url)
                .query(&question.of)
                .send()
                .await;
            match asked {
                Ok(r) if r.status() == StatusCode::NOT_FOUND => return Ok(None),
                Ok(r) => match r.error_for_status() {
                    Ok(r) => match r.json().await {
                        Ok(answer) => return Ok(Some(answer)),
                        Err(e) => why = e.to_string(),
                    },
                    Err(e) => why = e.to_string(),
                },
                Err(e) => why = e.to_string(),
            }
        }
        Err(format!("LRCLIB did not answer: {why}"))
    }

    /// The entry numbered `id`.
    pub async fn entry(&self, id: u64) -> Result<Entry, String> {
        let one = Question {
            url: format!("{GET}/{id}"),
            of: Vec::new(),
        };
        self.ask(&one)
            .await?
            .ok_or_else(|| format!("LRCLIB has no entry {id}"))
    }

    /// What LRCLIB has of `song`: each of its [`questions`] asked until its
    /// timed words are found and the voice heard does not cast doubt on them,
    /// and what all the answers together say.
    pub async fn find(&self, song: &Sought) -> Result<Found, String> {
        let mut entries: Vec<Entry> = Vec::new();
        for (n, q) in questions(song).iter().enumerate() {
            if n > 0 {
                sleep(PAUSE).await;
            }
            match q.url.as_str() {
                GET => entries.extend(self.ask::<Entry>(q).await?),
                _ => entries.extend(self.ask::<Vec<Entry>>(q).await?.unwrap_or_default()),
            }
            let found = choose(song, &entries);
            if let Found::Timed { lrc, .. } = &found {
                if !doubtful(&sung(&parse(lrc)), &song.heard) {
                    return Ok(found);
                }
            }
        }
        Ok(choose(song, &entries))
    }
}

/// `title` without its version: nothing in brackets, nothing after ` - `. Its
/// apostrophes stay, as LRCLIB finds no `lover s` in `Lover's`.
fn bare(title: &str) -> String {
    let title = title.split(" - ").next().unwrap_or_default();
    let mut depth = 0u32;
    let mut out = String::with_capacity(title.len());
    for c in title.chars() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One question to LRCLIB: where it is asked, and what of.
#[derive(Debug, Clone, PartialEq)]
struct Question {
    url: String,
    of: Vec<(&'static str, String)>,
}

/// What is asked of `song`, under each of its first two artists: its title as
/// given and bare of its version, by our length and then of any, and last its
/// words wherever an entry has them.
fn questions(song: &Sought) -> Vec<Question> {
    let mut titles = vec![song.title.clone()];
    let bare = bare(&song.title);
    if bare != song.title {
        titles.push(bare.clone());
    }
    let seconds = ((song.length_ms + 500) / 1000).to_string();
    let mut out = Vec::new();
    for artist in song.artists.iter().take(2) {
        for title in &titles {
            let named = vec![
                ("track_name", title.clone()),
                ("artist_name", artist.clone()),
            ];
            let mut long = named.clone();
            long.push(("duration", seconds.clone()));
            out.push(Question {
                url: GET.into(),
                of: long,
            });
            out.push(Question {
                url: SEARCH.into(),
                of: named,
            });
        }
        out.push(Question {
            url: SEARCH.into(),
            of: vec![("q", format!("{artist} {bare}"))],
        });
    }
    out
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
            heard: Vec::new(),
        }
    }

    /// **Of the entries of our length the voice heard decides**: the nearest
    /// has a shorter edit's times.
    #[test]
    fn the_voice_heard_decides_between_entries() {
        let edits = entry(1, 226.0, Some("[00:01.00] a b c d e f g h i j k l m n o p"));
        let ours = entry(2, 228.0, Some("[01:01.00] a b c d e f g h i j k l m n o p"));
        let mut s = song();
        let taken = |s: &Sought| match choose(s, &[edits.clone(), ours.clone()]) {
            Found::Timed { entry, .. } => entry,
            other => panic!("{other:?}"),
        };
        assert_eq!(taken(&s), 1);
        s.heard = vec![(60_000, 72_000)];
        assert_eq!(taken(&s), 2);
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

    /// **A song is asked for by its length first**, then among all its
    /// title and artist bring, then by its words alone.
    #[test]
    fn a_song_is_asked_for_by_its_length_first() {
        let q = |url: &str, of: &[(&'static str, &str)]| Question {
            url: url.into(),
            of: of.iter().map(|(k, v)| (*k, v.to_string())).collect(),
        };
        let (full, bare) = ("Gypsy Woman (La Da Dee)", "Gypsy Woman");
        let by = ("artist_name", "Crystal Waters");
        let long = ("duration", "226");
        assert_eq!(
            questions(&song()),
            [
                q(GET, &[("track_name", full), by, long]),
                q(SEARCH, &[("track_name", full), by]),
                q(GET, &[("track_name", bare), by, long]),
                q(SEARCH, &[("track_name", bare), by]),
                q(SEARCH, &[("q", "Crystal Waters Gypsy Woman")]),
            ]
        );
    }

    /// **A bare title keeps its apostrophes** and loses its version.
    #[test]
    fn a_bare_title_keeps_its_apostrophes() {
        assert_eq!(bare("A Lover's Holiday (Loshmi Edit)"), "A Lover's Holiday");
        assert_eq!(bare("Promises [Mix Cut] - Myon Mix"), "Promises");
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
