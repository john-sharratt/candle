//! An ordered song list made into one Spotify playlist, as `zenj library
//! build` does it. The songs come on the command line, in order, several to
//! an argument separated by [`SEP`]: each is a Spotify track id, or
//! `Artists – Title`, which Spotify's search finds on its title and first
//! artist; one the search does not find is left out and reported. A list too
//! long for one command line is sent over several, the first making the
//! playlist and each after it adding to the end of it. `zenj library refill`
//! makes a playlist exactly its list instead, replacing what it held, so its
//! order holds however the playlist was filled before.

use std::time::Duration;

use super::api::{asked_wait, Spotify};

/// Attempts per call to Spotify before it is given up: a search's song as
/// not found, an add as the build's failure.
const TRIES: u32 = 10;

/// The longest `Retry-After` the build waits out; a longer one stops it,
/// since nothing has been added and a later run loses nothing.
const ASKED_MAX: Duration = Duration::from_secs(15 * 60);

/// Songs read between progress lines.
const PROGRESS_EVERY: usize = 25;

/// The longest wait between attempts.
const BACKOFF_MAX: Duration = Duration::from_secs(120);

/// The wait after failed attempt `attempt` (from 0): 2 s, doubling, at most
/// [`BACKOFF_MAX`] — about ten minutes over [`TRIES`], long enough to ride
/// out Spotify's rate limit.
pub fn backoff(attempt: u32) -> Duration {
    Duration::from_secs(2u64 << attempt.min(16)).min(BACKOFF_MAX)
}

/// Tracks per call to add to a playlist, Spotify's limit.
const PER_ADD: usize = 100;

/// What separates the songs within one argument.
pub const SEP: &str = " ;; ";

/// One song of the list.
#[derive(Debug, PartialEq)]
pub enum Row {
    /// A Spotify track id.
    Id(String),
    /// A song to search for.
    Song { artist: String, title: String },
}

/// Whether `s` has the shape of a Spotify id: 22 letters and digits.
pub fn is_id(s: &str) -> bool {
    s.len() == 22 && s.chars().all(|c| c.is_ascii_alphanumeric())
}

/// The rows the arguments carry, in order.
pub fn parse(args: &[String]) -> Vec<Row> {
    args.iter()
        .flat_map(|a| a.split(SEP))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|s| {
            if is_id(s) {
                return Some(Row::Id(s.to_string()));
            }
            let (artists, title) = s.split_once(" – ")?;
            Some(Row::Song {
                artist: artists.split(", ").next().unwrap_or("").to_string(),
                title: title.to_string(),
            })
        })
        .collect()
}

/// The search query for a song: its title without any bracketed version,
/// and its first artist.
pub fn query(artist: &str, title: &str) -> String {
    let mut bare = String::new();
    let mut depth = 0;
    for c in title.chars() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ if depth == 0 => bare.push(c),
            _ => {}
        }
    }
    format!("track:{} artist:{}", bare.trim(), artist)
}

/// What a build did: the playlist, how many songs it added, and the songs
/// the search did not find.
pub struct Built {
    pub playlist: String,
    pub placed: usize,
    pub missing: Vec<String>,
}

/// How one call of a write places its tracks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Put {
    /// The playlist's items replaced by them.
    Replace,
    /// Them added at the end of its items.
    Add,
}

/// The calls that add `ids` in order: a hundred to a call, the first
/// replacing what the playlist holds when `refill`, all of them adding to
/// its end when not. A refill of no tracks is one call that empties it.
pub fn calls(ids: &[String], refill: bool) -> Vec<(Put, &[String])> {
    let mut out: Vec<(Put, &[String])> = ids.chunks(PER_ADD).map(|c| (Put::Add, c)).collect();
    match out.first_mut() {
        Some(first) if refill => first.0 = Put::Replace,
        None if refill => out.push((Put::Replace, &[])),
        _ => {}
    }
    out
}

/// `rows` added in order to the end of `target` when it is a playlist id,
/// or to a new playlist named `target` when it is not.
pub async fn build(spotify: &Spotify, target: &str, rows: &[Row]) -> Result<Built, String> {
    let (ids, missing) = found(spotify, rows).await?;
    let playlist = if is_id(target) {
        target.to_string()
    } else {
        spotify
            .make(target, "In order, R&B up to trance, joined by DJ transitions where a tracklist has one and by tempo and key otherwise.")
            .await?
            .id
    };
    for (how, chunk) in calls(&ids, false) {
        put(spotify, &playlist, how, chunk).await?;
    }
    Ok(Built {
        playlist,
        placed: ids.len(),
        missing,
    })
}

/// `playlist` (its id) made exactly `rows`, in order: what it held before is
/// replaced, so a list built in parts or added to twice comes out whole. An
/// error says what the playlist holds ([`cut_short`]).
pub async fn refill(spotify: &Spotify, playlist: &str, rows: &[Row]) -> Result<Built, String> {
    if !is_id(playlist) {
        return Err(format!("{playlist:?} is not a playlist id"));
    }
    let (ids, missing) = found(spotify, rows).await?;
    let mut placed = 0;
    for (how, chunk) in calls(&ids, true) {
        put(spotify, playlist, how, chunk)
            .await
            .map_err(|e| cut_short(placed, ids.len(), &e))?;
        placed += chunk.len();
    }
    Ok(Built {
        playlist: playlist.to_string(),
        placed,
        missing,
    })
}

/// What a refill refused with `err` after `placed` of `of` songs leaves: a
/// playlist untouched when the first call was refused, since that is the one
/// that replaces what it held, and a playlist cut short after it.
fn cut_short(placed: usize, of: usize, err: &str) -> String {
    match placed {
        0 => format!("the playlist is as it was: {err}"),
        n => format!("the playlist holds only the first {n} of {of} songs, refill it again: {err}"),
    }
}

/// The tracks `rows` name, in order and each once, and the songs the search
/// did not find.
async fn found(spotify: &Spotify, rows: &[Row]) -> Result<(Vec<String>, Vec<String>), String> {
    let mut ids: Vec<String> = Vec::new();
    let mut missing = Vec::new();
    for (n, row) in rows.iter().enumerate() {
        let id = match row {
            Row::Id(id) => Some(id.clone()),
            Row::Song { artist, title } => {
                let found = search(spotify, &query(artist, title)).await?;
                if found.is_none() {
                    missing.push(format!("{artist} – {title}"));
                }
                found
            }
        };
        if let Some(id) = id.filter(|id| !ids.contains(id)) {
            ids.push(id);
        }
        if (n + 1) % PROGRESS_EVERY == 0 {
            tracing::info!(
                read = n + 1,
                of = rows.len(),
                found = ids.len(),
                missing = missing.len(),
                "build"
            );
        }
    }
    tracing::info!(
        found = ids.len(),
        missing = missing.len(),
        "searched; adding"
    );
    Ok((ids, missing))
}

/// The wait before trying again after failed attempt `attempt` with error
/// `err`: the longer of [`backoff`] and what Spotify's `Retry-After` asked,
/// or the build's failure when Spotify asks for more than [`ASKED_MAX`].
pub fn wait_after(attempt: u32, err: &str) -> Result<Duration, String> {
    let asked = asked_wait(err).unwrap_or_default();
    if asked > ASKED_MAX {
        return Err(format!(
            "Spotify asks to wait {} minutes before the next call: {err}",
            asked.as_secs() / 60
        ));
    }
    Ok(backoff(attempt).max(asked))
}

/// The track a search finds, `None` when it finds nothing or every attempt
/// fails; an error only when Spotify asks for a longer wait than the build
/// will give it.
async fn search(spotify: &Spotify, query: &str) -> Result<Option<String>, String> {
    for attempt in 0..TRIES {
        match spotify.find(query).await {
            Ok(found) => return Ok(found.and_then(|t| t.id)),
            Err(e) => {
                let wait = wait_after(attempt, &e)?;
                tracing::warn!(error = %e, attempt, wait_s = wait.as_secs(), "spotify search");
                tokio::time::sleep(wait).await;
            }
        }
    }
    Ok(None)
}

/// `ids` placed in `playlist` as `how` says, tried again after
/// [`wait_after`].
async fn put(spotify: &Spotify, playlist: &str, how: Put, ids: &[String]) -> Result<(), String> {
    let mut last = String::new();
    for attempt in 0..TRIES {
        let done = match how {
            Put::Replace => spotify.replace(playlist, ids).await,
            Put::Add => spotify.add(playlist, ids).await,
        };
        match done {
            Ok(()) => return Ok(()),
            Err(e) => {
                let wait = wait_after(attempt, &e)?;
                tracing::warn!(error = %e, attempt, wait_s = wait.as_secs(), ?how, "spotify write");
                last = e;
                tokio::time::sleep(wait).await;
            }
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Songs come several to an argument, ids and searches mixed, in order.**
    #[test]
    fn rows_are_read_from_the_arguments() {
        let args = vec![
            "4uLU6hMCjMI75M1A2tKUQC ;; Gorgon City, Jennifer Hudson – Ready For Your Love (Extended)"
                .to_string(),
            "Rihanna – Love On The Brain".to_string(),
        ];
        assert_eq!(
            parse(&args),
            [
                Row::Id("4uLU6hMCjMI75M1A2tKUQC".into()),
                Row::Song {
                    artist: "Gorgon City".into(),
                    title: "Ready For Your Love (Extended)".into()
                },
                Row::Song {
                    artist: "Rihanna".into(),
                    title: "Love On The Brain".into()
                },
            ]
        );
    }

    /// **The query drops the bracketed version and keeps the first artist.**
    #[test]
    fn the_query_is_title_and_first_artist() {
        assert_eq!(
            query("Avicii", "In My Mind (Axwell Mix) [Remastered]"),
            "track:In My Mind artist:Avicii"
        );
    }

    /// **The wait doubles from 2 s and stops at two minutes**, about ten
    /// minutes over every attempt.
    #[test]
    fn the_backoff_doubles_to_two_minutes() {
        let waits: Vec<u64> = (0..TRIES).map(|a| backoff(a).as_secs()).collect();
        assert_eq!(waits, [2, 4, 8, 16, 32, 64, 120, 120, 120, 120]);
        assert_eq!(waits.iter().sum::<u64>(), 606);
        assert_eq!(backoff(40).as_secs(), 120);
    }

    /// **Spotify's `Retry-After` is read back from the error and waited
    /// out when longer than the backoff; past 15 minutes the build stops.**
    #[test]
    fn the_wait_honours_retry_after() {
        let url = "https://api.spotify.com/v1/search";
        let asked = format!("{url}: 429 Too Many Requests: retry after 90s: rate limited");
        assert_eq!(asked_wait(&asked), Some(Duration::from_secs(90)));
        assert_eq!(asked_wait(&format!("{url}: 500: oops")), None);
        assert_eq!(wait_after(0, &asked), Ok(Duration::from_secs(90)));
        assert_eq!(wait_after(7, &asked), Ok(Duration::from_secs(120)));
        let long = format!("{url}: 429 Too Many Requests: retry after 901s: ");
        assert_eq!(
            wait_after(0, &long),
            Err(format!(
                "Spotify asks to wait 15 minutes before the next call: {long}"
            ))
        );
        let edge = format!("{url}: 429 Too Many Requests: retry after 900s: ");
        assert_eq!(wait_after(0, &edge), Ok(Duration::from_secs(900)));
    }

    /// **A refused refill says whether the playlist was touched.**
    #[test]
    fn a_refused_refill_says_what_is_left() {
        assert_eq!(
            cut_short(0, 441, "429: wait"),
            "the playlist is as it was: 429: wait"
        );
        assert_eq!(
            cut_short(200, 441, "429: wait"),
            "the playlist holds only the first 200 of 441 songs, refill it again: 429: wait"
        );
    }

    /// **A refill replaces with its first hundred and adds the rest; a
    /// build only adds; a refill of nothing empties the playlist.**
    #[test]
    fn a_refill_replaces_then_adds() {
        let ids: Vec<String> = (0..205).map(|n| format!("t{n}")).collect();
        let shape = |refill| -> Vec<(Put, usize, String)> {
            calls(&ids, refill)
                .into_iter()
                .map(|(how, c)| (how, c.len(), c[0].clone()))
                .collect()
        };
        assert_eq!(
            shape(true),
            [
                (Put::Replace, 100, "t0".to_string()),
                (Put::Add, 100, "t100".to_string()),
                (Put::Add, 5, "t200".to_string()),
            ]
        );
        assert_eq!(
            shape(false),
            [
                (Put::Add, 100, "t0".to_string()),
                (Put::Add, 100, "t100".to_string()),
                (Put::Add, 5, "t200".to_string()),
            ]
        );
        let none: Vec<String> = Vec::new();
        assert_eq!(calls(&none, true), [(Put::Replace, &[][..])]);
        assert!(calls(&none, false).is_empty());
    }

    /// **A playlist id is told from a playlist name.**
    #[test]
    fn an_id_is_22_letters_and_digits() {
        assert!(is_id("37i9dQZF1DXcBWIGoYBM5M"));
        assert!(!is_id("The Night: R&B to Trance"));
    }
}
