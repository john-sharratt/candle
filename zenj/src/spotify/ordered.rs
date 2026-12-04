//! An ordered song list made into one Spotify playlist, as `zenj library
//! build` does it. The songs come on the command line, in order, several to
//! an argument separated by [`SEP`]: each is a Spotify track id, or
//! `Artists – Title`, which Spotify's search finds on its title and first
//! artist; one the search does not find is left out and reported. A list too
//! long for one command line is sent over several, the first making the
//! playlist and each after it adding to the end of it.

use std::time::Duration;

use super::api::Spotify;

/// Attempts per call to Spotify before it is given up: a search's song as
/// not found, an add as the build's failure.
const TRIES: u32 = 10;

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

/// `rows` added in order to the end of `target` when it is a playlist id,
/// or to a new playlist named `target` when it is not.
pub async fn build(spotify: &Spotify, target: &str, rows: &[Row]) -> Result<Built, String> {
    let mut ids: Vec<String> = Vec::new();
    let mut missing = Vec::new();
    for row in rows {
        let id = match row {
            Row::Id(id) => Some(id.clone()),
            Row::Song { artist, title } => {
                let found = search(spotify, &query(artist, title)).await;
                if found.is_none() {
                    missing.push(format!("{artist} – {title}"));
                }
                found
            }
        };
        if let Some(id) = id.filter(|id| !ids.contains(id)) {
            ids.push(id);
        }
    }
    let playlist = if is_id(target) {
        target.to_string()
    } else {
        spotify
            .make(target, "In order, R&B up to trance, joined by DJ transitions where a tracklist has one and by tempo and key otherwise.")
            .await?
            .id
    };
    for chunk in ids.chunks(PER_ADD) {
        add(spotify, &playlist, chunk).await?;
    }
    Ok(Built {
        playlist,
        placed: ids.len(),
        missing,
    })
}

async fn search(spotify: &Spotify, query: &str) -> Option<String> {
    for attempt in 0..TRIES {
        match spotify.find(query).await {
            Ok(found) => return found.and_then(|t| t.id),
            Err(e) => {
                tracing::warn!(error = %e, attempt, "spotify search");
                tokio::time::sleep(backoff(attempt)).await;
            }
        }
    }
    None
}

/// `ids` added to the end of `playlist`, tried again after [`backoff`].
async fn add(spotify: &Spotify, playlist: &str, ids: &[String]) -> Result<(), String> {
    let mut last = String::new();
    for attempt in 0..TRIES {
        match spotify.add(playlist, ids).await {
            Ok(()) => return Ok(()),
            Err(e) => {
                tracing::warn!(error = %e, attempt, "spotify add");
                last = e;
                tokio::time::sleep(backoff(attempt)).await;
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

    /// **A playlist id is told from a playlist name.**
    #[test]
    fn an_id_is_22_letters_and_digits() {
        assert!(is_id("37i9dQZF1DXcBWIGoYBM5M"));
        assert!(!is_id("The Night: R&B to Trance"));
    }
}
