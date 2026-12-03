//! An ordered song list made into one Spotify playlist, as `zenj library
//! build` does it. The list is tab-separated, a song a line, `#` lines
//! skipped: `position, source, spotify id, song, …`, where the song is
//! `Artists – Title` and the id may be empty. A song with no id is found by
//! Spotify's search on its title and first artist; one the search does not
//! find is left out and reported.

use std::time::Duration;

use super::api::{Playlist, Spotify};

/// Attempts per search before a song is given up as not found.
const TRIES: u32 = 3;

/// One song of the list.
#[derive(Debug, PartialEq)]
pub struct Row {
    pub id: Option<String>,
    pub artist: String,
    pub title: String,
}

/// The rows of `text`, in order.
pub fn parse(text: &str) -> Vec<Row> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let cols: Vec<&str> = l.split('\t').collect();
            let (id, song) = (cols.get(2)?.trim(), cols.get(3)?);
            let (artists, title) = song.split_once(" – ")?;
            Some(Row {
                id: (!id.is_empty()).then(|| id.to_string()),
                artist: artists.split(", ").next().unwrap_or("").to_string(),
                title: title.to_string(),
            })
        })
        .collect()
}

/// The search query for a row: its title without any bracketed version, and
/// its first artist.
pub fn query(row: &Row) -> String {
    let mut title = String::new();
    let mut depth = 0;
    for c in row.title.chars() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ if depth == 0 => title.push(c),
            _ => {}
        }
    }
    format!("track:{} artist:{}", title.trim(), row.artist)
}

/// What a build made: the playlist, how many songs it holds, and the songs
/// the search did not find.
pub struct Built {
    pub playlist: Playlist,
    pub placed: usize,
    pub missing: Vec<String>,
}

/// A new playlist named `name` holding `rows` in order.
pub async fn build(spotify: &Spotify, name: &str, rows: &[Row]) -> Result<Built, String> {
    let mut ids = Vec::new();
    let mut missing = Vec::new();
    for row in rows {
        if let Some(id) = &row.id {
            ids.push(id.clone());
            continue;
        }
        match search(spotify, row).await {
            Some(id) if !ids.contains(&id) => ids.push(id),
            Some(_) => {}
            None => missing.push(format!("{} – {}", row.artist, row.title)),
        }
    }
    let playlist = spotify
        .make(name, "In order, R&B up to trance, joined by DJ transitions where a tracklist has one and by tempo and key otherwise.")
        .await?;
    spotify.set(&playlist.id, &ids).await?;
    Ok(Built {
        playlist,
        placed: ids.len(),
        missing,
    })
}

async fn search(spotify: &Spotify, row: &Row) -> Option<String> {
    for attempt in 0..TRIES {
        match spotify.find(&query(row)).await {
            Ok(found) => return found.and_then(|t| t.id),
            Err(e) => {
                tracing::warn!(error = %e, attempt, "spotify search");
                tokio::time::sleep(Duration::from_secs(2 << attempt)).await;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Rows come from the id and song columns; `#` lines are skipped.**
    #[test]
    fn rows_are_read_from_the_list() {
        let text = "#\tsource\tspotify\tsong\n\
                    1\tmine\t0abc\tRihanna – Love On The Brain\t57\n\
                    2\tnew\t\tGorgon City, Jennifer Hudson – Ready For Your Love (Extended)\t\n";
        assert_eq!(
            parse(text),
            [
                Row {
                    id: Some("0abc".into()),
                    artist: "Rihanna".into(),
                    title: "Love On The Brain".into()
                },
                Row {
                    id: None,
                    artist: "Gorgon City".into(),
                    title: "Ready For Your Love (Extended)".into()
                },
            ]
        );
    }

    /// **The query drops the bracketed version and keeps the first artist.**
    #[test]
    fn the_query_is_title_and_first_artist() {
        let row = Row {
            id: None,
            artist: "Avicii".into(),
            title: "In My Mind (Axwell Mix) [Remastered]".into(),
        };
        assert_eq!(query(&row), "track:In My Mind artist:Avicii");
    }
}
