//! Every playlist of one person's, with every track in it, as `zenj library
//! playlists` prints it. The API gives the playlists the person owns or
//! collaborates on, and the liked tracks as *Liked Songs*. Their privacy
//! export adds every other playlist it records (one the API refuses a
//! development-mode app, say). A playlist the API read is not read again
//! from the export.

use std::collections::BTreeMap;

use super::api::{Artist, Spotify, Track};
use super::export::Taste;

/// What the liked tracks are listed as.
pub const LIKED: &str = "Liked Songs";

/// One playlist: its name and its tracks, in order.
pub type Listed = (String, Vec<Track>);

/// Every playlist `spotify` can read for its person, then *Liked Songs*.
pub async fn read(spotify: &Spotify) -> Result<Vec<Listed>, String> {
    let me = spotify.me().await?;
    let mut out = Vec::new();
    for p in spotify.playlists().await? {
        if !p.readable_by(&me.id) {
            continue;
        }
        let tracks = spotify
            .items(&p.id)
            .await?
            .into_iter()
            .filter_map(|i| i.track)
            .collect();
        out.push((p.name, tracks));
    }
    let liked = spotify
        .liked()
        .await?
        .into_iter()
        .map(|s| s.track)
        .collect();
    out.push((LIKED.to_string(), liked));
    Ok(out)
}

/// The export's playlists that are not already in `read`, each with its
/// tracks by the export's id, title and artist.
pub fn from_export(taste: &Taste, read: &[Listed]) -> Vec<Listed> {
    let mut lists: BTreeMap<String, Vec<Track>> = BTreeMap::new();
    for (id, heard) in taste {
        for name in &heard.playlists {
            if read.iter().any(|(n, _)| n == name) {
                continue;
            }
            lists.entry(name.clone()).or_default().push(Track {
                id: Some(id.clone()),
                name: heard.title.clone(),
                artists: vec![Artist {
                    name: heard.artist.clone(),
                }],
                duration_ms: 0,
                external_ids: Default::default(),
                album: Default::default(),
            });
        }
    }
    lists.into_iter().collect()
}

/// The listing, a line each: first each playlist as `# <name>\t<tracks>`,
/// then each distinct track once, tab-separated: id, artists (joined by
/// `, `), title, ISRC, release date, duration in ms, and the playlists it
/// is in (joined by ` | `). A track with no id, such as a local file, is
/// counted in its playlist but not listed.
pub fn lines(lists: &[Listed]) -> Vec<String> {
    let mut out: Vec<String> = lists
        .iter()
        .map(|(name, tracks)| format!("# {name}\t{}", tracks.len()))
        .collect();
    let mut order: Vec<String> = Vec::new();
    let mut seen: BTreeMap<String, (Track, Vec<String>)> = BTreeMap::new();
    for (name, tracks) in lists {
        for t in tracks {
            let Some(id) = t.id.clone() else { continue };
            let entry = seen.entry(id.clone()).or_insert_with(|| {
                order.push(id.clone());
                (t.clone(), Vec::new())
            });
            if !entry.1.contains(name) {
                entry.1.push(name.clone());
            }
        }
    }
    for id in order {
        let (t, in_lists) = &seen[&id];
        let artists: Vec<&str> = t.artists.iter().map(|a| a.name.as_str()).collect();
        out.push(format!(
            "{id}\t{}\t{}\t{}\t{}\t{}\t{}",
            artists.join(", "),
            t.name,
            t.external_ids.isrc.as_deref().unwrap_or(""),
            t.album.release_date.as_deref().unwrap_or(""),
            t.duration_ms,
            in_lists.join(" | ")
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spotify::api::{Album, ExternalIds};
    use crate::spotify::export::Heard;

    fn track(id: Option<&str>, artists: &[&str], name: &str) -> Track {
        Track {
            id: id.map(str::to_string),
            name: name.into(),
            artists: artists
                .iter()
                .map(|a| Artist {
                    name: a.to_string(),
                })
                .collect(),
            duration_ms: 230000,
            external_ids: ExternalIds {
                isrc: Some("SEAYD7601020".into()),
            },
            album: Album {
                release_date: Some("1976-08-16".into()),
            },
        }
    }

    /// **Each playlist is counted, and each track is listed once with
    /// every playlist it is in**; a local file is counted but not listed.
    #[test]
    fn each_track_is_listed_once_with_its_playlists() {
        let lists = vec![
            (
                "NYE 2027".to_string(),
                vec![
                    track(Some("T1"), &["ABBA"], "Dancing Queen"),
                    track(None, &[""], "local.mp3"),
                ],
            ),
            (
                LIKED.to_string(),
                vec![
                    track(
                        Some("T2"),
                        &["Calvin Harris", "Rihanna"],
                        "This Is What You Came For",
                    ),
                    track(Some("T1"), &["ABBA"], "Dancing Queen"),
                ],
            ),
        ];
        assert_eq!(
            lines(&lists),
            [
                "# NYE 2027\t2",
                "# Liked Songs\t2",
                "T1\tABBA\tDancing Queen\tSEAYD7601020\t1976-08-16\t230000\tNYE 2027 | Liked Songs",
                "T2\tCalvin Harris, Rihanna\tThis Is What You Came For\tSEAYD7601020\t1976-08-16\t230000\tLiked Songs",
            ]
        );
    }

    /// **The export adds only the playlists the API did not read.**
    #[test]
    fn the_export_adds_only_playlists_not_read() {
        let mut taste = Taste::new();
        taste.insert(
            "T1".into(),
            Heard {
                title: "Dancing Queen".into(),
                artist: "ABBA".into(),
                playlists: vec!["NYE 2027".into(), "Old Faves".into()],
                ..Default::default()
            },
        );
        let read = vec![("NYE 2027".to_string(), Vec::new())];
        let added = from_export(&taste, &read);
        assert_eq!(added.len(), 1);
        assert_eq!(added[0].0, "Old Faves");
        assert_eq!(added[0].1[0].id.as_deref(), Some("T1"));
        assert_eq!(added[0].1[0].artists[0].name, "ABBA");
    }
}
