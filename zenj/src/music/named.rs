//! What a song is, by name (`kb/nye/genres.yaml`): the night's songs whose
//! stage names two kinds of music, each filed under the one it is. It is part
//! of the build, so a song is the same music on every machine.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use super::Profile;
use crate::library::matching::normal;

const GENRES: &str = include_str!("../../kb/nye/genres.yaml");

fn letters(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Each song's genre by its first artist and title, as letters and digits:
/// its whole title, and its normal one where every mix filed is of one genre.
struct Named {
    exact: HashMap<String, &'static str>,
    normal: HashMap<String, Option<&'static str>>,
}

fn key(artist: &str, title: &str) -> String {
    format!("{}|{}", letters(artist), letters(title))
}

fn named() -> &'static Named {
    static NAMED: OnceLock<Named> = OnceLock::new();
    NAMED.get_or_init(|| {
        let filed: BTreeMap<&'static str, Vec<String>> =
            serde_yaml::from_str(GENRES).expect("genres.yaml is part of the build and tested");
        let mut out = Named {
            exact: HashMap::new(),
            normal: HashMap::new(),
        };
        for (genre, songs) in filed {
            for song in &songs {
                let (artists, title) = song.split_once(" – ").unwrap_or(("", song));
                let first = artists.split(", ").next().unwrap_or("");
                out.exact.insert(key(first, title), genre);
                out.normal
                    .entry(key(first, &normal(title)))
                    .and_modify(|g| *g = g.filter(|g| *g == genre))
                    .or_insert(Some(genre));
            }
        }
        out
    })
}

/// The genre `p` is filed under; `None` for a song that is not filed.
pub fn genre_named(p: &Profile) -> Option<&'static str> {
    let first = p.artists.first()?;
    let n = named();
    n.exact
        .get(&key(first, &p.title))
        .copied()
        .or_else(|| *n.normal.get(&key(first, &normal(&p.title)))?)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use effector_bridge::show::library::Genre;

    use super::*;
    use crate::ascent::Ranking;
    use crate::music::track::fixture::club;

    fn song(artists: &[&str], title: &str) -> Profile {
        let mut p = club("a", 128.0, "8A", 0.8);
        p.artists = artists.iter().map(|a| a.to_string()).collect();
        p.title = title.into();
        p
    }

    /// **A song is found under any of its mixes' names**, and one not filed
    /// is not.
    #[test]
    fn a_song_is_found_by_name() {
        assert_eq!(
            genre_named(&song(&["Diana Ross"], "Upside Down")),
            Some("disco")
        );
        assert_eq!(
            genre_named(&song(&["Anyma", "Rebūke"], "Syren - Extended Mix")),
            Some("techno")
        );
        assert_eq!(
            genre_named(&song(&["The Chemical Brothers", "Q-Tip"], "Galvanize")),
            Some("hip hop")
        );
        assert_eq!(genre_named(&song(&["Nobody"], "Upside Down")), None);
    }

    /// **Every song filed is one the night ranks, once, under a genre the
    /// lights know.**
    #[test]
    fn every_song_filed_is_ranked() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb/nye");
        let ranking = Ranking::load(&dir, "zenj/kb/nye").unwrap();
        let filed: BTreeMap<String, Vec<String>> = serde_yaml::from_str(GENRES).unwrap();
        let mut seen: Vec<&str> = Vec::new();
        for (genre, songs) in &filed {
            assert!(Genre::parse(genre).is_some(), "{genre}");
            for s in songs {
                assert!(
                    ranking.tracks().iter().any(|t| t.song == *s),
                    "{s} is not ranked"
                );
                assert!(!seen.contains(&s.as_str()), "{s} is filed twice");
                seen.push(s);
            }
        }
    }
}
