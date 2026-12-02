//! The crates on Spotify (§4.1), for a night whose decks play from Spotify:
//! each crate a private playlist of the signed-in person's, found by its
//! name or made, its items made exactly the library tracks filed in it — so
//! rekordbox's Spotify source lists them, to be analysed ahead of the night —
//! and *NYE Live*, Automix's playlist should ZenJ step down: the build and
//! peak crates.

use super::crates::{crates_of, ALL, BUILD, LIVE, PEAK};
use super::store::Library;
use crate::spotify::Spotify;

const DESCRIPTION: &str = "Filed by ZenJ for New Year's Eve";

/// Each playlist's name and the Spotify ids it holds, in the library's order:
/// every crate, then *NYE Live*.
pub fn wanted(lib: &Library, people: &[String]) -> Vec<(&'static str, Vec<String>)> {
    let ids = |keep: &dyn Fn(&[&str]) -> bool| -> Vec<String> {
        lib.tracks
            .iter()
            .filter(|t| keep(&crates_of(t, people)))
            .filter_map(|t| t.spotify_id.clone())
            .collect()
    };
    let mut out: Vec<(&'static str, Vec<String>)> = ALL
        .iter()
        .map(|name| (*name, ids(&|c: &[&str]| c.contains(name))))
        .collect();
    out.push((
        LIVE,
        ids(&|c: &[&str]| c.contains(&BUILD) || c.contains(&PEAK)),
    ));
    out
}

/// Every crate and *NYE Live* filed on `spotify`; each playlist's name and
/// how many tracks it holds.
pub async fn file(
    lib: &Library,
    spotify: &Spotify,
    people: &[String],
) -> Result<Vec<(&'static str, usize)>, String> {
    let have = spotify.playlists().await?;
    let mut filed = Vec::new();
    for (name, ids) in wanted(lib, people) {
        let id = match have.iter().find(|p| p.name == name) {
            Some(p) => p.id.clone(),
            None => spotify.make(name, DESCRIPTION).await?.id,
        };
        spotify.set(&id, &ids).await?;
        tracing::info!(
            crate_name = name,
            tracks = ids.len(),
            "library: crate filed on Spotify"
        );
        filed.push((name, ids.len()));
    }
    Ok(filed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    /// **Each crate holds the Spotify ids of the tracks filed in it, and
    /// *NYE Live* the build and peak crates'**; a track with no Spotify id is
    /// in none.
    #[test]
    fn each_crate_holds_its_tracks_spotify_ids() {
        let people = vec!["john".to_string()];
        let mut lib = Library::new(Vec::new());
        for (id, bpm, energy) in [("a", 124.0, 0.5), ("b", 128.0, 0.9), ("c", 100.0, 0.2)] {
            let mut t = club(id, bpm, "8A", energy);
            t.spotify_id = (id != "c").then(|| format!("sp-{id}"));
            lib.put(t);
        }
        let w = wanted(&lib, &people);
        assert_eq!(w.len(), ALL.len() + 1);
        assert_eq!(
            w.iter().map(|(n, _)| *n).collect::<Vec<_>>()[..ALL.len()],
            ALL
        );
        for t in &lib.tracks {
            let filed = crates_of(t, &people);
            let Some(sid) = &t.spotify_id else { continue };
            for (name, ids) in &w[..ALL.len()] {
                assert_eq!(ids.contains(sid), filed.contains(name), "{sid} in {name}");
            }
        }
        let every: usize = w.iter().map(|(_, ids)| ids.len()).sum();
        let filed_with_ids: usize = lib
            .tracks
            .iter()
            .filter(|t| t.spotify_id.is_some())
            .map(|t| crates_of(t, &people).len())
            .sum::<usize>();
        assert_eq!(
            every,
            filed_with_ids + w[ALL.len()].1.len(),
            "c, unnamed, in none"
        );
        let (live, live_ids) = &w[ALL.len()];
        assert_eq!(*live, LIVE);
        let want: Vec<String> = lib
            .tracks
            .iter()
            .filter(|t| {
                let c = crates_of(t, &people);
                c.contains(&BUILD) || c.contains(&PEAK)
            })
            .filter_map(|t| t.spotify_id.clone())
            .collect();
        assert_eq!(live_ids, &want);
    }
}
