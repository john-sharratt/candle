//! Spotify streams' analysis (§4.1, step 5): rekordbox keeps a Spotify
//! stream's title and artist encrypted in its library row, or blank, so a row
//! matches no track by name; its analysis files name the stream in their path
//! tag, `spotify:track:<id>` (BlackWorld, 2026-12-23). So the analysis folder
//! is walked for them, and each stream's id is resolved to
//! the library track it is: the track's own Spotify id, an alias found
//! before, or — rekordbox and Spotify's Web API can give one recording
//! different ids — the track Spotify gives for that id, by its ISRC, else by
//! title and artist. A resolved alias is kept in the library, so a deck
//! streaming by it is named too (`deck::known`).

use std::fs;
use std::future::Future;
use std::path::Path;

use super::matching::same_song;
use super::store::Library;
use super::sync::{land, Analysed};
use crate::music::TrackId;
use crate::next::Source;
use crate::rekordbox::anlz::parse;
use crate::spotify::api::Track;
use crate::spotify::Spotify;

/// What rekordbox names a stream by, before its id: Spotify's, and TIDAL's.
const SERVICES: [&str; 2] = ["spotify:track:", "tidal:tracks:"];
/// The file of each analysis that carries its track's path.
const DAT: &str = "ANLZ0000.DAT";

/// Something that gives the Spotify track for an id.
pub trait Lookup {
    fn track(&self, id: &str) -> impl Future<Output = Result<Track, String>>;
}

impl Lookup for Spotify {
    fn track(&self, id: &str) -> impl Future<Output = Result<Track, String>> {
        Spotify::track(self, id)
    }
}

/// The id of the stream a path names, `spotify:track:<id>` or
/// `tidal:tracks:<id>`, after any prefix
/// rekordbox puts before it (`?/`).
pub fn stream_id(path: &str) -> Option<&str> {
    let after = |s: &&str| Some(path.find(*s)? + s.len());
    let at = SERVICES.iter().find_map(after)?;
    Some(&path[at..]).filter(|id| !id.is_empty())
}

/// The service whose stream a path names; none for a file's.
pub fn service_of(path: &str) -> Option<Source> {
    let at = SERVICES.iter().position(|s| path.contains(s))?;
    Some([Source::Spotify, Source::Tidal][at])
}

/// Whether a stream's id is TIDAL's, which are numbers; Spotify's are 22
/// letters and digits.
pub fn is_tidal(id: &str) -> bool {
    id.len() < 22 && id.chars().all(|c| c.is_ascii_digit())
}

/// Every stream's analysis under `share`: its id as rekordbox
/// streams it, and its analysis file as rekordbox names one
/// (`/PIONEER/USBANLZ/…/ANLZ0000.DAT`), sorted by file.
pub fn found(share: &Path) -> Vec<(String, String)> {
    let root = share.join("PIONEER").join("USBANLZ");
    let mut out = Vec::new();
    let mut dirs = vec![root.clone()];
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                dirs.push(p);
                continue;
            }
            if p.file_name().and_then(|n| n.to_str()) != Some(DAT) {
                continue;
            }
            let Some(id) = fs::read(&p)
                .ok()
                .and_then(|b| parse(&b).ok())
                .and_then(|a| a.path)
                .and_then(|path| stream_id(&path).map(str::to_string))
            else {
                continue;
            };
            let Ok(rel) = p.strip_prefix(share) else {
                continue;
            };
            let rel = format!("/{}", rel.to_string_lossy().replace('\\', "/"));
            out.push((id, rel));
        }
    }
    out.sort_by(|a, b| a.1.cmp(&b.1));
    out
}

/// The library track the stream `id` is: by its own Spotify id or an alias,
/// else by asking `look` for the track and matching its ISRC, then its title
/// and artist.
pub async fn resolve<L: Lookup>(
    lib: &Library,
    id: &str,
    look: Option<&L>,
) -> Result<TrackId, String> {
    if let Some((t, _)) = lib.by_spotify(id) {
        return Ok(t);
    }
    let look = look.ok_or("no one is signed in to Spotify to ask what it is")?;
    let t = look.track(id).await?;
    let artists = t
        .artists
        .iter()
        .map(|a| a.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let by_isrc = t.external_ids.isrc.as_deref().and_then(|isrc| {
        lib.tracks
            .iter()
            .find(|p| p.isrc.as_deref() == Some(isrc))
            .map(|p| p.id.clone())
    });
    by_isrc
        .or_else(|| {
            let mut hits = lib
                .tracks
                .iter()
                .filter(|p| same_song(&t.name, &artists, &p.title, &p.artists));
            let one = hits.next()?;
            hits.next().is_none().then(|| one.id.clone())
        })
        .ok_or_else(|| format!("{artists} — {} is not in the library", t.name))
}

/// Every Spotify stream rekordbox has analysed, under `share`, landed on its
/// library track and its alias kept; what came of it.
pub async fn analyse_streams<L: Lookup>(
    lib: &mut Library,
    share: &Path,
    look: Option<&L>,
    people: &[String],
) -> Analysed {
    let mut out = Analysed::default();
    for (id, rel) in found(share).into_iter().filter(|(id, _)| !is_tidal(id)) {
        let track = match resolve(lib, &id, look).await {
            Ok(t) => t,
            Err(why) => {
                out.waiting.push(format!("stream {id}: {why}"));
                continue;
            }
        };
        let own = lib
            .get(&track)
            .is_some_and(|p| p.spotify_id.as_deref() == Some(&id));
        if !own {
            lib.aliases.insert(id.clone(), track.clone());
        }
        match land(lib, &track, &rel, None, None, share, people) {
            Ok(()) => out.analysed += 1,
            Err(e) => out.failed.push(e),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::music::track::fixture::club;
    use crate::rekordbox::analysis::file;
    use crate::rekordbox::anlz::build;
    use crate::spotify::api::{Artist, ExternalIds};

    /// Spotify as a map of ids to tracks.
    struct Fake(HashMap<String, Track>);

    impl Lookup for Fake {
        async fn track(&self, id: &str) -> Result<Track, String> {
            self.0.get(id).cloned().ok_or_else(|| format!("{id}: 404"))
        }
    }

    fn track(name: &str, artist: &str, isrc: Option<&str>) -> Track {
        Track {
            id: None,
            name: name.into(),
            artists: vec![Artist {
                name: artist.into(),
            }],
            duration_ms: 0,
            external_ids: ExternalIds {
                isrc: isrc.map(str::to_string),
            },
            album: Default::default(),
        }
    }

    /// An analysis file at `rel` under `share` whose path tag is `path`.
    fn write(share: &Path, rel: &str, path: &str) {
        let dat = file(share, rel);
        fs::create_dir_all(dat.parent().unwrap()).unwrap();
        fs::write(
            &dat,
            build::file(&[
                build::path(path),
                build::grid(&[(1, 12800, 0), (2, 12800, 469)]),
            ]),
        )
        .unwrap();
    }

    #[test]
    fn a_path_tag_names_its_stream() {
        assert_eq!(stream_id("?/spotify:track:05y9EY"), Some("05y9EY"));
        assert_eq!(stream_id("spotify:track:43r2"), Some("43r2"));
        assert_eq!(stream_id("C:/Music/a.mp3"), None);
        assert_eq!(stream_id("tidal:tracks:48503967"), Some("48503967"));
        assert!(is_tidal("48503967") && !is_tidal("43r2SAjisIVS2gcTwwWD8N"));
        assert_eq!(service_of("?/spotify:track:43r2"), Some(Source::Spotify));
        assert_eq!(service_of("?/tidal:tracks:485"), Some(Source::Tidal));
        assert_eq!(service_of("D:/music/a.flac"), None);
        assert_eq!(stream_id("spotify:track:"), None);
    }

    /// **Each stream's analysis lands on its library track**: by the track's
    /// own Spotify id; by the ISRC Spotify gives for rekordbox's other id,
    /// kept as an alias; a stream of a song not in the library waits, and a
    /// file that is no stream is not walked into.
    #[test]
    fn each_streams_analysis_lands_on_its_track() {
        let dir = tempfile::tempdir().unwrap();
        let share = dir.path();
        write(
            share,
            "/PIONEER/USBANLZ/1/a/ANLZ0000.DAT",
            "?/spotify:track:43r2",
        );
        write(
            share,
            "/PIONEER/USBANLZ/2/b/ANLZ0000.DAT",
            "?/spotify:track:05y9EY",
        );
        write(
            share,
            "/PIONEER/USBANLZ/3/c/ANLZ0000.DAT",
            "?/spotify:track:zzz",
        );
        write(share, "/PIONEER/USBANLZ/4/d/ANLZ0000.DAT", "C:/Music/a.mp3");
        let mut pact = club("USUG12305365", 120.0, "8A", 0.5);
        pact.spotify_id = Some("43r2".into());
        let mut voices = club("USUG12500914", 120.0, "8A", 0.5);
        voices.isrc = Some("USUG12500914".into());
        voices.spotify_id = Some("7pS1ts9".into());
        let mut lib = Library::new(vec![pact, voices]);
        let spotify = Fake(HashMap::from([
            (
                "05y9EY".to_string(),
                track("Voices In My Head", "Anyma", Some("USUG12500914")),
            ),
            ("zzz".to_string(), track("Elsewhere", "Nobody", None)),
        ]));
        let r = pollster::block_on(analyse_streams(
            &mut lib,
            share,
            Some(&spotify),
            &["john".to_string()],
        ));
        assert_eq!(r.analysed, 2);
        assert_eq!(
            r.waiting,
            vec!["stream zzz: Nobody — Elsewhere is not in the library".to_string()]
        );
        assert!(r.failed.is_empty());
        let voices = lib.get(&TrackId("USUG12500914".into())).unwrap();
        assert_eq!(voices.grid.bpm, 128.0);
        assert_eq!(
            voices.anlz.as_deref(),
            Some("/PIONEER/USBANLZ/2/b/ANLZ0000.DAT")
        );
        assert_eq!(
            lib.aliases.get("05y9EY"),
            Some(&TrackId("USUG12500914".into()))
        );
        assert!(!lib.aliases.contains_key("43r2"), "its own id: no alias");
        assert_eq!(
            lib.by_spotify("05y9EY").map(|(id, _)| id.0),
            Some("USUG12500914".into())
        );
    }

    /// **With no one signed in to ask, a stream rekordbox knows by another id
    /// waits**, rather than being guessed.
    #[test]
    fn without_spotify_an_unknown_id_waits() {
        let lib = Library::new(Vec::new());
        assert_eq!(
            pollster::block_on(resolve::<Fake>(&lib, "05y9EY", None)),
            Err("no one is signed in to Spotify to ask what it is".into())
        );
    }
}
