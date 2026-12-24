//! The Spotify Web API as ZenJ uses it, in development mode (§4.1): the
//! signed-in person's playlists and liked tracks, a playlist's items when its
//! `snapshot_id` moved, and a track by id for its ISRC; and the playlist
//! ZenJ keeps for the decks (§6.2), made once and its items replaced, with a
//! track found by its ISRC. Responses page at 50 (`next`). Playlists' items
//! are at `/items`, as the API has named them since February 2026.

use std::time::Duration;

use reqwest::header::RETRY_AFTER;
use reqwest::Response;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};

use crate::oauth::Account;

pub const API: &str = "https://api.spotify.com/v1";
/// The most tracks one call puts in a playlist.
pub const PER_CALL: usize = 100;

/// A field Spotify may send as `null` — a local file's or a removed track's
/// name, a long-gone adder's id — read as its empty value.
fn or_empty<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Artist {
    #[serde(default, deserialize_with = "or_empty")]
    pub name: String,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct ExternalIds {
    #[serde(default)]
    pub isrc: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Album {
    #[serde(default)]
    pub release_date: Option<String>,
}

/// A track object.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Track {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, deserialize_with = "or_empty")]
    pub name: String,
    #[serde(default, deserialize_with = "or_empty")]
    pub artists: Vec<Artist>,
    #[serde(default, deserialize_with = "or_empty")]
    pub duration_ms: u64,
    #[serde(default, deserialize_with = "or_empty")]
    pub external_ids: ExternalIds,
    #[serde(default, deserialize_with = "or_empty")]
    pub album: Album,
}

impl Track {
    /// The year its album came out.
    pub fn year(&self) -> Option<u16> {
        self.album.release_date.as_deref()?.get(..4)?.parse().ok()
    }

    /// It in a line: its id, artists and title, length and year.
    pub fn said(&self) -> String {
        let artists: Vec<&str> = self.artists.iter().map(|a| a.name.as_str()).collect();
        let seconds = self.duration_ms / 1000;
        format!(
            "{}\t{} — {}\t{}:{:02}\t{}",
            self.id.as_deref().unwrap_or("-"),
            artists.join(", "),
            self.name,
            seconds / 60,
            seconds % 60,
            self.year().map_or("-".into(), |y| y.to_string()),
        )
    }

    /// The track a line of [`Self::said`] says, its length to the second;
    /// none of any other line.
    pub fn heard(line: &str) -> Option<Track> {
        let mut parts = line.trim_end().split('\t');
        let id = parts.next().filter(|id| *id != "-")?;
        let (artists, name) = parts.next()?.split_once(" — ")?;
        let (minutes, seconds) = parts.next()?.split_once(':')?;
        let seconds = minutes.parse::<u64>().ok()? * 60 + seconds.parse::<u64>().ok()?;
        Some(Track {
            id: Some(id.to_string()),
            name: name.to_string(),
            artists: artists
                .split(", ")
                .map(|a| Artist {
                    name: a.to_string(),
                })
                .collect(),
            duration_ms: seconds * 1000,
            external_ids: ExternalIds::default(),
            album: Album {
                release_date: parts.next().filter(|y| *y != "-").map(str::to_string),
            },
        })
    }
}

/// Whether a track plays in the signed-in person's country.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Playable {
    #[serde(default)]
    is_playable: Option<bool>,
    #[serde(default)]
    restrictions: Option<Restriction>,
}

/// Why a track does not play: `market`, `product` or `explicit`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Restriction {
    #[serde(default, deserialize_with = "or_empty")]
    reason: String,
}

impl Playable {
    /// It said in words, for a list.
    pub fn said(&self) -> String {
        let why = self.restrictions.as_ref().map(|r| r.reason.as_str());
        match (self.is_playable, why) {
            (Some(true), _) => "plays".into(),
            (Some(false), Some(why)) => format!("does not play ({why})"),
            (Some(false), None) => "does not play".into(),
            (None, _) => "Spotify does not say whether it plays".into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct User {
    #[serde(default, deserialize_with = "or_empty")]
    pub id: String,
    #[serde(default)]
    pub display_name: Option<String>,
}

/// One playlist item: the track, who added it and when.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Item {
    #[serde(default, alias = "item")]
    pub track: Option<Track>,
    #[serde(default)]
    pub added_at: Option<String>,
    #[serde(default)]
    pub added_by: Option<User>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Playlist {
    pub id: String,
    pub name: String,
    pub snapshot_id: String,
    #[serde(default)]
    pub owner: Option<User>,
    #[serde(default)]
    pub collaborative: bool,
}

impl Playlist {
    /// Whether a development-mode app may read its items for the user `me`:
    /// only a playlist the user owns or collaborates on — Spotify's own and
    /// other people's answer 403 (BlackWorld, 2026-12-03).
    pub fn readable_by(&self, me: &str) -> bool {
        self.collaborative || self.owner.as_ref().is_some_and(|o| o.id == me)
    }
}

/// A saved track.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Saved {
    pub track: Track,
}

#[derive(Debug, Deserialize)]
struct Page<T> {
    items: Vec<T>,
    #[serde(default)]
    next: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Snapshot {
    snapshot_id: String,
}

/// A search's tracks.
#[derive(Debug, Deserialize)]
struct Found {
    tracks: Page<Track>,
}

/// The address of a search for tracks, asking `with`.
fn search(with: &[(&str, &str)]) -> Result<String, String> {
    let url = reqwest::Url::parse_with_params(&format!("{API}/search?type=track"), with);
    url.map(String::from).map_err(|e| e.to_string())
}

/// The body that makes a private playlist.
pub fn new_playlist(name: &str, description: &str) -> serde_json::Value {
    serde_json::json!({"name": name, "description": description, "public": false})
}

/// The body that names tracks `ids` by their URIs.
pub fn uris(ids: &[String]) -> serde_json::Value {
    let uris: Vec<String> = ids.iter().map(|id| format!("spotify:track:{id}")).collect();
    serde_json::json!({ "uris": uris })
}

/// What an error says of the wait Spotify asks for: `retry after <n>s: `
/// when a refusal carries `Retry-After`, read back by [`asked_wait`].
fn retry_after(res: &Response) -> String {
    res.headers()
        .get(RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|s| format!("retry after {s}s: "))
        .unwrap_or_default()
}

/// The wait an error from this API says Spotify asked for, if it said one.
pub fn asked_wait(err: &str) -> Option<Duration> {
    let (_, rest) = err.split_once("retry after ")?;
    let (secs, _) = rest.split_once("s: ")?;
    secs.parse().ok().map(Duration::from_secs)
}

/// One person's Spotify.
pub struct Spotify {
    pub account: Account,
    http: reqwest::Client,
}

impl Spotify {
    pub fn new(account: Account) -> Spotify {
        Spotify {
            account,
            http: reqwest::Client::new(),
        }
    }

    async fn get<T: DeserializeOwned>(&self, url: &str) -> Result<T, String> {
        let token = self.account.access().await?;
        let res = self
            .http
            .get(url)
            .bearer_auth(token)
            .send()
            .await
            .map_err(|e| format!("{url}: {e}"))?;
        let status = res.status();
        let wait = retry_after(&res);
        let text = res.text().await.map_err(|e| e.to_string())?;
        if !status.is_success() {
            return Err(format!("{url}: {status}: {wait}{text}"));
        }
        serde_json::from_str(&text).map_err(|e| format!("{url}: {e}"))
    }

    /// `body` sent to `url` by `method`; the answer read when there is one.
    async fn send(
        &self,
        method: reqwest::Method,
        url: &str,
        body: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let token = self.account.access().await?;
        let res = self
            .http
            .request(method, url)
            .bearer_auth(token)
            .json(body)
            .send()
            .await
            .map_err(|e| format!("{url}: {e}"))?;
        let status = res.status();
        let wait = retry_after(&res);
        let text = res.text().await.map_err(|e| e.to_string())?;
        if !status.is_success() {
            return Err(format!("{url}: {status}: {wait}{text}"));
        }
        match text.trim().is_empty() {
            true => Ok(serde_json::Value::Null),
            false => serde_json::from_str(&text).map_err(|e| format!("{url}: {e}")),
        }
    }

    /// A new private playlist of the signed-in person's, named `name`.
    pub async fn make(&self, name: &str, description: &str) -> Result<Playlist, String> {
        let made = self
            .send(
                reqwest::Method::POST,
                &format!("{API}/me/playlists"),
                &new_playlist(name, description),
            )
            .await?;
        serde_json::from_value(made).map_err(|e| format!("a new playlist: {e}"))
    }

    /// `playlist` renamed `name`.
    pub async fn rename(&self, playlist: &str, name: &str) -> Result<(), String> {
        self.send(
            reqwest::Method::PUT,
            &format!("{API}/playlists/{playlist}"),
            &serde_json::json!({ "name": name }),
        )
        .await
        .map(|_| ())
    }

    /// `playlist`'s items replaced by the tracks `ids`, in order (at most
    /// 100).
    pub async fn replace(&self, playlist: &str, ids: &[String]) -> Result<(), String> {
        self.send(
            reqwest::Method::PUT,
            &format!("{API}/playlists/{playlist}/items"),
            &uris(ids),
        )
        .await
        .map(|_| ())
    }

    /// The tracks `ids` added at the end of `playlist`'s items (at most 100).
    pub async fn add(&self, playlist: &str, ids: &[String]) -> Result<(), String> {
        self.send(
            reqwest::Method::POST,
            &format!("{API}/playlists/{playlist}/items"),
            &uris(ids),
        )
        .await
        .map(|_| ())
    }

    /// `playlist`'s items made exactly `ids`, in order, however many: the
    /// first hundred replace what is there, the rest are added a hundred at
    /// a time.
    pub async fn set(&self, playlist: &str, ids: &[String]) -> Result<(), String> {
        let mut chunks = ids.chunks(PER_CALL);
        self.replace(playlist, chunks.next().unwrap_or(&[])).await?;
        for chunk in chunks {
            self.add(playlist, chunk).await?;
        }
        Ok(())
    }

    /// The track with ISRC `isrc`, if Spotify has one.
    pub async fn by_isrc(&self, isrc: &str) -> Result<Option<Track>, String> {
        let found: Found = self
            .get(&format!("{API}/search?type=track&limit=1&q=isrc:{isrc}"))
            .await?;
        Ok(found.tracks.items.into_iter().next())
    }

    /// The first track Spotify's search gives for `query`, if any.
    pub async fn find(&self, query: &str) -> Result<Option<Track>, String> {
        let found: Found = self.get(&search(&[("limit", "1"), ("q", query)])?).await?;
        Ok(found.tracks.items.into_iter().next())
    }

    /// The ten tracks Spotify's search gives first for `query`, the most a
    /// development-mode app is given. Asking for those of the person's
    /// country alone needs a scope ZenJ has not got: [`Spotify::playable`]
    /// says it of one track.
    pub async fn hits(&self, query: &str) -> Result<Vec<Track>, String> {
        let asked = [("limit", "10"), ("q", query)];
        let found: Found = self.get(&search(&asked)?).await?;
        Ok(found.tracks.items)
    }

    async fn all<T: DeserializeOwned>(&self, first: String) -> Result<Vec<T>, String> {
        let mut out = Vec::new();
        let mut next = Some(first);
        while let Some(url) = next {
            let page: Page<T> = self.get(&url).await?;
            out.extend(page.items);
            next = page.next;
        }
        Ok(out)
    }

    pub async fn me(&self) -> Result<User, String> {
        self.get(&format!("{API}/me")).await
    }

    pub async fn playlists(&self) -> Result<Vec<Playlist>, String> {
        self.all(format!("{API}/me/playlists?limit=50")).await
    }

    pub async fn liked(&self) -> Result<Vec<Saved>, String> {
        self.all(format!("{API}/me/tracks?limit=50")).await
    }

    /// The playlist's snapshot: it moves whenever the playlist changes.
    pub async fn snapshot(&self, playlist: &str) -> Result<String, String> {
        let s: Snapshot = self
            .get(&format!("{API}/playlists/{playlist}?fields=snapshot_id"))
            .await?;
        Ok(s.snapshot_id)
    }

    pub async fn items(&self, playlist: &str) -> Result<Vec<Item>, String> {
        self.all(format!("{API}/playlists/{playlist}/items?limit=50"))
            .await
    }

    /// The track with `id`. Spotify refuses a development-mode app its
    /// lookup of several at once (BlackWorld, 2026-12-03), so one at a time.
    pub async fn track(&self, id: &str) -> Result<Track, String> {
        self.get(&format!("{API}/tracks/{id}")).await
    }

    /// Whether the track with `id` plays where the signed-in person is.
    pub async fn playable(&self, id: &str) -> Result<Playable, String> {
        self.get(&format!("{API}/tracks/{id}?market=from_token"))
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only the person's own and collaborative playlists are read**: one
    /// of Spotify's own (*This Is …*) and one another person made answer 403
    /// to a development-mode app, and a playlist with no owner said is not
    /// taken for the person's.
    #[test]
    fn only_own_and_collaborative_playlists_are_read() {
        let page: Page<Playlist> = serde_json::from_str(
            r#"{"items": [
                {"id": "1", "name": "NYE 2027", "snapshot_id": "s", "collaborative": false,
                 "owner": {"id": "john"}},
                {"id": "2", "name": "This Is Nicki Minaj", "snapshot_id": "s",
                 "collaborative": false, "owner": {"id": "spotify"}},
                {"id": "3", "name": "Party", "snapshot_id": "s", "collaborative": true,
                 "owner": {"id": "yen"}},
                {"id": "4", "name": "Bare", "snapshot_id": "s"}
            ], "next": null}"#,
        )
        .unwrap();
        let read: Vec<&str> = page
            .items
            .iter()
            .filter(|p| p.readable_by("john"))
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(read, ["NYE 2027", "Party"]);
    }

    /// **A playlist item reads under either name** the API has given its
    /// track — `track`, or `item` on the `/items` path — and a removed one
    /// as none.
    #[test]
    fn items_read_their_track() {
        let page: Page<Item> = serde_json::from_str(
            r#"{"items": [
                {"added_at": "2026-12-31T22:01:00Z", "added_by": {"id": "yen"},
                 "item": {"id": "T1", "name": "Dancing Queen", "artists": [{"name": "ABBA"}],
                          "duration_ms": 230000, "external_ids": {"isrc": "SEAYD7601020"},
                          "album": {"release_date": "1976-08-16"}}},
                {"added_at": "2026-12-31T22:02:00Z", "track": {"id": "T2", "name": "x"}},
                {"added_at": "2026-12-31T22:03:00Z", "track": null}
            ], "next": null}"#,
        )
        .unwrap();
        let t = page.items[0].track.as_ref().unwrap();
        assert_eq!(t.external_ids.isrc.as_deref(), Some("SEAYD7601020"));
        assert_eq!(t.year(), Some(1976));
        assert_eq!(page.items[0].added_by.as_ref().unwrap().id, "yen");
        assert_eq!(
            page.items[1].track.as_ref().unwrap().id.as_deref(),
            Some("T2")
        );
        assert_eq!(page.items[2].track, None);
        assert_eq!(page.next, None);
    }

    /// **Nulls where strings belong read as empty**, as a playlist of John's
    /// held on BlackWorld: a local file's track with no id, null artist and
    /// album fields, an adder with no id. The page reads; the track has no
    /// id, so taste leaves it out.
    #[test]
    fn nulls_where_strings_belong_read_as_empty() {
        let page: Page<Item> = serde_json::from_str(
            r#"{"items": [
                {"added_at": null, "added_by": {"id": null},
                 "track": {"id": null, "name": null, "is_local": true,
                           "artists": [{"name": null}], "duration_ms": null,
                           "external_ids": null, "album": null}}
            ], "next": null}"#,
        )
        .unwrap();
        let t = page.items[0].track.as_ref().unwrap();
        assert_eq!((t.id.as_deref(), t.name.as_str()), (None, ""));
        assert_eq!(t.artists[0].name, "");
        assert_eq!((t.duration_ms, t.year()), (0, None));
        assert_eq!(page.items[0].added_by.as_ref().unwrap().id, "");
    }

    /// **A track says whether it plays, and why not**, and that it does not
    /// say when it does not.
    #[test]
    fn a_track_says_whether_it_plays() {
        let said = |json: &str| serde_json::from_str::<Playable>(json).unwrap().said();
        assert_eq!(said(r#"{"id": "T1", "is_playable": true}"#), "plays");
        assert_eq!(
            said(r#"{"is_playable": false, "restrictions": {"reason": "market"}}"#),
            "does not play (market)"
        );
        assert_eq!(said(r#"{"is_playable": false}"#), "does not play");
        assert_eq!(
            said(r#"{"id": "T1"}"#),
            "Spotify does not say whether it plays"
        );
    }

    /// **A search's track is said in a line**, and is asked for by its words.
    #[test]
    fn a_searchs_track_is_said_in_a_line() {
        let found: Found = serde_json::from_str(
            r#"{"tracks": {"items": [
                {"id": "T1", "name": "Lift - Darren Porter Remix", "duration_ms": 425999,
                 "artists": [{"name": "Sean Tyas"}, {"name": "Darren Porter"}],
                 "album": {"release_date": "2014-05-01"}}], "next": null}}"#,
        )
        .unwrap();
        assert_eq!(
            found.tracks.items[0].said(),
            "T1\tSean Tyas, Darren Porter — Lift - Darren Porter Remix\t7:05\t2014"
        );
        assert_eq!(
            search(&[("limit", "10"), ("q", "Tiësto & co")]).unwrap(),
            "https://api.spotify.com/v1/search?type=track&limit=10&q=Ti%C3%ABsto+%26+co"
        );
    }

    /// **A search's line reads back as its track**, and a line of anything
    /// else as none.
    #[test]
    fn a_searchs_line_reads_back() {
        let line = "T1\tSean Tyas, Darren Porter — Lift - Darren Porter Remix\t7:05\t2014";
        let t = Track::heard(line).unwrap();
        assert_eq!(t.said(), line);
        assert_eq!((t.artists.len(), t.duration_ms), (2, 425_000));
        let undated = "T1\tA — B\t0:59\t-";
        assert_eq!(Track::heard(undated).unwrap().said(), undated);
        for other in ["# Sean Tyas Lift", "T1\tplays", "-\tA — B\t0:59\t2014", ""] {
            assert_eq!(Track::heard(other), None, "{other}");
        }
    }

    /// **The decks' playlist is written as the API reads it**: a private
    /// playlist, its tracks by URI; a search's first track.
    #[test]
    fn the_decks_playlist_is_written_as_the_api_reads_it() {
        assert_eq!(
            new_playlist("NYE Next", "ZenJ's next tracks").to_string(),
            r#"{"name":"NYE Next","description":"ZenJ's next tracks","public":false}"#
        );
        assert_eq!(
            uris(&["T1".into(), "T2".into()]).to_string(),
            r#"{"uris":["spotify:track:T1","spotify:track:T2"]}"#
        );
        let f: Found = serde_json::from_str(
            r#"{"tracks": {"items": [{"id": "T9", "name": "x"}], "next": null}}"#,
        )
        .unwrap();
        assert_eq!(f.tracks.items[0].id.as_deref(), Some("T9"));
    }
}
