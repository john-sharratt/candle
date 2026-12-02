//! The decks' playlist (§6.2): *NYE Next*, a private Spotify playlist of the
//! signed-in person's that ZenJ keeps holding the next track, where
//! rekordbox's Spotify source shows it for the loader to load from its top.
//! Found by its name, or made, the first time it is stocked; a track with no
//! Spotify id is found by its ISRC.

use tokio::sync::OnceCell;

use super::api::Spotify;
use crate::music::Profile;

/// The playlist's name, as rekordbox lists it.
pub const NAME: &str = "NYE Next";
const DESCRIPTION: &str = "ZenJ's next track, for the decks";

/// *NYE Next*, kept through one person's Spotify.
pub struct Decks {
    spotify: Spotify,
    id: OnceCell<String>,
}

impl Decks {
    pub fn new(spotify: Spotify) -> Decks {
        Decks {
            spotify,
            id: OnceCell::new(),
        }
    }

    /// The playlist's id: found among the person's playlists by its name, or
    /// made.
    async fn id(&self) -> Result<&String, String> {
        self.id
            .get_or_try_init(|| async {
                let lists = self.spotify.playlists().await?;
                match lists.into_iter().find(|p| p.name == NAME) {
                    Some(p) => Ok(p.id),
                    None => Ok(self.spotify.make(NAME, DESCRIPTION).await?.id),
                }
            })
            .await
    }

    /// `track`'s Spotify id: its own, else the track Spotify has under its
    /// ISRC.
    async fn spotify_id(&self, track: &Profile) -> Result<String, String> {
        if let Some(id) = &track.spotify_id {
            return Ok(id.clone());
        }
        let isrc = track
            .isrc
            .as_deref()
            .ok_or_else(|| format!("{} has no Spotify id and no ISRC", track.title))?;
        self.spotify
            .by_isrc(isrc)
            .await?
            .and_then(|t| t.id)
            .ok_or_else(|| format!("Spotify has no track with ISRC {isrc} ({})", track.title))
    }

    /// *NYE Next* holding `track` alone.
    pub async fn stock(&self, track: &Profile) -> Result<(), String> {
        let id = self.spotify_id(track).await?;
        let list = self.id().await?;
        self.spotify.replace(list, &[id]).await
    }
}
