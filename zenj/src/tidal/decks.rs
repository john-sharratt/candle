//! *NYE Next* on TIDAL (§6.2): ZenJ's own TIDAL playlist, made by the
//! library's sync and named in the library, kept holding the next track for
//! rekordbox's TIDAL source. A track with no TIDAL id is found by its ISRC.

use std::sync::Arc;

use super::api::Tidal;
use crate::music::Profile;

/// *NYE Next* on TIDAL, playlist `id`.
pub struct Decks {
    tidal: Arc<Tidal>,
    id: String,
}

impl Decks {
    pub fn new(tidal: Arc<Tidal>, id: String) -> Decks {
        Decks { tidal, id }
    }

    /// `track`'s TIDAL id: its own, else the first track TIDAL has under its
    /// ISRC.
    async fn tidal_id(&self, track: &Profile) -> Result<String, String> {
        if let Some(id) = &track.tidal_id {
            return Ok(id.clone());
        }
        let isrc = track
            .isrc
            .as_deref()
            .ok_or_else(|| format!("{} has no TIDAL id and no ISRC", track.title))?;
        self.tidal
            .by_isrc(isrc)
            .await?
            .into_iter()
            .next()
            .map(|t| t.id)
            .ok_or_else(|| format!("TIDAL has no track with ISRC {isrc} ({})", track.title))
    }

    /// *NYE Next* holding `track` alone.
    pub async fn stock(&self, track: &Profile) -> Result<(), String> {
        let id = self.tidal_id(track).await?;
        let items = self.tidal.items(&self.id).await?;
        if !items.is_empty() {
            self.tidal.remove(&self.id, &items).await?;
        }
        self.tidal.add(&self.id, &[id], None).await
    }
}
