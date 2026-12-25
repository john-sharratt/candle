//! *NYE Next* (§6.2): the playlist holding the next track, which the
//! conductor loads from its top — kept on each service a person is signed in
//! to, Spotify ([`spotify::decks`]) and TIDAL ([`tidal::decks`]), so the
//! decks can play from either source; which one rekordbox's browser shows is
//! the config's (`rekordbox.source`).
//!
//! [`spotify::decks`]: crate::spotify::decks
//! [`tidal::decks`]: crate::tidal::decks

use serde::Deserialize;

use crate::music::Profile;
use crate::spotify::Decks as SpotifyDecks;
use crate::tidal::decks::Decks as TidalDecks;

/// The playlist's name, on every service, as rekordbox lists it.
pub const NAME: &str = "NYE Next";

/// The service rekordbox's browser takes *NYE Next* from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    Spotify,
    Tidal,
}

impl Source {
    /// The service `s` names, as the tools and the config do.
    pub fn parse(s: &str) -> Option<Source> {
        [Source::Spotify, Source::Tidal]
            .into_iter()
            .find(|x| x.name().eq_ignore_ascii_case(s.trim()))
    }

    /// Its name as rekordbox's browser shows it.
    pub fn name(self) -> &'static str {
        match self {
            Source::Spotify => "Spotify",
            Source::Tidal => "TIDAL",
        }
    }
}

/// *NYE Next* on each service signed in.
#[derive(Default)]
pub struct Next {
    pub spotify: Option<SpotifyDecks>,
    pub tidal: Option<TidalDecks>,
}

impl Next {
    /// *NYE Next* holding `track` alone on every service it is kept on; what
    /// failed, each with its service.
    pub async fn stock(&self, track: &Profile) -> Vec<String> {
        let mut failed = Vec::new();
        if let Some(s) = &self.spotify {
            if let Err(e) = s.stock(track).await {
                failed.push(format!("Spotify: {e}"));
            }
        }
        if let Some(t) = &self.tidal {
            if let Err(e) = t.stock(track).await {
                failed.push(format!("TIDAL: {e}"));
            }
        }
        failed
    }

    /// Whether it is kept anywhere.
    pub fn kept(&self) -> bool {
        self.spotify.is_some() || self.tidal.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    /// **Kept nowhere, stocking does nothing and fails nothing**.
    #[tokio::test]
    async fn kept_nowhere_stocks_nothing() {
        let n = Next::default();
        assert!(!n.kept());
        assert!(n.stock(&club("a", 128.0, "8A", 0.6)).await.is_empty());
    }

    /// **The source reads from the config by its name**, Spotify unless said.
    #[test]
    fn the_source_reads_by_its_name() {
        let s: Source = serde_yaml::from_str("tidal").unwrap();
        assert_eq!((s, s.name()), (Source::Tidal, "TIDAL"));
        assert_eq!(Source::default().name(), "Spotify");
        assert_eq!(Source::parse("Tidal"), Some(Source::Tidal));
        assert_eq!(Source::parse("apple"), None);
    }
}
