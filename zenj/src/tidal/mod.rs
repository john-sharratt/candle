//! TIDAL, the audio (§4.1): the API v2 client that finds tracks and keeps
//! ZenJ's playlists, which rekordbox shows in its TIDAL tree ([`api`]), and
//! *NYE Next* there, kept holding the next track for the decks ([`decks`]).

pub mod api;
pub mod decks;

pub use api::{Item, Tidal, Track};
