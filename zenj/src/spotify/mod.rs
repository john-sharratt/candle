//! Spotify, for taste, requests and the decks (§4.1, §4.5, §6.2): each
//! person's privacy export ([`export`]), the Web API ([`api`]), the request
//! playlist watched for what the phones add ([`requests`]), *NYE Next*,
//! kept holding the next track for the decks ([`decks`]), and every
//! playlist with its tracks, listed ([`listing`]), an ordered song list made
//! into one playlist ([`ordered`]), and what was added to the playlists since
//! a day, and by whom ([`recent`]).

pub mod api;
pub mod decks;
pub mod export;
pub mod listing;
pub mod ordered;
pub mod recent;
pub mod requests;

pub use api::Spotify;
pub use decks::Decks;
pub use requests::{Asked, Watch};
