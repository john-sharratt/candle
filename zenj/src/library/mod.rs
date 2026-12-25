//! The library (§4.1, §4.3): Spotify tracks matched to TIDAL ([`matching`]),
//! how much each person likes each ([`taste`]), its energy ([`energy`]), the
//! crates it is filed in ([`crates`]) and those crates on Spotify
//! ([`spotify_crates`]), what Zen knows of it ([`tags`]), the kept library
//! ([`store`]), and the passes that build it ahead of the night ([`sync`]),
//! a Spotify stream's analysis found by its file ([`streams`]), the night's
//! ranked songs filed without a sync ([`ranked`]), those songs as another
//! service has them ([`stand_ins`]), and the version of a song
//! another catalogue has ([`versions`]).

pub mod crates;
pub mod energy;
pub mod matching;
pub mod ranked;
pub mod spotify_crates;
pub mod stand_ins;
pub mod store;
pub mod streams;
pub mod sync;
pub mod tags;
pub mod taste;
pub mod versions;

pub use store::Library;
