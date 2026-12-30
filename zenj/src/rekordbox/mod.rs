//! rekordbox: its own records, read-only (§4.1, step 5) — the library
//! ([`masterdb`], its uncheckpointed changes laid over it by [`wal`],
//! decrypted by [`sqlcipher`]) and each track's analysis
//! ([`anlz`]), its grid, phrases and cues, read into what a profile needs
//! ([`analysis`]); any track a deck loads, read from those two
//! ([`collection`]); the application itself, opened and closed for the
//! house ([`process`], [`control`]) with the ZenJ port's mapping put in
//! first ([`mapping`]); and its executable read as code, where
//! the deck reader's globals are found in each release ([`binary`]), its
//! window pictured ([`shot`]), its screen read and clicked for what neither
//! MIDI nor its memory reaches ([`screen`]), and its preferences set while it
//! is closed ([`settings`]); its log read for the tracks Spotify refuses
//! ([`spotify_log`]); a playlist's songs loaded one by one to be analysed
//! ([`study`]); one routine at a time on its keys and screen
//! ([`hands_lock`]).

pub mod analysis;
pub mod anlz;
pub mod binary;
pub mod collection;
pub mod control;
pub mod hands_lock;
pub mod installed;
pub mod mapping;
pub mod masterdb;
pub mod mirror;
pub mod process;
pub mod scenario;
pub mod screen;
pub mod settings;
pub mod shot;
pub mod spotify_log;
pub mod sqlcipher;
pub mod study;
pub mod vocal;
pub mod wal;

pub use analysis::{analyse, Analysis};
pub use masterdb::Content;
