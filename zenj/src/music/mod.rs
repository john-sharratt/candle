//! What a track is: its key on the Camelot wheel ([`key`]), its profile
//! — grid, phrases, cues, energy, whose it is ([`track`]) — and what it
//! sounds like beat by beat ([`sound`]).

pub mod key;
pub mod sound;
pub mod track;

pub use key::{Camelot, KeyFit};
pub use sound::Sound;
pub use track::{Grid, HotCue, Liked, Phrase, PhraseKind, Profile, TrackId};
