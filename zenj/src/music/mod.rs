//! What a track is: its key on the Camelot wheel ([`key`]), what it is by
//! name ([`named`]), its profile
//! — grid, phrases, cues, energy, whose it is ([`track`]) — what it sounds
//! like beat by beat ([`sound`]), and how its sections feel ([`feel`]).

pub mod feel;
pub mod key;
pub mod named;
pub mod sound;
pub mod track;

pub use key::{Camelot, KeyFit};
pub use sound::Sound;
pub use track::{Grid, HotCue, Liked, Phrase, PhraseKind, Profile, TrackId};
