//! The visual feed (§8): what the music looks like now, made from the decks
//! and heard by no microphone, so it is there with the stereo off. Each
//! playing track's low, mid and high, beat by beat from rekordbox's own
//! analysis of it ([`crate::music::sound`]), placed on the deck reader's beat
//! and let through as the mixer stands.
//!
//! | Module | |
//! |---|---|
//! | [`playing`] | the decks' tracks, looked up off the render thread |
//! | [`mix`] | what the room hears of them, through the mixer |
//! | [`hush`] | the black before a drop with no beat before it |
//! | [`moment`] | the section the music is in, how hard it hits, its key's colour and its genre |
//! | [`picked`] | the scenes picked for a song, by its parts |
//! | [`tone`] | the bands made into the samples the scenes read |
//!
//! The house's lights read the same things: each section of the map they are
//! given is as strong as it is here ([`crate::music::feel`]), its key's colour
//! is the same, and their reactions are the same mixer's moves
//! ([`crate::lights::react`]).

pub mod hush;
pub mod mix;
pub mod moment;
pub mod picked;
pub mod playing;
pub mod tone;
