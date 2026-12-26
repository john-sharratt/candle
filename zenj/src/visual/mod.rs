//! The visual feed (§8): what the music looks like now, made from the decks
//! and heard by no microphone, so it is there with the stereo off. Each
//! playing track's low, mid and high, beat by beat from rekordbox's own
//! analysis of it ([`crate::music::sound`]), placed on the deck reader's beat
//! and let through as the mixer stands.
//!
//! | Module | |
//! |---|---|
//! | [`playing`] | the decks' tracks' sounds, looked up off the render thread |
//! | [`mix`] | what the room hears of them, through the mixer |
//! | [`tone`] | the bands made into the samples the scenes read |
//!
//! The house's lights read the same two things: each section of the map they
//! are given is as strong as its beats are ([`crate::lights::feed`]), and
//! their reactions are the same mixer's moves ([`crate::lights::react`]).

pub mod mix;
pub mod playing;
pub mod tone;
