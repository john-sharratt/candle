//! The night's ranking, *NYE Ascent* (`docs/zenj.md` §5.2), and the question
//! Zen picks the next track from: the knowledge base checked in beside ZenJ
//! (`zenj/kb/nye`) read into a [`Ranking`], the night's [`shape`] in it and
//! where the night should be ([`pace`]), how each candidate sits against the
//! playing track ([`fit`]), the question itself and the knowledge-base
//! sections it names ([`question`]), and the request's body and Zen's answer
//! ([`pick`]); and when the night wants a change of colour ([`spice`]).
//!
//! What people want of the night is a file they write, `songs.yaml`
//! ([`songs`]): ZenJ reads whose each song is and its priority from it, and
//! `zenj ascent` works it into the ranking and the cards ([`place`]). What is
//! measured of each song — rekordbox's analysis ([`measured`]) and when it is
//! sung — is in `studied.json`, which ZenJ writes ([`studied`]), and goes on
//! the cards ([`heard`]).
//!
//! The question is pure and tested to the character.

pub mod agree;
pub mod ballads;
pub mod card;
pub mod fit;
pub mod heard;
pub mod listing;
pub mod measured;
pub mod pace;
pub mod pick;
pub mod place;
pub mod question;
pub mod ranking;
pub mod saved;
pub mod shape;
pub mod songs;
pub mod spice;
pub mod studied;

pub use ballads::Ballads;
pub use card::Voice;
pub use pace::{due, pace, Pace};
pub use pick::{read, Picked};
pub use question::{ask, Candidate, Promise, Question, Scene};
pub use ranking::{Ranked, Ranking};
pub use shape::Shape;
pub use songs::Priority;
pub use spice::{stands, Spice};
