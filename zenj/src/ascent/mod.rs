//! The night's ranking, *NYE Ascent* (`docs/zenj.md` §5.2), and the question
//! Zen picks the next track from: the knowledge base checked in beside ZenJ
//! (`zenj/kb/nye`) read into a [`Ranking`], where the night should be in it
//! ([`pace`]), how each candidate sits against the playing track ([`fit`]),
//! the question itself and the knowledge-base sections it names
//! ([`question`]), and the request's body and Zen's answer ([`pick`]).
//!
//! Everything here is pure and tested to the character against the
//! question battle-mind's `music/nye/pick_test/gen_kb.pl` writes for the
//! same scene: ZenJ asks Zen exactly what was tested.

pub mod card;
pub mod fit;
pub mod pace;
pub mod pick;
pub mod question;
pub mod ranking;

pub use card::Voice;
pub use pace::{pace, Pace};
pub use pick::{read, Picked};
pub use question::{ask, Candidate, Promise, Question, Scene};
pub use ranking::{Ranked, Ranking};
