//! The looks the house follows music with, and a song planned in them
//! (`docs/house_lights.md` §6.9): John's own, chosen by eye in the room, as
//! `zenj/kb/nye/lights.md` has them. No model is asked: the song's phrase map
//! and what is heard in it decide.
//!
//! | Module | |
//! |---|---|
//! | [`house`] | the lights as the looks group them |
//! | [`speed`] | how fast each look may go |
//! | [`look`] | a look with its settings, and its score |
//! | [`pulse`], [`strobe`], [`spotlight`], [`falling`], [`flood`] | the scores of the longer ones |
//! | [`phases`] | a song broken down into what it is lit by |
//! | [`cast`] | the looks one song keeps to |
//! | [`slices`] | the plan: a look for every stretch of it, on its beats |
//! | [`table`] | the plan for a person to read |

pub mod cast;
pub mod falling;
pub mod flood;
pub mod house;
pub mod look;
pub mod phases;
pub mod pulse;
pub mod slices;
pub mod speed;
pub mod spotlight;
pub mod strobe;
pub mod table;
