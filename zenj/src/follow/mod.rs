//! Another machine's screens and lights, following this ZenJ's
//! (`docs/zenj.md` §8.1): `zenj` started with nothing said, on any computer of
//! the house. It finds the ZenJ with the decks by asking ([`seek`]) and takes
//! from it the scenes it draws ([`kit`]). No picture is sent: the master tells
//! what its own scenes are drawn from ([`frame`]) many times a second
//! ([`feed`]), its beat, its mixer and the house's lights by datagram
//! ([`pulse`]), and the follower draws them itself ([`run`]), on the monitors
//! its file says ([`cfg`]). A machine that shows something else while the
//! scenes are not up keeps that running under them ([`behind`]). It has no
//! decks, no stereo and no say in the night.
//!
//! **Anyone in the house may follow and nobody outside it**: there is nothing
//! to be done to the night here, only seen, and what serves it answers the
//! house's own addresses alone and is no part of what the gateway reaches.

pub mod behind;
pub mod cfg;
pub mod feed;
pub mod frame;
pub mod kit;
pub mod pulse;
pub mod run;
pub mod seek;

/// Where a follower reads the frames.
pub const FOLLOW_PATH: &str = "/v1/zenj/follow";
/// The header a follower says in where pulses reach it.
pub const PULSES_TO: &str = "x-zenj-pulses";
