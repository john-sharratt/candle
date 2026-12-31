//! A set put on for the house (`docs/zenj.md` §14.2): one start, one pause and
//! one stop, for the page and for Zen's tool alike. The start takes the
//! television, the stereo, the lights, the second machine's screen and
//! rekordbox, and hands ZenJ the decks; the stop gives each back as it stood.
//!
//! | Module | |
//! |---|---|
//! | [`kept`] | what a set took and how it stood before, on disk |
//! | [`shown`] | what the television shows: the scenes, or the game behind them |
//! | [`tv`] | the television, worked through the house's ask |
//! | [`run`] | the start, the pause and the stop, and a set kept right |

pub mod kept;
pub mod run;
pub mod shown;
pub mod tv;
