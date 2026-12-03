//! The house's stereo, which the FLX4's master plays through (§11.1): ZenJ
//! switches it on and to its input when the night's volume plan begins, and
//! rides its volume along the plan, a half-decibel step at a time, leaving
//! it to a person's hand whenever one turns it.
//!
//! | Module | What |
//! |---|---|
//! | [`plan`] | The night's volume against the clock, in the display's decibels |
//! | [`ride`] | What to do to the stereo now, from what it says and the plan |
//! | [`run`] | The stereo found on the network, read and ridden every half minute |

pub mod plan;
pub mod ride;
pub mod run;
