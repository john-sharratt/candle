//! The house's stereo, which the FLX4's master plays through (§11.1). The
//! decks hold it while someone is connected to the decks' terminal: taken,
//! it is remembered as it stood and put on CD at −30 dB, and a volume plan
//! begins that creeps toward midnight's −20 and eases down after one; every
//! minute it is checked, its volume following the plan while the decks
//! play; let go, it is put back as it was. Through a set it is kept on: gone
//! off, it is switched back on within a second or two. A person's hand wins — a volume
//! turned moves the plan's start to it, a source chosen stops the decks.
//!
//! | Module | What |
//! |---|---|
//! | [`plan`] | The night's volume against the clock, in the display's decibels |
//! | [`hold`] | The decks' hold on the stereo: what to do at each step, from what it says |
//! | [`wake`] | A stereo that goes off in the middle of a set: whether to switch it back on |
//! | [`run`] | The stereo found on the network, taken, watched, checked every minute and let go |

pub mod hold;
pub mod plan;
pub mod run;
pub mod wake;
