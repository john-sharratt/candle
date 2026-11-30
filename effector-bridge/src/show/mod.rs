//! Light shows (`docs/house_lights.md` §6.9): a set written in the show's
//! dialect, drawn on the room's own geometry and played on its bulbs.
//!
//! | Module | |
//! |---|---|
//! | [`score`] | the dialect: a phrase a line, its layers and their words |
//! | [`light`] | a light as a show places it: bearing, depth, track |
//! | [`plan`] | the room's plan read for its lights |
//! | [`colour`] | a light's glow, and what a bulb is told for it |
//! | [`pattern`] | rotation, counter-rotation, tide, call and response, spectrum |
//! | [`render`] | a score drawn on the room: every light on every sixteenth |
//! | [`player`] | the frames played on the bulbs, the room put back after |
//! | [`stage`] | a show begun on this machine, one at a time, answered at once |

pub mod colour;
pub mod light;
pub mod pattern;
pub mod plan;
pub mod player;
pub mod render;
pub mod score;
pub mod stage;
