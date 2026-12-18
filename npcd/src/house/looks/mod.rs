//! The house's looks (`docs/house_lights.md` §4): a target per light for
//! every mode and time of day, drawn as a score of the show's dialect so the
//! one agent that owns the lights plays it, and faded between.
//!
//! | Module | |
//! |---|---|
//! | [`table`] | `house/looks.yaml`: where the house is, its night, its faces, its screen, the looks written by hand |
//! | [`sun`] | the sun's elevation, from latitude, longitude and the clock |
//! | [`target`] | one light's white and brightness |
//! | [`roles`] | what a look's role names in the room's plan |
//! | [`glare`] | a beam across the screen |
//! | [`day`] | the day's fill, from the sun |
//! | [`draw`] | the look a mode calls for, drawn on the room, and its score |

pub mod day;
pub mod draw;
pub mod glare;
pub mod roles;
pub mod sun;
pub mod table;
pub mod target;

pub use draw::{choose, draw, score, Chosen, Drawn, Kind, Room};
pub use table::{load, Looks};
pub use target::Target;
