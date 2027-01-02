//! The house's looks (`docs/house_lights.md` §4): a target per light for
//! every mode and time of day, drawn as a score of the show's dialect so the
//! one agent that owns the lights plays it, and faded between; the schedule
//! that says which look, and when, every day; and the settings over the
//! mind's defaults.
//!
//! | Module | |
//! |---|---|
//! | [`table`] | `house/looks.yaml`: where the house is, its night, its faces, its defaults, the looks written by hand |
//! | [`sun`] | where the sun stands, a day's sunrise and sunset, from latitude, longitude and the clock |
//! | [`target`] | one light's white and brightness |
//! | [`roles`] | what a look's role names in the room's plan |
//! | [`day`] | the day's fill, from the sun, the windows and the cloud |
//! | [`cloud`] | the cloud over the house: its readings, and when the next is due |
//! | [`schedule`] | the world's schedule: entries, their times today, the look in force, the script playing |
//! | [`ramp`] | a look coming in over the minutes before its entry fires |
//! | [`settings`] | the world's settings over the file's defaults |
//! | [`draw`] | the look the mode calls for over the schedule's, drawn on the room, and its score |

pub mod cloud;
pub mod day;
pub mod draw;
pub mod ramp;
pub mod roles;
pub mod schedule;
pub mod settings;
pub mod sun;
pub mod table;
pub mod target;

pub use draw::{choose, draw, follows_schedule, score, Chosen, Drawn, Look, Room};
pub use table::{load, Looks};
pub use target::Target;
