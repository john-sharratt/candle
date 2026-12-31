//! Light shows (`docs/house_lights.md` §6.9): sets written in the show's
//! dialect, a library of them for every part of a song, a conductor that
//! plays them on a timeline, and the feeds — a DJ's track, live music's
//! mood — that turn music into its asks.
//!
//! | Module | |
//! |---|---|
//! | [`score`] | the dialect: a phrase a line, its layers and their words |
//! | [`light`] | a light as a show places it: bearing, depth, track |
//! | [`looks`] | the looks John chose, and a song planned in them |
//! | [`plan`] | the room's plan read for its lights |
//! | [`colour`] | a light's glow, and what a bulb is told for it |
//! | [`pattern`] | rotation, counter-rotation, tide, call and response, spectrum |
//! | [`render`] | a score drawn on the room: every light on every sixteenth |
//! | [`transition`] | how one script hands the room to the next |
//! | [`timeline`] | the show as data: now, interrupt, queue, at, stop — what the world keeps |
//! | [`overlay`] | what rides on the playing script: accents, a blend's colour, the filter's trim |
//! | [`rise`] | the room out at midnight's stroke and slowly back |
//! | [`react`] | the DJ's hands at the controller, as changes of the timeline |
//! | [`conductor`] | a timeline drawn on the room: what every light shows at an instant |
//! | [`palette`] | a track's key as its colours |
//! | [`library`] | the scripts for every section, energy and genre |
//! | [`arrange`] | a DJ track's map, or live music's mood, as asks |
//! | [`chain`] | which of its drops is the big one |
//! | [`scenario`] | short shows that try one idea each, for a person to judge |
//! | [`floor`] | a room with its show, as a page draws it |
//! | [`follow`] | a track's arrangement put on the timeline as it plays |
//! | [`player`] | a fixed show played on the bulbs, the room put back after |
//! | [`rgb`] | a white made of red, green and blue, for a bulb whose white LEDs are not used |
//! | [`stage`] | the live show on the agent that owns the lights |

pub mod arrange;
pub mod chain;
pub mod colour;
pub mod conductor;
pub mod floor;
pub mod follow;
#[cfg(test)]
mod harness_tests;
pub mod library;
pub mod light;
pub mod looks;
pub mod overlay;
pub mod palette;
pub mod pattern;
pub mod plan;
pub mod player;
pub mod react;
pub mod render;
pub mod rgb;
pub mod rise;
pub mod scenario;
pub mod score;
pub mod stage;
pub mod timeline;
pub mod transition;
