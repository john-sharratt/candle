//! ZenJ's night, simulated (`docs/zenj_simulation.md`): a rekordbox made of
//! code behind the same seams the real one sits behind — its decks published
//! as the deck reader publishes rekordbox's, the virtual controller's
//! messages decoded and acted on, its browser judged and worked as the
//! scenario's eyes and hands, the brain's effects done at once — so a whole
//! night of the night's own code runs in virtual time, and its outcome is
//! the night's specification.
//!
//! | Module | Concern |
//! |---|---|
//! | [`deck`] | one deck: its track, position, tempo, loop and channel |
//! | [`rekordbox`] | the decks, the mixer and the browser, acting on controls |
//! | [`sink`] | the virtual controller's messages into it |
//! | [`scenario`] | the scenario's eyes and hands on it |
//! | [`effects`] | the brain's effects on it, in their real time, Zen's picks among them |
//! | [`library`] | a seeded library of club tracks |
//! | [`ascent`] | the night's ranking as a library |
//! | [`mishap`] | what goes wrong on a night, made to happen |
//! | [`judge`] | the DJ set judged from the master, phase by phase |
//! | [`night`] | a night run, and its outcome |

pub mod ascent;
pub mod deck;
pub mod effects;
pub mod judge;
pub mod library;
pub mod mishap;
pub mod night;
pub mod rekordbox;
pub mod scenario;
pub mod sink;
