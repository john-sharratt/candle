//! rekordbox's scenarios, apart from how they are carried out (§6.2, §6.4):
//! each scenario a list of states it needs ([`goal`]) — the browser ready to
//! load the next track ([`load`]) — reached by a [`runner`] that looks at
//! each through rekordbox's memory ([`eyes`]), leaves one that holds alone,
//! and has whichever hands can reach it do so ([`hands`]): rekordbox's
//! screen today ([`screen_hands`]), MIDI steered by memory beside it. A
//! scenario names states, never gestures, so new hands serve every scenario
//! without a scenario changing.
//!
//! | Module | Concern |
//! |---|---|
//! | [`goal`] | the states a scenario needs |
//! | [`eyes`] | whether a state holds, as memory says |
//! | [`hands`] | what reaches a state |
//! | [`screen_hands`] | the screen's commands as hands |
//! | [`runner`] | a scenario's goals reached in order, judged, retried |
//! | [`load`] | the browser made ready to load the next track |

pub mod eyes;
pub mod goal;
pub mod hands;
pub mod load;
pub mod runner;
pub mod screen_hands;
