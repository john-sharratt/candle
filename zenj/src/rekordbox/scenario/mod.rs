//! rekordbox's scenarios, apart from how they are carried out (§6.2, §6.4):
//! each scenario a list of states it needs ([`goal`]) — the browser ready to
//! load the next track ([`load`]) — reached by a [`runner`] that looks at
//! each through rekordbox's memory ([`eyes`]), leaves one that holds alone,
//! and has whichever hands can reach it do so ([`hands`]): the virtual
//! controller's browse keys steered by memory ([`midi_hands`]) first, and
//! rekordbox's screen ([`screen_hands`]) for what they cannot reach. A
//! scenario names states, never gestures, so new hands serve every scenario
//! without a scenario changing.
//!
//! | Module | Concern |
//! |---|---|
//! | [`goal`] | the states a scenario needs |
//! | [`eyes`] | whether a state holds, as memory says |
//! | [`hands`] | what reaches a state |
//! | [`keys`] | the keys pressed and memory looked at, by the MIDI hands |
//! | [`midi_hands`] | the browse keys as hands, steered by memory |
//! | [`live_keys`] | rekordbox's own keys and memory |
//! | [`clearing`] | rekordbox's dialogs closed before each key |
//! | [`screen_hands`] | the screen's commands as hands |
//! | [`runner`] | a scenario's goals reached in order, judged, retried |
//! | [`load`] | the browser made ready to load the next track |
//! | [`search`] | a song found by rekordbox's own search of Spotify, loaded |
//! | [`target`] | a song named by where it is: `Spotify/NYE 2027/Rihanna` |
//! | [`inventory`] | every source's playlists and rows, as the hands read them |

pub mod clearing;
pub mod eyes;
#[cfg(test)]
pub mod fake_keys;
pub mod goal;
pub mod hands;
pub mod inventory;
pub mod keys;
pub mod live_keys;
pub mod load;
pub mod midi_hands;
pub mod runner;
pub mod screen_hands;
pub mod search;
pub mod target;
