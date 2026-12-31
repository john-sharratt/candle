//! The house's mode (`docs/house_modes.md`): what the mirrored home is set up
//! for — away, asleep, at home, listening, watching, a party — set by one act,
//! `house_mode`, which a body that takes no orders (Zen) makes from the room
//! the house's devices stand in.
//!
//! | Module | |
//! |---|---|
//! | [`mode`] | the modes, and which of them opens the decks |
//! | [`table`] | `house/<world>.yaml`: the room, and each mode's device steps |
//! | [`acts`] | the act |
//! | [`switch`] | a switch carried out: the decks over the bus, each device through its bridge |
//! | [`screens`] | the television on the picture that goes with the stereo's source, and whether it is watched |
//! | [`rooms`] | `house/<room>/room.json`: each room's lights, placed, for a light show |
//! | [`looks`] | `house/looks.yaml`: the lights' look for each mode and time of day |

pub mod acts;
pub mod bulbs;
pub mod looks;
pub mod mode;
pub mod rooms;
pub mod screens;
pub mod switch;
pub mod table;

pub use acts::{is_mine, HOUSE_ACTS};
pub use mode::Mode;
pub use table::Table;
