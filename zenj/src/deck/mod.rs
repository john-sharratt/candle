//! Live deck state, read from rekordbox's memory (§4.2): the offsets for its
//! release ([`offsets`]), reading another process ([`memory`]), what a
//! sample is believed to say ([`state`]), the tracks a deck can name
//! ([`known`]), what rekordbox itself says of each deck on the ZenJ port
//! ([`lamps`]), its browser's panes ([`browse`]), the thread that reads it
//! ([`reader`]), and what rekordbox's
//! objects are, by their classes ([`rtti`]) and fields ([`map`]), and where
//! its globals point at objects of a class ([`find`]), and what in them
//! moves as a control is pressed ([`probe`]).

pub mod browse;
pub mod find;
pub mod known;
pub mod lamps;
pub mod map;
pub mod memory;
pub mod offsets;
pub mod probe;
pub mod reader;
pub mod rtti;
pub mod state;

pub use known::Known;
pub use state::{anlz_key, Deck, Looping, Snapshot, Tracks};
