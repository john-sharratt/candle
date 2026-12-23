//! Live deck state, read from rekordbox's memory (§4.2): the offsets for its
//! release ([`offsets`]), reading another process ([`memory`]), what a
//! sample is believed to say ([`state`]), the tracks a deck can name
//! ([`known`]), what rekordbox itself says of each deck on the ZenJ port
//! ([`lamps`]), each deck's song as rekordbox's player shows it
//! ([`players`]), its browser's playlist, rows and selection ([`browser`]),
//! what its screens show — each deck's song, where the browse keys are
//! ([`display`]), its browse tree's sources, folders and playlists
//! ([`tree`]), its texts ([`texts`]), the thread that reads it
//! ([`reader`]), and what rekordbox's objects are, by their classes ([`rtti`]) and fields ([`map`]), and where
//! its globals point at objects of a class ([`find`]), where its heap holds a
//! class's objects, a pointer or a text ([`heap`]), and what in them moves as
//! a control is pressed ([`probe`]).

pub mod browser;
pub mod display;
pub mod find;
pub mod heap;
pub mod known;
pub mod lamps;
pub mod listed;
pub mod map;
pub mod memory;
pub mod mixes;
pub mod offsets;
pub mod players;
pub mod probe;
pub mod reader;
pub mod rtti;
pub mod state;
pub mod texts;
pub mod tree;

pub use known::Known;
pub use state::{anlz_key, Deck, Looping, Snapshot, Tracks};
