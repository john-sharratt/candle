//! rekordbox's executable read as code (§4.2): its sections ([`pe`]) and
//! release ([`version`]), the instructions reaching each global the deck
//! reader's chains start from ([`refs`], shown by [`listing`] and
//! [`explain`]), signatures of that code ([`signature`], written by
//! [`sign`]), a release with no offsets of its own found by them
//! ([`locate`]), and its C++ classes' vtables found by name ([`classes`]).

pub mod classes;
pub mod explain;
pub mod listing;
pub mod locate;
pub mod pe;
pub mod refs;
pub mod sign;
pub mod signature;
pub mod version;

pub use locate::offsets_for;
pub use pe::Pe;
