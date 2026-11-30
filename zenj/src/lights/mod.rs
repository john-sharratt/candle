//! The lights (`docs/house_lights.md` §2): zenj drives no bulb. It says what
//! plays — the deck on air, or the room's music as heard — and npcd's lights
//! terminal, following the music, turns that into the house's show on the
//! agent owning the lights.
//!
//! | Module | |
//! |---|---|
//! | [`feed`] | the music's feed the house's show follows: the track on air, or the room's mood |

pub mod feed;
