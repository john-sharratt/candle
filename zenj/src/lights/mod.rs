//! The lights (`docs/house_lights.md` §2): zenj drives no bulb. It says what
//! plays — the deck on air, or the room's music as heard — and what the DJ's
//! hands do at the controller, and npcd's lights terminal, following the
//! music, turns that into the house's show on the agent owning the lights.
//!
//! | Module | |
//! |---|---|
//! | [`feed`] | the music's feed the house's show follows: the track on air, or the room's mood |
//! | [`midnight`] | every light out as the new year drops, and slowly back |
//! | [`moments`] | a phrase cut where a voice comes in or the beat goes, each its own section for the lights |
//! | [`decks`] | the decks as the house reads them: each deck's track and where it is, and what is next |
//! | [`house`] | the house's lights as the page sees and switches them |
//! | [`planned`] | what the house will do for a ranked song, to read before it plays |
//! | [`react`] | the decks and the mixer read for the lights, and each change said as a reaction on the next sixteenth |
//! | [`reactions`] | the reactions waiting for the lights to take them |
//! | [`watch`] | the decks looked at every 10 ms, and what changed put in for the lights |
//!
//! The feed and the decks' view answer one ask on the bus (`dj/song`); the
//! reactions another, held open until one comes (`dj/react`), with the feed
//! as it stands then beside them.

pub mod decks;
pub mod feed;
pub mod house;
pub mod midnight;
pub mod moments;
pub mod planned;
pub mod react;
pub mod reactions;
pub mod watch;
