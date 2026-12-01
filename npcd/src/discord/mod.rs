//! A character's own Discord bot (`docs/npcd_discord.md`).
//!
//! Discord has no API that makes a bot, so a character's owner makes one by
//! hand in the Developer Portal and pastes its token into the console. npcd
//! does the rest: it checks the token, names and pictures the bot as the
//! character, seals the token and keeps it as the replicated record
//! `discord/bot/<npc_id>`, so every member can take the bot over with the
//! world. The member that is the authority of the character's world keeps the
//! bot online; a person who has linked their Discord account DMs the
//! character there, and every server the bot is invited to is somewhere the
//! character talks, a group thread per channel.
//!
//! | Module | What it owns |
//! |---|---|
//! | [`seal`] | sealing and opening a bot token |
//! | [`store`] | the record of a character's bot |
//! | [`state`] | whether a bot is online, offline, waiting on its intent, or refused |
//! | [`client`] | the Discord REST calls a bot makes |
//! | [`error`] | what a Discord call can answer instead |
//! | [`rejected`] | a bot whose token Discord rejected mid-call |
//! | [`limit`] | the host's share of Discord's invalid-request limit |
//! | [`message`] | a Discord message, as the gateway and the API carry it |
//! | [`profile`] | the name and avatar a bot is given from its character |
//! | [`invite`] | the link that adds a bot to a server, with its permissions |
//! | [`routes`] | `GET`/`PUT`/`DELETE /v1/npc/:nid/discord` |
//! | [`gateway`] | a bot's gateway connection |
//! | [`online`] | a bot that is online, as what it hears and posts needs it |
//! | [`post`] | a bot's posts, cut to size and waited out against a `429` |
//! | [`link`] | a person's Discord account, linked to their account |
//! | [`dm`] | DMs with a character's bot, both ways |
//! | [`server`] | a bot in its servers' channels, both ways |
//! | [`world`] | a world's own server, and the world mirrored into it |
//! | [`bots`] | every bot this member runs, and their beat |
//! | [`trace`] | what the bridge did, logged, kept and answered |
//! | [`voice`] | a bot on a voice call: what it hears as lines, what it says in its voice |
//!
//! A test's fake of Discord's API is `fake`, built only for tests.

pub mod bots;
pub mod client;
pub mod dm;
pub mod error;
#[cfg(test)]
mod fake;
pub mod gateway;
pub mod invite;
pub mod limit;
pub mod link;
pub mod message;
pub mod online;
pub mod post;
pub mod profile;
pub mod rejected;
pub mod routes;
pub mod seal;
pub mod server;
pub mod state;
pub mod store;
pub mod trace;
pub mod voice;
pub mod world;
