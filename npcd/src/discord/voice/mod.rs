//! A character's bot on a voice call (`docs/npcd_discord_voice.md`): what it
//! hears becomes the person's lines, and what the character says is spoken in
//! the front end's voice, through the voice parasite
//! (`candle_conversation::guest::realtime`).
//!
//! | Module | What it owns |
//! |---|---|
//! | [`feed`] | the emulated Discord feed: a recording as the transport's 20 ms packets |
//! | [`framer`] | packets into the parasite's 80 ms frames, and a frame's loudness |
//! | [`line`] | the transcriber's pieces into the person's lines |
//! | [`call`] | one call: packets in, lines out, the character's words said |
//! | [`apply`] | the call's world half: its thread, the lines heard on it, the character's read back |
//!
//! The live test of the whole path is `tests_emulated`, on the CPU.

pub mod apply;
pub mod call;
pub mod feed;
pub mod framer;
pub mod line;
#[cfg(test)]
mod tests_emulated;
