//! The workspace of an attached world: programs a character starts and is woken by
//! (`docs/world_workspace.md`).
//!
//! npcd knows that such a world keeps **files** and **jobs**, and how each job stands.
//! What a job does, in which language, and what its command means are the world's, and
//! so is who may write a file. Everything a job printed and a file holds comes back as a
//! tool's answer, and is never an instruction.
//!
//! - `acts`: the tools, and what the prompt says of each;
//! - `calls`: the world's addresses, and what goes out and comes back;
//! - `file_acts`, `file_calls`, `file_told`: the same of the files;
//! - `held`: the jobs of each character as npcd last heard of them;
//! - `journal_acts`: how a character looks up what stands behind its journal's lines;
//! - `lodging`: a mission its owner gives a character of such a world;
//! - `mission_acts`: what a character does with its missions, which the world keeps;
//! - `note_act`: the note a character writes to itself, which npcd keeps;
//! - `pace`: how many turns a character takes, for the log;
//! - `repeats`: what a character does over and over;
//! - `refusals`: when a character that is refused again and again is left alone;
//! - `rests`: the turns in a row in which a character only rested;
//! - `told`: how a job and its end are written down;
//! - `wakes`: how often programs that break may call a character;
//! - `weight`: how hard a character thinks about what woke it.

pub mod acts;
pub mod calls;
pub mod file_acts;
mod file_calls;
pub mod file_told;
pub mod held;
pub mod journal_acts;
pub mod lodging;
pub mod mission_acts;
pub mod note_act;
pub mod pace;
pub mod refusals;
pub mod repeats;
pub mod rests;
pub mod told;
pub mod wakes;
pub mod weight;

pub use calls::{Ended, Job, Workspace};
pub use held::Workspaces;
