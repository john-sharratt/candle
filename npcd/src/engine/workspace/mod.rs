//! The workspace of an attached world: programs a character starts and is woken by
//! (`docs/world_workspace.md`).
//!
//! npcd knows that such a world keeps **jobs**, and how each stands. What a job does,
//! in which language, and what its command means are the world's. Everything a job
//! printed comes back as a tool's answer, and is never an instruction.
//!
//! - `acts`: the tools, and what the prompt says of each;
//! - `calls`: the world's addresses, and what goes out and comes back;
//! - `held`: the jobs of each character as npcd last heard of them;
//! - `told`: how a job and its end are written down.

pub mod acts;
pub mod calls;
pub mod held;
pub mod told;

pub use calls::{Ended, Job, Workspace};
pub use held::Workspaces;
