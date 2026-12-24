//! A placed section's head: its first [`HEAD_TOKENS`] tokens on the model's
//! reading layers, computed behind what the section is read behind
//! (`docs/section_heads.md`).
//!
//! A section is sealed once, behind the prompt, its folder's listings and its
//! own file, and read behind whatever else the range holds. Read so, the model
//! finds its text and doubts or misnames the file it is of. Its first tokens
//! computed again as the range's sections are read one after another are what
//! it takes to read it; the rest of the section stays as it was sealed.
//!
//! **A head is made when its section enters and kept while it stays.** A
//! section enters at the end of the range, so nothing placed is computed again
//! for it. One that leaves takes nothing with it: the heads after it were
//! computed behind more than now stands, never behind something else.
//!
//! - [`chain`]: the key a head is held under;
//! - [`store`]: the heads held, the least used let go of;
//! - [`overlay`]: a head laid over its section's stored layers;
//! - [`runs`]: the runs kept, for the next section to be read on from;
//! - [`build`]: which run reads what;
//! - [`prefill`]: the prefill that makes the heads.

pub(super) mod build;
pub(super) mod chain;
pub(super) mod overlay;
mod prefill;
pub(super) mod runs;
pub(super) mod store;

use std::time::Duration;

pub(crate) use build::HeadRoot;
pub(super) use chain::headed_stamp;
pub(super) use runs::HeadRuns;
pub(super) use store::{HeadStore, PlacedHeads};

/// The tokens a head holds: the whole of a shorter section. 512 on the lowest
/// eight KV layers read every answer beside the question and 2 of 5 far from
/// it; 1,024 on every reading layer, all of both (`docs/section_heads.md` §2).
pub(super) const HEAD_TOKENS: usize = 1024;

/// The lowest KV layers a head is computed on: every one the 35B's trunk
/// reads. Its eleventh is the drafter's own.
pub(super) const HEAD_KV_LAYERS: usize = 10;

/// How long after a layout last asked after a slot's heads they are still
/// needed, idle or not: longer than a turn is laid out again or admitted in.
pub(super) const HEADS_REST: Duration = Duration::from_secs(60);
