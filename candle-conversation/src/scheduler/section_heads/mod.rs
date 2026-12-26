//! A placed section's head: the chunks holding its header, on the model's
//! reading layers, computed behind what the section is read behind
//! (`docs/section_scaffold.md`).
//!
//! A section is sealed once, under a header that says what it is, and read
//! behind whatever else the range holds. Read as sealed, the model finds its
//! text and doubts or misnames the file it is of. The headers of a range's
//! sections, read live one after another in a single run, are what its stored
//! bodies hang from: each body was sealed behind the header the run reads, and
//! the rest of the section stays as it was sealed.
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
//! - [`prefill`]: the prefill that makes the heads;
//! - [`ride`]: the heads a decode step reads on its way;
//! - [`anchor_spans`]: a section's header and part fences, by token and chunk;
//! - [`anchored`]: those read live in their places, over the stored rows;
//! - [`times`]: where a read took its time.

mod anchor_spans;
mod anchored;
pub(super) mod build;
pub(super) mod chain;
pub(super) mod overlay;
mod prefill;
mod ride;
pub(super) mod runs;
pub(super) mod store;
mod times;

use std::time::Duration;

pub use anchored::{AnchorRead, Knots};
pub(crate) use build::HeadRoot;
pub use build::{HeadFrom, HeadRead};
pub(super) use chain::headed_stamp;
pub(super) use ride::Layout;
pub(super) use runs::HeadRuns;
pub(super) use store::{HeadStore, PlacedHeads};

/// The lowest KV layers a head is computed on: every one the 35B's trunk
/// reads. Its eleventh is the drafter's own.
pub(super) const HEAD_KV_LAYERS: usize = 10;

/// How long after a layout last asked after a slot's heads they are still
/// needed, idle or not: longer than a turn is laid out again or admitted in.
pub(super) const HEADS_REST: Duration = Duration::from_secs(60);
