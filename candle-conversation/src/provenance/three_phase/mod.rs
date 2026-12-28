//! The three phases of selection over the knowledge base
//! (`docs/provenance_selection_v2.md` §5, §6, §9.10): the lock shortlists,
//! reverse attention cuts, and the model's own index cuts again and orders what
//! is left into the budget.
//!
//! - [`attn`]: attention summarised per run of keys, built by an online
//!   softmax ([`exp_sum`] its vectorised exponential);
//! - [`reverse`]: phase 2's section summaries from the reverse passes;
//! - [`index_reading`]: phase 3's reading of a run of sections, and where a
//!   section's index page holds the keys it reads;
//! - [`stored_chunks`]: how a section's chunk records are laid in the log;
//! - [`readings`]: the ways a pool of runs is read from its summaries;
//! - [`formulas`]: the production formulas, one constant each;
//! - [`exact`]: phase 1's exact matches, the question's tokens found written
//!   in a file, joined with the lock; [`pool_tokens`] the pool's token ids
//!   they read, kept between calls;
//! - [`place`]: what production places for one question, from its data;
//! - [`question_window`]: the tokens of a turn read as its question;
//! - [`run`]: the three phases run over captured questions, the launches the
//!   live first reading and the selection probe share;
//! - [`chosen`]: what the live first reading hands the knowledge base's
//!   working set from a placement;
//! - [`read_placement`]: what a tool's read of a knowledge-base file places,
//!   for a calibration run;
//! - [`dump`]: the selection probe's data, every phase's raw summaries, for
//!   formulas to be evaluated offline.

pub mod attn;
pub mod chosen;
pub mod dials;
pub mod dump;
pub mod exact;
pub mod exp_sum;
pub mod formulas;
pub mod index_reading;
pub mod likeness;
pub mod place;
pub mod pool_tokens;
pub mod question_window;
pub mod read_placement;
pub mod readings;
pub mod recurse;
pub mod reverse;
pub mod run;
pub mod stored_chunks;
