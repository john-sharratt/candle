//! The three phases of selection over the knowledge base
//! (`docs/provenance_selection_v2.md` §5, §6, §9.10): the lock shortlists,
//! reverse attention cuts, forward attention orders what the cut keeps into the
//! budget.
//!
//! - [`attn`]: attention summarised per run of keys, built by an online
//!   softmax ([`exp_sum`] its vectorised exponential);
//! - [`reverse`]: phase 2's section summaries from the reverse passes;
//! - [`forward`]: phase 3 on the host, questions' Q against a section's stored
//!   keys at every signed layer — the offline harnesses' reference;
//! - [`kstrip`]: phase 3's keys as the card holds them, Q2_K K pages, and
//!   [`kstrip_cache`] the host's copies between calls;
//! - [`card`]: what phase 3 on the card answers, read as summaries;
//! - [`readings`]: the ways a pool of runs is read from its summaries;
//! - [`formulas`]: the production formulas, one constant each;
//! - [`exact`]: phase 1's exact matches, the question's tokens found written
//!   in a file, joined with the lock; [`pool_tokens`] the pool's token ids
//!   they read, kept between calls;
//! - [`place`]: what production places for one question, from its data;
//! - [`question_window`]: the tokens of a turn read as its question;
//! - [`run`]:the three phases run over captured questions, the launches the
//!   live first reading and the selection probe share;
//! - [`chosen`]: what the live first reading hands the knowledge base's
//!   working set from a placement;
//! - [`read_placement`]: what a tool's read of a knowledge-base file places,
//!   for a calibration run;
//! - [`dump`]: the selection probe's data, every phase's raw summaries, for
//!   formulas to be evaluated offline.

pub mod attn;
pub mod card;
pub mod chosen;
pub mod dials;
pub mod dump;
pub mod exact;
pub mod exp_sum;
pub mod formulas;
pub mod forward;
pub mod kstrip;
pub mod kstrip_cache;
pub mod likeness;
pub mod place;
pub mod pool_tokens;
pub mod question_window;
pub mod read_placement;
pub mod readings;
pub mod recurse;
pub mod reverse;
pub mod run;
