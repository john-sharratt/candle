//! A section's own first KV layers (`docs/kv_placed_unmask.md` §13).
//!
//! A section is sealed behind the prefix it is ingested after, and every KV
//! layer from the third up keeps what that prefill wrote. Its first
//! [`OWN_KV_LAYERS`] are its own: at its seal the section is prefilled a second
//! time, alone, from an empty recurrent state, through the model layers up to
//! and including the last of them, and those layers' K and V take the place of
//! the ones the prefixed prefill wrote in what the seal records. Below the first
//! attention layer of a hybrid stack lie only recurrent blocks, whose state
//! carries what the prefix wrote along key directions the section never
//! overwrites, and an attention layer this low reads the prefix's rows as it
//! reads its own (`docs/kv_placed_unmask_theory.md` §7). The section's own
//! layers depend on its tokens alone, so they are the same wherever it is
//! placed, and they cost nothing at read.
//!
//! The slot itself is left as its prefill wrote it: the signatures, the index
//! page and the end state the seal takes from it are the prefixed prefill's.
//!
//! - `span`: which model layers the section is prefilled through.
//! - `pass`: how each pass of that prefill is packed.
//! - `prefill`: the prefill itself, batched over every section sealing.
//! - `refusal`: which of its failures wait for ground rather than fail.
//! - `splice`: the records the seal writes, the own layers laid over them.

mod pass;
mod prefill;
mod refusal;
mod span;
mod splice;

pub(super) use prefill::{OwnPrefill, OwnSection};
pub(super) use refusal::waits_for_ground;
pub(super) use span::own_layer_end;
pub(crate) use span::OWN_KV_LAYERS;
pub(super) use splice::splice_own_layers;
