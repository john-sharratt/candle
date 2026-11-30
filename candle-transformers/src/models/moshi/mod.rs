//! The voice parasite's front end: PersonaPlex-7B, which is Moshi
//! (`docs/npcd_discord_voice.md` §6.1).
//!
//! Each 80 ms frame the temporal transformer reads one token from every stream —
//! the front end's text, its own eight audio codebooks and the person's eight —
//! and the depth transformer then writes the frame's codebooks one at a time.
//! The streams run behind their frame by fixed delays, so the acoustic
//! codebooks see the frame's text and semantic codebook first.
//!
//! The weights are a pinned pack ([`source`]); the layers are the tree's
//! quantized ones — projections through `QMatMul` at the load's int8 mode, the
//! norms the tree's RMS norm, the FFN `QuantizedMlp` — so one forward is the
//! CPU reference the tests hold to NVIDIA's (`tests_reference`) and the card
//! path the mount runs. Every call slot steps at once, each at its own
//! position, through scattered caches.
//!
//! | File | Concern |
//! |---|---|
//! | [`source`] | the pinned pack and its vocabulary |
//! | [`config`] | the checkpoint's shape, streams and delays |
//! | [`delays`] | which token each stream feeds the model at each frame |
//! | [`weights`] | the pack's tensors as the layers take them |
//! | [`rope`] | the temporal transformer's interleaved rotary embedding |
//! | [`embed`] | token embeddings, a missing token embedding as zero |
//! | [`forcing`] | the text-forcing filter: what the text token may be, and which it is |
//! | [`generate`] | generating a frame a step per call slot, across the streams' delays |
//! | [`attention`] | causal windowed attention over the slots' caches; weights per step |
//! | [`layer`] | one pre-norm layer |
//! | [`transformer`] | a stack of layers and the slots' caches |
//! | [`temporal`] | the temporal transformer, over frames |
//! | [`depth`] | the depth transformer, over one frame's codebooks |
//! | [`model`] | the two together |

pub mod attention;
pub mod config;
pub mod delays;
pub mod depth;
pub mod embed;
pub mod forcing;
pub mod generate;
pub mod layer;
pub mod model;
pub mod rope;
pub mod source;
pub mod temporal;
#[cfg(all(test, feature = "cuda"))]
mod tests_reference;
pub mod transformer;
pub mod weights;

pub use config::Config;
pub use model::{FrameLogits, Moshi, MoshiCache};
pub use source::PERSONAPLEX;
