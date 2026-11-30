//! The voice parasite's front end: PersonaPlex-7B, which is Moshi
//! (`docs/npcd_discord_voice.md` §6.1).
//!
//! Each 80 ms frame the temporal transformer reads one token from every stream —
//! the front end's text, its own eight audio codebooks and the person's eight —
//! and the depth transformer then writes the frame's codebooks one at a time.
//! The streams run behind their frame by fixed delays, so the acoustic
//! codebooks see the frame's text and semantic codebook first.
//!
//! The port follows NVIDIA's reference (`github.com/NVIDIA/personaplex`, its
//! `moshi` package) and is checked against it on a fixed block of codes
//! (`tests_reference`).
//!
//! | File | Concern |
//! |---|---|
//! | [`config`] | the checkpoint's shape, streams and delays |
//! | [`delays`] | which token each stream feeds the model at each frame |
//! | [`norm`] | the RMS norm, in F32 |
//! | [`rope`] | the temporal transformer's interleaved rotary embedding |
//! | [`embed`] | token embeddings, a missing token embedding as zero |
//! | [`gating`] | the gated feed-forward |
//! | [`attention`] | causal windowed attention and its cache; weights per step |
//! | [`layer`] | one pre-norm layer |
//! | [`transformer`] | a stack of layers and one stream's caches |
//! | [`temporal`] | the temporal transformer, over frames |
//! | [`depth`] | the depth transformer, over one frame's codebooks |
//! | [`model`] | the two together |

pub mod attention;
pub mod config;
pub mod delays;
pub mod depth;
pub mod embed;
pub mod gating;
pub mod layer;
pub mod model;
pub mod norm;
pub mod rope;
pub mod temporal;
#[cfg(all(test, feature = "hub"))]
mod tests_reference;
pub mod transformer;

pub use config::Config;
pub use model::{FrameLogits, Moshi};
