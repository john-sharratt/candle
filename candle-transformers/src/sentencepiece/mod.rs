//! A SentencePiece model as a `tokenizer.json`.
//!
//! Kyutai's models — the voice front end and the transcriber — ship their text
//! vocabulary as a SentencePiece `.model`, and everything in this tree that
//! tokenizes reads a `tokenizer.json` through the `tokenizers` crate, which is
//! also what a model pack carries. So the `.model` is read here and written
//! out as the `tokenizer.json` that encodes exactly as SentencePiece does.
//!
//! - `proto`: the `.model`'s protobuf, read as far as the conversion needs.
//! - `tokenizer_json`: the `tokenizer.json` for a model this tree can
//!   reproduce, and a refusal for one it cannot.

mod proto;
mod tokenizer_json;

pub use proto::{Piece, PieceKind, SpmModel};
pub use tokenizer_json::tokenizer_json;
