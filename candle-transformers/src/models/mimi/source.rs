//! Where the voice parasite's Mimi comes from: a [`PinnedPack`] of the GGUF
//! moshi.cpp converted from Kyutai's checkpoint (`tokenizer-e351c8d8-
//! checkpoint125`, the one PersonaPlex ships), held in `Codes4Fun/moshi-common`
//! beside the 32k vocabulary (`docs/npcd_discord_voice.md` §6.1).
//!
//! The codec is small and is read in F32 at `Off`: its matrices are F32 and
//! its convolutions F16, so no twin is made at any mode and the pack is the
//! file as stored.

use crate::models::model_pack::{PinnedFile, PinnedPack, PinnedTokenizer};
use crate::models::moshi::source::PERSONAPLEX_TOKENIZER;

/// Mimi, pinned at the commit of moshi.cpp's common repository.
pub const MIMI: PinnedPack = PinnedPack {
    name: "mimi-e351c8d8-125",
    checkpoint: PinnedFile {
        repo: "Codes4Fun/moshi-common",
        rev: "a39d64307b971321140a67dc1bc4a8b0e43e4e6b",
        file: (
            "mimi-e351c8d8-125.gguf",
            347_236_032,
            "7e0c9ced83cbd035f70b82f1c5602673083fcccec006ea29f48d2e32c60ec697",
        ),
    },
    tokenizer: PinnedTokenizer::SentencePiece(PERSONAPLEX_TOKENIZER),
    verbatim: &[],
};
