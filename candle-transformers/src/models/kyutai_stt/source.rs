//! Where the transcriber comes from: a [`PinnedPack`] of the GGUF moshi.cpp
//! converted from `kyutai/stt-1b-en_fr` (BF16, as Kyutai released it), and its
//! 8k English–French SentencePiece vocabulary from moshi.cpp's common
//! repository, converted to a `tokenizer.json`.
//!
//! The pack twins every BF16 matrix to `Q8_KO` at an int8 mode; the embedding
//! tables are gathered from, never multiplied, and stay as stored.

use crate::models::model_pack::{PinnedFile, PinnedPack, PinnedTokenizer};

/// The transcriber's 8k vocabulary.
pub const KYUTAI_STT_TOKENIZER: PinnedFile = PinnedFile {
    repo: "Codes4Fun/moshi-common",
    rev: "a39d64307b971321140a67dc1bc4a8b0e43e4e6b",
    file: (
        "tokenizer_spm_8k_en_fr.model",
        120_378,
        "cd87dd5d17169151782ac700280ec057e5d658a9afbe238a048ea5ff318cce69",
    ),
};

/// The tables the transcriber gathers rows from: its text and 32 audio
/// embeddings.
pub const KYUTAI_STT_EMBEDDINGS: &[&str] = &[
    "lm.text_emb.weight",
    "lm.emb.0.weight",
    "lm.emb.1.weight",
    "lm.emb.2.weight",
    "lm.emb.3.weight",
    "lm.emb.4.weight",
    "lm.emb.5.weight",
    "lm.emb.6.weight",
    "lm.emb.7.weight",
    "lm.emb.8.weight",
    "lm.emb.9.weight",
    "lm.emb.10.weight",
    "lm.emb.11.weight",
    "lm.emb.12.weight",
    "lm.emb.13.weight",
    "lm.emb.14.weight",
    "lm.emb.15.weight",
    "lm.emb.16.weight",
    "lm.emb.17.weight",
    "lm.emb.18.weight",
    "lm.emb.19.weight",
    "lm.emb.20.weight",
    "lm.emb.21.weight",
    "lm.emb.22.weight",
    "lm.emb.23.weight",
    "lm.emb.24.weight",
    "lm.emb.25.weight",
    "lm.emb.26.weight",
    "lm.emb.27.weight",
    "lm.emb.28.weight",
    "lm.emb.29.weight",
    "lm.emb.30.weight",
    "lm.emb.31.weight",
];

/// Kyutai STT 1B, pinned at the commit of moshi.cpp's conversion.
pub const KYUTAI_STT: PinnedPack = PinnedPack {
    name: "kyutai-stt-1b-en_fr",
    checkpoint: PinnedFile {
        repo: "Codes4Fun/stt-1b-en_fr-GGUF",
        rev: "f52b1bcb004c53254986764b3b60766059012ad5",
        file: (
            "model.gguf",
            1_978_652_576,
            "0f41ae65389fbb6cc6179a742e5332f586026d4f4c1a503336eafba3b992ba04",
        ),
    },
    tokenizer: PinnedTokenizer::SentencePiece(KYUTAI_STT_TOKENIZER),
    verbatim: KYUTAI_STT_EMBEDDINGS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::moshi::Config;

    /// The verbatim list names the text table and one table per codebook.
    #[test]
    fn every_embedding_table_is_kept_as_stored() {
        let cfg = Config::kyutai_stt_1b();
        let mut want = vec!["lm.text_emb.weight".to_string()];
        want.extend((0..cfg.audio_codebooks).map(|i| format!("lm.emb.{i}.weight")));
        assert_eq!(KYUTAI_STT_EMBEDDINGS, want.as_slice());
    }
}
