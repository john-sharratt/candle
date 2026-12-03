//! Where PersonaPlex comes from: a [`PinnedPack`] of the Q8_0 GGUF that
//! moshi.cpp converted from NVIDIA's checkpoint (`docs/npcd_discord_voice.md`
//! §6.1), and Kyutai's SentencePiece vocabulary beside it, converted to a
//! `tokenizer.json`.
//!
//! The GGUF names every tensor as NVIDIA's checkpoint does, under `lm.`, with
//! the attention's input projection as `in_projs.0` (one for the temporal
//! transformer, sixteen for the depth transformer's steps). Its matmul weights
//! are Q8_0 — a source the KO converter takes — and the pack twins them; the
//! embedding tables are gathered from, never multiplied, so they stay Q8_0.
//!
//! The SentencePiece file is byte for byte the one NVIDIA ships
//! (`nvidia/personaplex-7b-v1`, same SHA-256).

use crate::models::model_pack::{PinnedFile, PinnedPack, PinnedTokenizer};

/// Kyutai's 32k vocabulary, from moshi.cpp's common repository.
pub const PERSONAPLEX_TOKENIZER: PinnedFile = PinnedFile {
    repo: "Codes4Fun/moshi-common",
    rev: "a39d64307b971321140a67dc1bc4a8b0e43e4e6b",
    file: (
        "tokenizer_spm_32k_3.model",
        552_778,
        "78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d",
    ),
};

/// The tables the front end gathers rows from: the text and sixteen audio
/// embeddings of the temporal transformer, and the depth transformer's text
/// embedding and fifteen audio embeddings (step 0 reads the text).
pub const PERSONAPLEX_EMBEDDINGS: &[&str] = &[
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
    "lm.depformer_text_emb.weight",
    "lm.depformer_emb.0.weight",
    "lm.depformer_emb.1.weight",
    "lm.depformer_emb.2.weight",
    "lm.depformer_emb.3.weight",
    "lm.depformer_emb.4.weight",
    "lm.depformer_emb.5.weight",
    "lm.depformer_emb.6.weight",
    "lm.depformer_emb.7.weight",
    "lm.depformer_emb.8.weight",
    "lm.depformer_emb.9.weight",
    "lm.depformer_emb.10.weight",
    "lm.depformer_emb.11.weight",
    "lm.depformer_emb.12.weight",
    "lm.depformer_emb.13.weight",
    "lm.depformer_emb.14.weight",
];

/// PersonaPlex-7B, Q8_0, pinned at its commit.
pub const PERSONAPLEX: PinnedPack = PinnedPack {
    name: "personaplex-7b-v1",
    checkpoint: PinnedFile {
        repo: "alvanalrakib/personaplex-7b-q8-GGUF",
        rev: "11d5fcd0f64cb6d048375ba953812f2009fa1727",
        file: (
            "model-q8_0.gguf",
            8_895_495_040,
            "1afd3f78e3864c0312daafb90399e747075337719d76934fd955968fc1758597",
        ),
    },
    tokenizer: PinnedTokenizer::SentencePiece(PERSONAPLEX_TOKENIZER),
    verbatim: PERSONAPLEX_EMBEDDINGS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::moshi::Config;

    /// The verbatim list names every embedding table the config has, once:
    /// one text and one per audio stream on each transformer, the depth
    /// transformer's first step reading text.
    #[test]
    fn every_embedding_table_is_kept_as_stored() {
        let cfg = Config::personaplex_7b();
        let audio = cfg.streams() - 1;
        assert_eq!(audio, 16);
        let mut want = vec!["lm.text_emb.weight".to_string()];
        want.extend((0..audio).map(|i| format!("lm.emb.{i}.weight")));
        want.push("lm.depformer_text_emb.weight".into());
        want.extend((0..cfg.depth_steps - 1).map(|i| format!("lm.depformer_emb.{i}.weight")));
        assert_eq!(PERSONAPLEX_EMBEDDINGS, want.as_slice());
    }
}

#[cfg(all(test, feature = "cuda"))]
mod hub_tests {
    use super::*;
    use crate::models::model_pack::ModelPack;
    use candle::quantized::{GgmlDType, Int8Mode};
    use tokenizers::Tokenizer;

    /// **The CPU's pack is the checkpoint as stored**: an `Off` pack twins
    /// nothing, so it holds the GGUF's 578 Q8_0 matrices and tables and its 77
    /// F32 norms, and the tokenizer converted from the pinned vocabulary.
    #[test]
    #[ignore = "fetches the pinned GGUF (8.9 GB) and builds its pack on first run. Run with \
                --include-ignored --test-threads=1"]
    fn the_cpu_pack_holds_the_checkpoint_as_stored() {
        let pack = ModelPack::open(&PERSONAPLEX.pack(Int8Mode::Off).unwrap()).unwrap();
        let infos = &pack.content.tensor_infos;
        let count = |d: GgmlDType| infos.values().filter(|t| t.ggml_dtype == d).count();
        assert_eq!(infos.len(), 655);
        assert_eq!((count(GgmlDType::Q8_0), count(GgmlDType::F32)), (578, 77));
        assert_eq!(
            infos["lm.transformer.layers.0.self_attn.in_projs.0.weight"]
                .shape
                .dims(),
            [12288, 4096]
        );
        assert_eq!(
            (pack.tokenizer_repo.as_str(), pack.tokenizer_rev.as_str()),
            (PERSONAPLEX_TOKENIZER.repo, PERSONAPLEX_TOKENIZER.rev)
        );
        assert!(pack.tokenizer_json().unwrap().contains("\"Unigram\""));
    }

    /// **The converted vocabulary encodes as SentencePiece does**: each line's
    /// ids are what `sentencepiece` 0.2's `encode` gives for it with this file
    /// — a dummy prefix even before a space, a space alone between words, each
    /// digit apart, a newline and a tab and every byte of CJK and emoji through
    /// their byte pieces — and decoding gives the text back.
    #[test]
    #[ignore = "fetches the pinned SentencePiece file (0.5 MB) on first run. Run with \
                --include-ignored"]
    fn the_vocabulary_encodes_as_sentencepiece() {
        let json = PERSONAPLEX.tokenizer.json().unwrap();
        let t = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let cases: [(&str, &[u32]); 9] = [
            (
                "Hello there, how are you?",
                &[11725, 370, 261, 452, 298, 304, 330],
            ),
            ("  two  spaces", &[260, 260, 368, 260, 3697]),
            (
                "Zen 2048 café — ok",
                &[14207, 260, 270, 268, 281, 284, 29301, 729, 8639],
            ),
            (
                "v2.0 costs 3.14",
                &[834, 270, 263, 268, 2373, 260, 278, 263, 265, 281],
            ),
            (
                "line one\nline two\ttab",
                &[619, 332, 14, 1058, 368, 13, 7072],
            ),
            (
                "你好 😀!",
                &[
                    260, 232, 193, 164, 233, 169, 193, 260, 244, 163, 156, 132, 430,
                ],
            ),
            ("trailing ", &[22678, 260]),
            ("", &[]),
            ("I'm fine.", &[293, 286, 339, 1559, 263]),
        ];
        for (text, want) in cases {
            let got = t.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(got, want, "{text:?}");
            assert_eq!(t.decode(want, false).unwrap(), text, "{text:?}");
        }
    }
}
