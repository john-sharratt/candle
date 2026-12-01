//! The `tokenizer.json` that encodes as a SentencePiece Unigram model does.
//!
//! SentencePiece's encode, for the settings this writes, is four steps, each a
//! piece of the `tokenizers` pipeline:
//!
//! | SentencePiece | `tokenizer.json` |
//! |---|---|
//! | the dummy prefix: one `▁` before any non-empty text, always | normalizer `Prepend("▁")` |
//! | every space escaped to `▁` | normalizer `Replace(" ", "▁")` |
//! | pieces never cross a `▁` (`split_by_whitespace`), so a run of spaces is one `▁` each | pre-tokenizer `Metaspace`, splitting, prepending nothing |
//! | every digit its own piece (`split_digits`) | pre-tokenizer `Digits`, individual |
//! | the Viterbi split over the pieces, unmatched bytes to `<0x..>` (`byte_fallback`) | model `Unigram` |
//!
//! The prefix is a normalizer rather than the `Metaspace`'s own prepend because
//! that one skips text that already starts with `▁` — and SentencePiece's does
//! not: `"  two"` is `▁ ▁ ▁two`, three pieces.
//!
//! Decoding undoes it: `▁` back to a space, byte pieces back to their bytes, the
//! dummy prefix's space stripped.
//!
//! Control and unknown pieces are added tokens, as every converted tokenizer in
//! the hub has them, so `<s>` is the one id whatever the text around it.
//!
//! A model this cannot reproduce exactly — another algorithm, a normalizer with
//! a character map, whitespace removal, a suffix `▁` — is refused by name. A
//! tokenizer that encodes a little differently would put tokens in front of
//! the model it was never trained on, and nothing downstream would notice.

use super::proto::{PieceKind, SpmModel};
use candle::Result;
use serde_json::{json, Value};

/// The escaped space.
const SPACE: &str = "▁";

/// `model`'s `tokenizer.json`, or why this tree cannot reproduce it.
pub fn tokenizer_json(model: &SpmModel) -> Result<String> {
    refuse_unsupported(model)?;

    let added: Vec<Value> = model
        .pieces
        .iter()
        .enumerate()
        .filter(|(_, p)| matches!(p.kind, PieceKind::Control | PieceKind::Unknown))
        .map(|(id, p)| {
            json!({
                "id": id,
                "content": p.piece,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();

    let mut normalizers = Vec::new();
    if model.add_dummy_prefix {
        normalizers.push(json!({"type": "Prepend", "prepend": SPACE}));
    }
    normalizers.push(json!({"type": "Replace", "pattern": {"String": " "}, "content": SPACE}));

    let mut pretokenizers = vec![json!({
        "type": "Metaspace",
        "replacement": SPACE,
        "prepend_scheme": "never",
        "split": true,
    })];
    if model.split_digits {
        pretokenizers.push(json!({"type": "Digits", "individual_digits": true}));
    }

    let mut decoders =
        vec![json!({"type": "Replace", "pattern": {"String": SPACE}, "content": " "})];
    if model.byte_fallback {
        decoders.push(json!({"type": "ByteFallback"}));
    }
    decoders.push(json!({"type": "Fuse"}));
    if model.add_dummy_prefix {
        decoders.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    }

    let vocab: Vec<Value> = model
        .pieces
        .iter()
        .map(|p| json!([p.piece, p.score]))
        .collect();

    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": normalizers},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": pretokenizers},
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {
            "type": "Unigram",
            "unk_id": model.unk_id,
            "vocab": vocab,
            "byte_fallback": model.byte_fallback,
        },
    });
    serde_json::to_string(&doc)
        .map_err(|e| candle::Error::Msg(format!("sentencepiece: tokenizer.json: {e}")))
}

/// Refuse every setting the table in the module doc does not cover.
fn refuse_unsupported(model: &SpmModel) -> Result<()> {
    let mut why = Vec::new();
    if model.model_type != 1 {
        why.push(format!("model type {} is not Unigram", model.model_type));
    }
    if !model.precompiled_charsmap.is_empty() {
        why.push(format!(
            "the {} normalizer carries a character map",
            model.normalizer_name
        ));
    }
    if model.remove_extra_whitespaces {
        why.push("it removes extra whitespace".into());
    }
    if !model.escape_whitespaces {
        why.push("it does not escape whitespace".into());
    }
    if !model.split_by_whitespace {
        why.push("its pieces cross whitespace".into());
    }
    if model.treat_whitespace_as_suffix {
        why.push("it puts ▁ after a word".into());
    }
    if model.pieces.get(model.unk_id as usize).map(|p| p.kind) != Some(PieceKind::Unknown) {
        why.push(format!(
            "its unk_id {} is not its unknown piece",
            model.unk_id
        ));
    }
    if !why.is_empty() {
        candle::bail!(
            "sentencepiece: this tree cannot reproduce this model's encoding: {}",
            why.join("; ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::proto::Piece;
    use super::*;
    use tokenizers::Tokenizer;

    fn piece(text: &str, score: f32, kind: PieceKind) -> Piece {
        Piece {
            piece: text.into(),
            score,
            kind,
        }
    }

    /// A model of SentencePiece's settings for Kyutai's vocabularies: `<unk>`,
    /// `<s>`, `</s>`, then `▁`, `a`, `b`, `▁ab`, `1`, `2`, then the 256 bytes.
    fn model() -> SpmModel {
        let mut pieces = vec![
            piece("<unk>", 0.0, PieceKind::Unknown),
            piece("<s>", 0.0, PieceKind::Control),
            piece("</s>", 0.0, PieceKind::Control),
            piece("▁", -2.0, PieceKind::Normal),
            piece("a", -3.0, PieceKind::Normal),
            piece("b", -3.0, PieceKind::Normal),
            piece("▁ab", -1.0, PieceKind::Normal),
            piece("1", -3.0, PieceKind::Normal),
            piece("2", -3.0, PieceKind::Normal),
        ];
        pieces.extend((0..=255u8).map(|b| piece(&format!("<0x{b:02X}>"), 0.0, PieceKind::Byte)));
        SpmModel {
            pieces,
            model_type: 1,
            split_by_whitespace: true,
            split_digits: true,
            treat_whitespace_as_suffix: false,
            byte_fallback: true,
            unk_id: 0,
            normalizer_name: "identity".into(),
            precompiled_charsmap: Vec::new(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: false,
            escape_whitespaces: true,
        }
    }

    fn ids(t: &Tokenizer, text: &str) -> Vec<u32> {
        t.encode(text, false).unwrap().get_ids().to_vec()
    }

    /// **The written tokenizer encodes as the model would**: the prefix before
    /// the first word even after a space, one `▁` a space, each digit apart, a
    /// byte no piece covers through its byte piece (`é` is `0xC3 0xA9`), and
    /// `<s>` as its id. And it decodes back to the text.
    #[test]
    fn the_tokenizer_encodes_as_the_model() {
        let t = Tokenizer::from_bytes(tokenizer_json(&model()).unwrap().as_bytes()).unwrap();
        assert_eq!(ids(&t, "ab"), [6]);
        assert_eq!(ids(&t, " ab"), [3, 6]);
        assert_eq!(ids(&t, "ab  ab"), [6, 3, 6]);
        assert_eq!(ids(&t, "ab 12"), [6, 3, 7, 8]);
        assert_eq!(ids(&t, "é"), [3, 9 + 0xc3, 9 + 0xa9]);
        assert_eq!(ids(&t, ""), Vec::<u32>::new());
        assert_eq!(ids(&t, "<s>ab"), [1, 6]);
        assert_eq!(t.decode(&[6, 3, 7, 8], false).unwrap(), "ab 12");
        assert_eq!(t.decode(&[3, 9 + 0xc3, 9 + 0xa9], false).unwrap(), "é");
    }

    /// A setting the conversion does not reproduce is refused, by name.
    #[test]
    fn an_unreproducible_model_is_refused_by_name() {
        type Change = fn(&mut SpmModel);
        let cases: [(&str, Change); 6] = [
            ("not Unigram", |m| m.model_type = 2),
            ("character map", |m| m.precompiled_charsmap = vec![1]),
            ("removes extra whitespace", |m| {
                m.remove_extra_whitespaces = true
            }),
            ("cross whitespace", |m| m.split_by_whitespace = false),
            ("after a word", |m| m.treat_whitespace_as_suffix = true),
            ("unknown piece", |m| m.unk_id = 3),
        ];
        for (why, change) in cases {
            let mut m = model();
            change(&mut m);
            let e = tokenizer_json(&m).unwrap_err().to_string();
            assert!(e.contains(why), "{why}: {e}");
        }
    }
}
