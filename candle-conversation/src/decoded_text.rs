//! A decoded assistant half as a [`TurnText`]: what the model wrote as tags,
//! told apart from what it wrote as text.
//!
//! Decoding a turn to one string erases the distinction every reader of its
//! markup depends on. `<tool_call>` the control token and `<tool_call>` spelled
//! out in ordinary sub-word tokens decode to the same eleven characters, and
//! the second is how a model *quotes* the tag: a file read into a turn as
//! literal text (see [`crate::turn_text`]) shows the model the tag spelled out,
//! and its summary of that file writes it back the same way. A reader that
//! takes the string for markup sees a call open in the middle of a sentence.
//!
//! Measured on `code_reading` ingest: six file summaries quoted `<tool_call>`
//! from the file they described. Each was planned as a call cut off at its
//! opener and answered with a `call_cut_off` error, and the model — told its
//! summary was a broken call — went on to read unrelated files and summarise
//! those in its place.
//!
//! The decode therefore keeps the split the ids carry: every token of the
//! tokenizer's added vocabulary is markup, and every run of ordinary tokens is
//! literal. Encoding the result with [`crate::turn_text::encode_pieces`] gives
//! back the ids it was decoded from.

use std::collections::HashSet;
use std::sync::Arc;

use tokenizers::Tokenizer;

use crate::models::Dialect;
use crate::turn_text::TurnText;

/// The ids a decoded text leaves out: the dialect's turn delimiters and the
/// turn's ends. Every other token is decoded, whatever the tokenizer flags it.
///
/// A tokenizer's `special` flag says which tokens a decode that skips special
/// tokens drops, and a chat vocabulary may flag its reasoning and tool tags as
/// well as its turn markers — Qwen4-35B's flags `<think>`, `<tool_call>` and
/// `<tool_response>` — so skipping by the flag lost the tags every reader of a
/// turn finds its reasoning, its calls and its results by. What a text leaves
/// out is said here instead, by id: the delimiters the dialect frames a turn
/// with, which are structure around the text rather than part of it.
#[derive(Debug, Clone, Default)]
pub struct Delimiters(Arc<[u32]>);

impl Delimiters {
    /// The delimiters of `dialect` under `tokenizer`, with `ends` (the model's
    /// end-of-sequence ids). A dialect string is a delimiter where the
    /// tokenizer holds it as one added token — `<|im_start|>`, `<|im_end|>`,
    /// `<|endoftext|>` — and none where it is spelled from ordinary tokens.
    pub fn of(tokenizer: &Tokenizer, dialect: &Dialect, ends: &[u32]) -> Self {
        let added = tokenizer.get_added_tokens_decoder();
        let mut ids: Vec<u32> = ends.to_vec();
        for text in [
            dialect.document_start,
            dialect.document_end,
            dialect.marker_start,
            dialect.marker_end,
        ] {
            if let Some(id) = tokenizer.token_to_id(text) {
                if added.contains_key(&id) && !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        Self(ids.into())
    }

    /// None: every token decoded — the engine showing special tokens.
    pub fn none() -> Self {
        Self::default()
    }

    pub fn ids(&self) -> &[u32] {
        &self.0
    }
}

/// `ids` decoded with `delimiters` left out and every other token kept.
pub fn decode_text(
    tokenizer: &Tokenizer,
    ids: &[u32],
    delimiters: &[u32],
) -> tokenizers::Result<String> {
    let kept: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !delimiters.contains(id))
        .collect();
    tokenizer.decode(&kept, false)
}

/// The ids of a tokenizer's added vocabulary — every tag it can emit as a
/// single control token. Built once per engine.
#[derive(Debug, Clone, Default)]
pub struct TagIds(HashSet<u32>);

impl TagIds {
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Self(tokenizer.get_added_tokens_decoder().into_keys().collect())
    }

    fn contains(&self, id: u32) -> bool {
        self.0.contains(&id)
    }
}

/// `written` followed by `ids` decoded: `written` and every tag token as
/// markup, every run of ordinary tokens as literal. Its
/// [`text`](TurnText::text) is `written` followed by `ids` decoded whole.
///
/// **Every token the model wrote is kept but the delimiters** ([`Delimiters`]):
/// a reply ends at its turn's end, which closes it rather than belongs to it.
///
/// Each piece is cut from the decode of every id up to its end, never decoded
/// on its own: a decoder may treat the first token of a sequence differently
/// (a SentencePiece leading space), so a run decoded alone need not be the
/// text it contributes to the whole.
pub fn decode_turn_text(
    tokenizer: &Tokenizer,
    tags: &TagIds,
    written: &str,
    ids: &[u32],
    delimiters: &[u32],
) -> TurnText {
    let kept: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !delimiters.contains(id))
        .collect();
    let ids = kept.as_slice();
    let mut out = TurnText::markup(written);
    let mut decoded = String::new();
    let mut start = 0;
    while start < ids.len() {
        let tag = tags.contains(ids[start]);
        let end = if tag {
            start + 1
        } else {
            ids[start..]
                .iter()
                .position(|&id| tags.contains(id))
                .map_or(ids.len(), |n| start + n)
        };
        let through = tokenizer.decode(&ids[..end], false).unwrap_or_default();
        let piece = through.strip_prefix(decoded.as_str()).unwrap_or_else(|| {
            panic!(
                "decoding ids[..{end}] does not extend the decode of ids[..{start}] \
                 ({decoded:?} → {through:?}) — the tokenizer's decoder rewrites text \
                 across a tag"
            )
        });
        out = if tag {
            out.then_markup(piece)
        } else {
            out.then_literal(piece)
        };
        decoded = through;
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::turn_text::{encode_pieces, literal_tokenizer, TextPiece};

    /// One token per character, a decoder that joins them back without
    /// spaces, and four tags: `<tool_call>` and `</tool_call>` registered
    /// plainly, as Qwen3's vocabulary registers them; `<think>` flagged
    /// special, as Qwen4-35B's does; and `<|im_end|>`, the turn's end, flagged
    /// special.
    const FIXTURE: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 18, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 19, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 20, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 21, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": false},
      "post_processor": null,
      "decoder": {"type": "Fuse"},
      "model": {
        "type": "WordLevel",
        "vocab": {"[UNK]": 0, "<": 1, ">": 2, "/": 3, "t": 4, "o": 5, "l": 6, "_": 7,
                  "c": 8, "a": 9, "x": 10, "|": 11, "i": 12, "m": 13, "e": 14, "n": 15,
                  "d": 16, " ": 17},
        "unk_token": "[UNK]"
      }
    }"#;

    /// `<tool_call>` spelled out, one ordinary token per character.
    const SPELLED_OPEN: [u32; 11] = [1, 4, 5, 5, 6, 7, 8, 9, 6, 6, 2];

    fn fixture() -> Tokenizer {
        FIXTURE.parse().expect("fixture tokenizer")
    }

    fn piece(text: &str, literal: bool) -> TextPiece {
        TextPiece {
            text: text.to_string(),
            literal,
        }
    }

    /// The fixture's turn end.
    const END: &[u32] = &[20];

    fn decoded(written: &str, ids: &[u32], ends: &[u32]) -> TurnText {
        let t = fixture();
        decode_turn_text(&t, &TagIds::of(&t), written, ids, ends)
    }

    /// **The live failure.** A summary quoting the tag decodes to the tag's
    /// characters, and they stay literal: nothing in the text opened a call.
    #[test]
    fn a_tag_spelled_out_is_literal() {
        let mut ids = vec![10, 17];
        ids.extend(SPELLED_OPEN);
        ids.extend([17, 10]);
        let text = decoded("", &ids, END);
        assert_eq!(text.pieces(), [piece("x <tool_call> x", true)]);
    }

    #[test]
    fn a_tag_token_is_markup_between_literal_runs() {
        let text = decoded("", &[10, 18, 10, 10, 19, 10], END);
        assert_eq!(
            text.pieces(),
            [
                piece("x", true),
                piece("<tool_call>", false),
                piece("xx", true),
                piece("</tool_call>", false),
                piece("x", true),
            ]
        );
    }

    /// The tag and its quotation side by side: one markup piece, the other
    /// literal, though the text reads `<tool_call>` twice.
    #[test]
    fn the_token_and_its_quotation_decode_apart() {
        let mut ids = vec![18];
        ids.extend(SPELLED_OPEN);
        let text = decoded("", &ids, END);
        assert_eq!(text.text(), "<tool_call><tool_call>");
        assert_eq!(
            text.pieces(),
            [piece("<tool_call>", false), piece("<tool_call>", true)]
        );
    }

    /// The written half leads, as markup — it is what the caller wrote.
    #[test]
    fn the_written_half_comes_first_as_markup() {
        let text = decoded("<tool_call>x", &[10, 19], END);
        assert_eq!(
            text.pieces(),
            [
                piece("<tool_call>x", false),
                piece("x", true),
                piece("</tool_call>", false),
            ]
        );
    }

    #[test]
    fn the_turn_end_leaves_no_piece() {
        assert_eq!(decoded("", &[10, 20], END).pieces(), [piece("x", true)]);
        assert_eq!(
            decoded("", &[10, 20], &[]).pieces(),
            [piece("x", true), piece("<|im_end|>", false)]
        );
    }

    /// **The live failure.** A tag the tokenizer flags special is still a tag
    /// the model wrote: it is kept, as markup, where skipping special tokens
    /// dropped it and left the reasoning reading as the reply.
    #[test]
    fn a_tag_flagged_special_is_kept() {
        assert_eq!(
            decoded("", &[21, 10, 18, 10, 19, 20], END).pieces(),
            [
                piece("<think>", false),
                piece("x", true),
                piece("<tool_call>", false),
                piece("x", true),
                piece("</tool_call>", false),
            ]
        );
    }

    /// Encoding the decode gives back the ids — the pieces are exactly the
    /// split the ids carried.
    #[test]
    fn encoding_the_decode_gives_back_the_ids() {
        let mut ids = vec![10, 18, 10];
        ids.extend(SPELLED_OPEN);
        ids.extend([19, 17]);
        ids.extend(SPELLED_OPEN);
        let markup = fixture();
        let literal = literal_tokenizer(&markup);
        let text = decoded("", &ids, &[]);
        assert_eq!(
            Vec::from(encode_pieces(&markup, &literal, &text).unwrap()),
            ids
        );
    }

    /// ChatML's delimiters are the ones the tokenizer holds as added tokens:
    /// `<|im_end|>` here, `<|im_start|>` and `<|endoftext|>` being absent, and
    /// the end ids once each.
    #[test]
    fn the_delimiters_are_the_dialects_added_tokens() {
        let t = fixture();
        assert_eq!(Delimiters::of(&t, &Dialect::chat_ml(), &[]).ids(), [20]);
        assert_eq!(Delimiters::of(&t, &Dialect::chat_ml(), &[20]).ids(), [20]);
        assert_eq!(Delimiters::of(&t, &Dialect::chat_ml(), &[7]).ids(), [7, 20]);
    }

    /// A dialect whose markers are spelled from ordinary tokens has no
    /// delimiter but its ends.
    #[test]
    fn a_spelled_marker_is_no_delimiter() {
        let t = fixture();
        assert_eq!(
            Delimiters::of(&t, &Dialect::llama2(), &[]).ids(),
            [] as [u32; 0]
        );
        assert_eq!(Delimiters::none().ids(), [] as [u32; 0]);
    }

    /// The flagged `<think>` is decoded and the delimiter is not.
    #[test]
    fn decode_text_keeps_all_but_the_delimiters() {
        let t = fixture();
        assert_eq!(
            decode_text(&t, &[21, 10, 18, 20], &[20]).unwrap(),
            "<think>x<tool_call>"
        );
        assert_eq!(
            decode_text(&t, &[21, 10, 20], &[]).unwrap(),
            "<think>x<|im_end|>"
        );
    }

    #[test]
    fn no_ids_is_the_written_half_alone() {
        assert_eq!(decoded("ab", &[], END).pieces(), [piece("ab", false)]);
        assert_eq!(decoded("", &[], END), TurnText::default());
    }
}
