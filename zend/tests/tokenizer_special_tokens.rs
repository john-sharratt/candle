//! A reply's reasoning and call tags survive the engine's decode for the model
//! zend runs, whatever its tokenizer flags special.
//!
//! The `special` flag says which tokens a decode that skips special tokens
//! drops. Qwen3's `tokenizer.json` leaves `<think>` and `<tool_call>`
//! unflagged; the `tokenizer-compat/` file Qwen4-35B publishes flags them, and
//! a decode that skipped special tokens lost every tag a reply's reasoning and
//! calls are read by. The engine's decode leaves out only the dialect's turn
//! delimiters (`candle_conversation::decoded_text::Delimiters`), so the tags are
//! kept and `<|im_end|>` is not. Read from the model cache, where the daemon's
//! pack build puts the pinned tokenizer; skipped, loudly, when it is not there.

use candle_conversation::decoded_text::{decode_text, Delimiters};
use candle_conversation::models::cache_root;
use zend::model::MODEL;

#[test]
fn the_tags_survive_the_engines_decode() {
    let spec = MODEL.spec();
    let path = cache_root()
        .join(spec.tokenizer_repo.replace('/', "--"))
        .join(&spec.tokenizer_file);
    let Ok(tok) = tokenizers::Tokenizer::from_file(&path) else {
        eprintln!("skipping: {} is not in the model cache", path.display());
        return;
    };
    let id = |t: &str| {
        tok.token_to_id(t)
            .unwrap_or_else(|| panic!("{t} is one token in {}", path.display()))
    };
    let end = id("<|im_end|>");
    let mut ids = vec![id("<think>")];
    ids.extend(tok.encode("why", false).unwrap().get_ids());
    ids.push(id("</think>"));
    ids.push(id("<tool_call>"));
    ids.extend(tok.encode("{}", false).unwrap().get_ids());
    ids.push(id("</tool_call>"));
    ids.push(end);

    let delimiters = Delimiters::of(&tok, &spec.dialect, &[end]);
    assert_eq!(
        decode_text(&tok, &ids, delimiters.ids()).unwrap(),
        "<think>why</think><tool_call>{}</tool_call>"
    );
}
