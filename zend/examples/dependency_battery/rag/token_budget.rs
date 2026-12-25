//! R2's files block: R1's ranking packed as R1's is (`context.rs` — best
//! first, each block under its path's header and closed by a blank line),
//! under the budget the memory itself places files by,
//! [`MEMORY_BUDGET_TOKENS`], counted in the model's own tokens.
//!
//! R1's budget is a count of characters at four a token. The memory's is a
//! count of tokens, and source text runs nearer three characters a token, so a
//! character budget of the same number holds less than the memory places. Here
//! every block is counted by the tokenizer the model reads it with
//! ([`ModelTokens`]): a file goes in whole while its block fits what is left,
//! the file that does not fit is cut to the longest prefix that does, and no
//! file follows it. The block as a whole is then counted once more, and the
//! last file shortened until the whole is within the budget.

use std::path::Path;

use anyhow::anyhow;
use candle_conversation::provenance::three_phase::formulas::BUDGET;
use tokenizers::Tokenizer;

use super::context::{header, Packed, RetrievedFile};

/// The tokens R2's files block holds at most: what the memory's files range
/// places past its seed files.
pub const MEMORY_BUDGET_TOKENS: usize = BUDGET;

/// What closes a block.
const CLOSE: &str = "\n\n";

/// How text is counted in tokens.
pub trait Count: Sync {
    /// The tokens of `text`, counted alone.
    fn tokens(&self, text: &str) -> anyhow::Result<usize>;

    /// The bytes of `text`'s longest prefix of at most `tokens` tokens, ending
    /// on a character.
    fn prefix(&self, text: &str, tokens: usize) -> anyhow::Result<usize>;
}

/// The model's tokenizer, counting text as the model reads it: no special
/// token added, nothing truncated.
pub struct ModelTokens(Tokenizer);

impl ModelTokens {
    /// The tokenizer of the `tokenizer.json` at `path`.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| anyhow!("reading the tokenizer {}: {e}", path.display()))?;
        Self::of(tokenizer)
    }

    /// `tokenizer`, with any truncation or padding its file configures off.
    pub fn of(mut tokenizer: Tokenizer) -> anyhow::Result<Self> {
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("the tokenizer's truncation: {e}"))?;
        tokenizer.with_padding(None);
        Ok(Self(tokenizer))
    }
}

impl Count for ModelTokens {
    fn tokens(&self, text: &str) -> anyhow::Result<usize> {
        let encoding = self
            .0
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing: {e}"))?;
        Ok(encoding.len())
    }

    fn prefix(&self, text: &str, tokens: usize) -> anyhow::Result<usize> {
        let encoding = self
            .0
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing: {e}"))?;
        let offsets = encoding.get_offsets();
        if offsets.len() <= tokens {
            return Ok(text.len());
        }
        let mut end = match tokens {
            0 => 0,
            n => offsets[n - 1].1.min(text.len()),
        };
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        Ok(end)
    }
}

/// `body` without its last character.
fn without_last(body: &str) -> &str {
    match body.char_indices().next_back() {
        Some((at, _)) => &body[..at],
        None => body,
    }
}

/// One file's block: its header, `body` and the closing blank line.
fn block(path: &str, body: &str) -> String {
    format!("{}{body}{CLOSE}", header(path))
}

/// `ranked` — `(rank, path, score, text)`, best first — packed under `budget`
/// tokens as `count` counts them, and the tokens the whole block comes to.
pub fn pack_tokens(
    ranked: impl IntoIterator<Item = (u32, String, f64, String)>,
    budget: usize,
    count: &dyn Count,
) -> anyhow::Result<(Packed, usize)> {
    let mut out = Packed::default();
    let mut left = budget;
    // The last file's place in the text, to shorten it by if the whole runs
    // over: where its body starts, and whether it was cut.
    let mut last_body_at = 0;
    for (rank, path, score, text) in ranked {
        let whole = block(&path, &text);
        let n = count.tokens(&whole)?;
        if n <= left {
            last_body_at = out.text.len() + header(&path).len();
            out.text.push_str(&whole);
            left -= n;
            out.files.push(RetrievedFile {
                path,
                rank,
                score,
                chars: text.chars().count(),
                cut: false,
                answer_file: false,
            });
            continue;
        }
        // The file that reaches the budget: the longest prefix whose block
        // fits what is left, and nothing after it.
        let fixed = count.tokens(&block(&path, ""))?;
        if left <= fixed {
            break;
        }
        let mut body = &text[..count.prefix(&text, left - fixed)?];
        while !body.is_empty() && count.tokens(&block(&path, body))? > left {
            body = without_last(body);
        }
        if !body.is_empty() {
            last_body_at = out.text.len() + header(&path).len();
            out.text.push_str(&block(&path, body));
            out.files.push(RetrievedFile {
                path,
                rank,
                score,
                chars: body.chars().count(),
                cut: true,
                answer_file: false,
            });
        }
        break;
    }
    // Blocks counted one by one need not sum to the whole's count: the whole
    // is what the model reads, so it is what the budget holds.
    let mut total = count.tokens(&out.text)?;
    while total > budget {
        let Some(last) = out.files.last_mut() else {
            break;
        };
        let body = &out.text[last_body_at..out.text.len() - CLOSE.len()];
        // As many tokens fewer as the whole is over, and a character at least.
        let keep = count.tokens(body)?.saturating_sub(total - budget);
        let shorter = count.prefix(body, keep)?.min(without_last(body).len());
        if shorter == 0 {
            // Nothing of the last file is left: it goes, header and all.
            let head = header(&last.path).len();
            out.text.truncate(last_body_at - head);
            out.files.pop();
            total = count.tokens(&out.text)?;
            break;
        }
        last.chars = body[..shorter].chars().count();
        last.cut = true;
        out.text.truncate(last_body_at + shorter);
        out.text.push_str(CLOSE);
        total = count.tokens(&out.text)?;
    }
    Ok((out, total))
}

#[cfg(test)]
mod tests {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    use super::*;

    /// A tokenizer whose tokens are a text's words and punctuation marks, as
    /// `Whitespace` splits them: `=== a ===` is three, `x y z` three, and a
    /// run of line ends none.
    fn words() -> ModelTokens {
        let vocab = [("[UNK]".to_string(), 0u32)].into_iter().collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut t = Tokenizer::new(model);
        t.with_pre_tokenizer(Some(Whitespace {}));
        ModelTokens::of(t).unwrap()
    }

    fn file(rank: u32, path: &str, text: &str) -> (u32, String, f64, String) {
        (rank, path.into(), 10.0 - rank as f64, text.into())
    }

    /// **The budget is the memory's own**: the tokens its files range places
    /// past the seed files.
    #[test]
    fn the_budget_is_the_memorys() {
        assert_eq!(MEMORY_BUDGET_TOKENS, 180_224);
    }

    /// **The tokenizer counts and cuts on its own tokens**: a header is three,
    /// a prefix of two tokens of `one two three` ends after `two`, and a
    /// prefix ends on a character whatever its bytes.
    #[test]
    fn the_model_tokenizer_counts_and_cuts() {
        let t = words();
        assert_eq!(t.tokens("one two three").unwrap(), 3);
        assert_eq!(t.tokens("=== a ===\n").unwrap(), 3);
        assert_eq!(t.tokens("").unwrap(), 0);
        assert_eq!(t.prefix("one two three", 2).unwrap(), "one two".len());
        assert_eq!(t.prefix("one two three", 3).unwrap(), "one two three".len());
        assert_eq!(t.prefix("one two three", 9).unwrap(), "one two three".len());
        assert_eq!(t.prefix("one two three", 0).unwrap(), 0);
        // `é` is two bytes: the prefix of one token ends after it, on a
        // character.
        let text = "é two";
        let end = t.prefix(text, 1).unwrap();
        assert_eq!(&text[..end], "é");
    }

    /// **Files go in whole while they fit, and the one that reaches the budget
    /// is cut to the tokens left.** A header is three tokens. Under 12: file a
    /// (3 + 3) leaves 6; file b's header takes 3, so 3 of its 5 words go in,
    /// and file c never does.
    #[test]
    fn files_fill_the_budget_in_tokens() {
        let (p, total) = pack_tokens(
            [
                file(1, "a", "x y z"),
                file(2, "b", "p q r s t"),
                file(3, "c", "u"),
            ],
            12,
            &words(),
        )
        .unwrap();
        assert_eq!(p.text, "=== a ===\nx y z\n\n=== b ===\np q r\n\n");
        assert_eq!(total, 12);
        assert_eq!(
            p.files,
            vec![
                RetrievedFile {
                    path: "a".into(),
                    rank: 1,
                    score: 9.0,
                    chars: 5,
                    cut: false,
                    answer_file: false,
                },
                RetrievedFile {
                    path: "b".into(),
                    rank: 2,
                    score: 8.0,
                    chars: 5,
                    cut: true,
                    answer_file: false,
                },
            ]
        );
    }

    /// **A ranking smaller than the budget goes in whole**, and the count is
    /// what it came to.
    #[test]
    fn a_small_ranking_is_carried_whole() {
        let (p, total) =
            pack_tokens([file(1, "a", "x y"), file(2, "b", "z")], 100, &words()).unwrap();
        assert_eq!(p.text, "=== a ===\nx y\n\n=== b ===\nz\n\n");
        assert_eq!(total, 9);
        assert!(p.files.iter().all(|f| !f.cut));
    }

    /// **No room for a header and a token carries nothing more**: under 9,
    /// file a takes 6 and file b's header alone would take the 3 left.
    #[test]
    fn a_header_with_no_room_for_text_is_not_carried() {
        let (p, total) =
            pack_tokens([file(1, "a", "x y z"), file(2, "b", "p q")], 9, &words()).unwrap();
        assert_eq!(p.text, "=== a ===\nx y z\n\n");
        assert_eq!((total, p.files.len()), (6, 1));
        let (none, total) = pack_tokens([file(1, "a", "x")], 3, &words()).unwrap();
        assert_eq!((none, total), (Packed::default(), 0));
    }

    /// A counter under which blocks counted one by one come to less than the
    /// whole: every block after the first costs one more token where it joins
    /// the one before.
    struct Joined(ModelTokens);

    impl Count for Joined {
        fn tokens(&self, text: &str) -> anyhow::Result<usize> {
            let joins = text.matches("\n\n===").count();
            Ok(self.0.tokens(text)? + joins)
        }

        fn prefix(&self, text: &str, tokens: usize) -> anyhow::Result<usize> {
            self.0.prefix(text, tokens)
        }
    }

    /// **The whole block is what the budget holds**: where the blocks' own
    /// counts sum to the budget and the whole comes to one more, the last file
    /// gives up text until the whole fits, and is marked cut.
    #[test]
    fn the_whole_block_is_held_to_the_budget() {
        let (p, total) = pack_tokens(
            [file(1, "a", "x y z"), file(2, "b", "p q r")],
            12,
            &Joined(words()),
        )
        .unwrap();
        assert_eq!(p.text, "=== a ===\nx y z\n\n=== b ===\np q\n\n");
        assert_eq!(total, 12);
        assert_eq!(
            p.files.iter().map(|f| (f.chars, f.cut)).collect::<Vec<_>>(),
            vec![(5, false), (3, true)]
        );
    }
}
