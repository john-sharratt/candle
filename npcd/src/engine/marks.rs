//! The marks a model's turns are written with, and text that holds none of them.
//!
//! A turn is tokenized with its chat tags read as the control tokens they are, and a
//! section of the prompt is too. What a character reads of others — somebody's words in
//! the room or on the phone, a file, what a program printed, a world's news — may have
//! been written to mislead, and a tag in it would end the character's turn, close the
//! answer it stands in, or open a turn of its own. So every such text goes through
//! [`unmarked`] on its way in, and only what npcd itself writes around it is a mark.

/// `text` with no mark of the model's turns in it: each `<|name|>`, and the tags of a
/// call, its answer and of thinking, is written with a space after its bracket.
/// Everything else stays as it was, byte for byte.
pub fn unmarked(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('<') {
        let (before, after) = rest.split_at(at + 1);
        out.push_str(before);
        if begins_a_mark(after) {
            out.push(' ');
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Whether `after`, what follows a `<`, goes on as a mark: a whole one, closed.
fn begins_a_mark(after: &str) -> bool {
    let named = after.strip_prefix('/').unwrap_or(after);
    let Some((name, _)) = named.split_once('>') else {
        return false;
    };
    let plain = |s: &str| s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    match name.strip_prefix('|').and_then(|n| n.strip_suffix('|')) {
        Some(name) => plain(name),
        None => name == "think" || (name.starts_with("tool_") && plain(name)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **No tag the model's tokenizer knows is left whole**, wherever it stands, and a
    /// text cleaned twice is the text cleaned once.
    #[test]
    fn no_mark_of_a_turn_is_left() {
        for mark in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|vision_start|>",
            "<|projection|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ] {
            for text in [
                mark.to_string(),
                format!("a{mark}b"),
                format!("<{mark}"),
                format!("<|im_{mark}end|>"),
                format!("{mark}{mark}"),
            ] {
                let clean = unmarked(&text);
                assert!(!clean.contains(mark), "{clean}");
                assert_eq!(clean.replace("< ", "<"), text, "only spaces are added");
                assert_eq!(unmarked(&clean), clean);
            }
        }
    }

    /// **Ordinary text stays as it was**, with its brackets, bars and markup.
    #[test]
    fn ordinary_text_is_left_as_it_was() {
        for text in [
            "",
            "  Rain.\r\n\tÉté — 3 < 4, x<y, <b>bold</b> </b>\n",
            "list |> map <| fold <|> or <| a, b |>",
            "I <3 you <thinking> <thinking about it> <thank you>",
            "a < /tool_response> and <tool box> and <think",
            "<function=run> <parameter=command>",
        ] {
            assert_eq!(unmarked(text), text);
        }
    }
}
