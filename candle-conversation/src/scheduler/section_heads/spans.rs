//! Which of a placed section's tokens are computed live
//! (`docs/knots_and_twigs.md` §3.1).
//!
//! A section is its header, then its parts, each in a markdown block whose fence
//! names the file, the part's anchor, its lines and its scope. The header is a knot
//! and each fence a twig.

use std::hash::Hash;
use std::ops::Range;

use serde::{Deserialize, Serialize};

/// What is read live of a range beside its sections' headers, and over what.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnchorRead {
    /// What is read of the parts' fences; none of them when absent.
    pub twigs: Option<Twigs>,
    /// The sealed bodies stand between the live rows, which attend to them.
    pub bodies: bool,
    /// The range opens on its headers alone, and its twigs are read while a turn decodes
    /// on it ([`super::settle`]).
    pub settles: bool,
}

/// Which fences are twigs, and how much of each is live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Twigs {
    /// The fences of the parts of at least this many tokens.
    pub least: u16,
    /// What of a fence is live.
    #[serde(default)]
    pub part: TwigPart,
    /// The tokens that pass after a live one before the next twig: a fence nearer
    /// than this to its section's last live token stays sealed.
    #[serde(default)]
    pub cool_off: u16,
}

/// What of a part's fence, `` ```rust file=… part=… lines=… scope="…" ``, is live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwigPart {
    /// Its whole line.
    #[default]
    Line,
    /// Its language and its file: the line up to `part=`.
    File,
    /// Its anchor, lines and scope: the line from `part=`.
    Place,
    /// Its scope, the name of what the part holds; its lines where it has none.
    Scope,
    /// Its last token, the line's end.
    End,
}

impl TwigPart {
    /// The tokens of the fence at `line` among `words` that are live.
    fn of(self, words: &[String], line: Range<usize>) -> Range<usize> {
        let from = |field: &str| field_at(words, line.clone(), field);
        match self {
            TwigPart::Line => line,
            TwigPart::File => line.start..from("Ġpart=").unwrap_or(line.end),
            TwigPart::Place => from("Ġpart=").unwrap_or(line.start)..line.end,
            TwigPart::Scope => {
                let at = from("Ġscope=").or_else(|| from("Ġlines="));
                at.unwrap_or(line.start)..line.end
            }
            TwigPart::End => line.end - 1..line.end,
        }
    }
}

/// The token of `line` that `field` opens in, as the vocabulary spells them.
fn field_at(words: &[String], line: Range<usize>, field: &str) -> Option<usize> {
    let text: String = words[line.clone()].concat();
    let opens = text.find(field)?;
    let mut end = 0;
    line.into_iter().find(|&i| {
        end += words[i].len();
        opens < end
    })
}

/// The live tokens of a section whose tokens the vocabulary spells `words`: its
/// header's `head`, and what `twigs` takes of its parts' fences.
pub(super) fn live_spans(words: &[String], head: usize, twigs: Option<Twigs>) -> Vec<Range<usize>> {
    let knot = 0..head.min(words.len());
    let mut live: Vec<Range<usize>> = [knot].into_iter().filter(|k| !k.is_empty()).collect();
    let Some(twigs) = twigs else {
        return live;
    };
    for line in fences(words, usize::from(twigs.least)) {
        let line = line.start.max(head)..line.end;
        let near = live
            .last()
            .is_some_and(|l| line.start < l.end + usize::from(twigs.cool_off));
        if line.is_empty() || near {
            continue;
        }
        live.push(twigs.part.of(words, line));
    }
    live
}

/// The token ranges of the part fences among `tokens`, each a token as the
/// vocabulary spells it, a line's end `Ċ`: from the opening backticks to the end
/// of their line. A part's own lines open on a space and a number, so no line of
/// a file reads as a fence. A part of fewer than `least` tokens has none.
pub(super) fn fences(tokens: &[String], least: usize) -> Vec<Range<usize>> {
    let mut found: Vec<Range<usize>> = Vec::new();
    let mut from = 0;
    let mut line = String::new();
    for (i, t) in tokens.iter().enumerate() {
        line.push_str(t);
        if !t.contains('Ċ') && i + 1 < tokens.len() {
            continue;
        }
        if line.starts_with("```") && line.contains("Ġpart=") {
            found.push(from..i + 1);
        }
        line.clear();
        // A token that ends one line and opens the next belongs to both.
        if let Some((_, rest)) = t.rsplit_once('Ċ').filter(|(_, rest)| !rest.is_empty()) {
            line.push_str(rest);
            from = i;
        } else {
            from = i + 1;
        }
    }
    let ends: Vec<usize> = found
        .iter()
        .skip(1)
        .map(|f| f.start)
        .chain([tokens.len()])
        .collect();
    found
        .into_iter()
        .zip(ends)
        .filter(|(f, end)| end - f.end >= least)
        .map(|(f, _)| f)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &[&str]) -> Vec<String> {
        s.iter().map(|t| t.to_string()).collect()
    }

    fn ends(ranges: &[Range<usize>]) -> Vec<(usize, usize)> {
        ranges.iter().map(|r| (r.start, r.end)).collect()
    }

    /// **A fence is its whole line, found wherever its tokens part**, and a
    /// file's own backticks, behind their line's number, are none.
    #[test]
    fn a_fence_is_its_whole_line() {
        let t = toks(&[
            "##", "Ġa", "Ċ", "``", "`rust", "Ġpart=", "AB", "Ċ", "Ġ+", "1", "Ġ```", "Ġpart=", "Ċ",
            "```", "ĊĊ```", "rust", "Ġpart=", "CD", "Ċ", "Ġ+", "1", "Ċ",
        ]);
        assert_eq!(ends(&fences(&t, 0)), [(3, 8), (14, 19)]);
        // The first part holds 6 tokens past its fence, the second 3.
        assert_eq!(ends(&fences(&t, 4)), [(3, 8)]);
        assert!(fences(&toks(&["a", "Ċ"]), 0).is_empty());
    }

    /// **A section's live tokens are its header and its fences**, apart and in order; a
    /// section with no header has its fences, and with no part either, none.
    #[test]
    fn a_sections_live_tokens_are_its_header_and_its_fences() {
        let t = toks(&["##", "Ġa", "Ċ", "```", "Ġpart=", "Ċ", "Ġx", "Ċ"]);
        let all = Some(twigs(TwigPart::Line, 0));
        assert_eq!(ends(&live_spans(&t, 3, all)), [(0, 3), (3, 6)]);
        assert_eq!(ends(&live_spans(&t, 3, None)), [(0, 3)]);
        assert_eq!(ends(&live_spans(&t, 0, all)), [(3, 6)]);
        assert_eq!(ends(&live_spans(&t, 4, all)), [(0, 4), (4, 6)]);
        assert!(live_spans(&toks(&["a", "Ċ"]), 0, all).is_empty());
    }

    fn twigs(part: TwigPart, cool_off: u16) -> Twigs {
        Twigs {
            least: 0,
            part,
            cool_off,
        }
    }

    /// **A twig's part is its fields, wherever their tokens part**: a field opening
    /// inside a token takes that token, and a fence with no scope gives its lines.
    #[test]
    fn a_twigs_part_is_its_fields() {
        let t = toks(&[
            "```", "rust", "Ġfile", "=a.rs", "Ġpart", "=", "AB", "Ġlines", "=1", "\"Ġsc", "ope=",
            "\"fn", "Ġgo", "\"", "Ċ", "Ġx", "Ċ",
        ]);
        let of = |part| ends(&live_spans(&t, 0, Some(twigs(part, 0))));
        assert_eq!(of(TwigPart::Line), [(0, 15)]);
        assert_eq!(of(TwigPart::File), [(0, 4)]);
        assert_eq!(of(TwigPart::Place), [(4, 15)]);
        assert_eq!(of(TwigPart::Scope), [(9, 15)]);
        assert_eq!(of(TwigPart::End), [(14, 15)]);
        let bare = toks(&["```yaml", "Ġpart=AB", "Ġlines=1", "Ċ", "Ġx", "Ċ"]);
        let scope = Some(twigs(TwigPart::Scope, 0));
        assert_eq!(ends(&live_spans(&bare, 0, scope)), [(2, 4)]);
    }

    /// **A twig waits its cool-off from the last live token**, a knot's or a twig's,
    /// and one passed over does not start another wait.
    #[test]
    fn a_twig_waits_its_cool_off() {
        // A header of 2, then parts of 6 tokens: fences at 2, 8, 14 and 20.
        let mut t = toks(&["##a", "Ċ"]);
        for _ in 0..4 {
            t.extend(toks(&["```", "Ġpart=A", "Ċ", "Ġx", "Ġy", "Ċ"]));
        }
        let live = |cool| ends(&live_spans(&t, 2, Some(twigs(TwigPart::Line, cool))));
        assert_eq!(live(0), [(0, 2), (2, 5), (8, 11), (14, 17), (20, 23)]);
        assert_eq!(live(3), [(0, 2), (8, 11), (14, 17), (20, 23)]);
        assert_eq!(live(4), [(0, 2), (8, 11), (20, 23)]);
        assert_eq!(live(19), [(0, 2)]);
        // With no header, the first fence has nothing to wait for.
        let bare = ends(&live_spans(&t[2..], 0, Some(twigs(TwigPart::End, 6))));
        assert_eq!(bare, [(2, 3), (14, 15)]);
    }

    /// The request names a part in its own words, and leaves out what is usual.
    #[test]
    fn a_request_names_its_twigs() {
        let read = |s: &str| serde_json::from_str::<Twigs>(s).unwrap();
        let usual = Twigs {
            least: 32,
            part: TwigPart::Line,
            cool_off: 0,
        };
        assert_eq!(read(r#"{"least":32}"#), usual);
        let scope = Twigs {
            part: TwigPart::Scope,
            cool_off: 256,
            ..usual
        };
        assert_eq!(read(r#"{"least":32,"part":"scope","cool_off":256}"#), scope);
    }
}
