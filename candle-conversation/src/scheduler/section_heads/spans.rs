//! Which of a placed section's tokens are computed live
//! (`docs/knots_and_twigs.md` §3.1).
//!
//! A section is its header, then its parts, each in a markdown block whose fence
//! names the file, the part's anchor, its lines and its scope. The header is a knot
//! and each fence a twig.

use std::hash::Hash;
use std::ops::Range;

/// What is read live of a range beside its sections' headers, and over what.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnchorRead {
    /// The fences of the parts, those of at least this many tokens; none of them when
    /// absent.
    pub twigs: Option<u16>,
    /// The sealed bodies stand between the live rows, which attend to them.
    pub bodies: bool,
}

/// The live tokens of a section whose tokens the vocabulary spells `words`: its
/// header's `head`, and the fences of its parts of at least `twigs` tokens.
pub(super) fn live_spans(words: &[String], head: usize, twigs: Option<u16>) -> Vec<Range<usize>> {
    let knot = 0..head.min(words.len());
    let fences = twigs.map_or(Vec::new(), |least| fences(words, usize::from(least)));
    [knot]
        .into_iter()
        .chain(fences.into_iter().map(|f| f.start.max(head)..f.end))
        .filter(|s| s.start < s.end)
        .collect()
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
        assert_eq!(ends(&live_spans(&t, 3, Some(0))), [(0, 3), (3, 6)]);
        assert_eq!(ends(&live_spans(&t, 3, None)), [(0, 3)]);
        assert_eq!(ends(&live_spans(&t, 0, Some(0))), [(3, 6)]);
        assert_eq!(ends(&live_spans(&t, 4, Some(0))), [(0, 4), (4, 6)]);
        assert!(live_spans(&toks(&["a", "Ċ"]), 0, Some(0)).is_empty());
    }
}
