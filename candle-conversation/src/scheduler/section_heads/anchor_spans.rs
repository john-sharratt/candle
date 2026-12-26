//! Which of a section's tokens are its anchors, and the chunks that hold them
//! (`docs/knots_and_twigs.md` §1).
//!
//! A section is its header, then its parts, each in a markdown block whose fence
//! names the file, the part's anchor, its lines and its scope. The header is a
//! knot and each fence a twig. K/V is held in chunks, so an anchor is computed
//! over the whole chunks its tokens touch.

use std::ops::Range;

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

/// The chunks, of a section whose chunks hold `widths` tokens, that hold the
/// anchors at the token ranges `spans`, ascending: runs of whole chunks, those
/// that meet joined. A run ends where a chunk is not full (`full` tokens): a
/// pass writes chunks full to its last.
pub(super) fn live_chunks(
    widths: &[usize],
    spans: &[Range<usize>],
    full: usize,
) -> Vec<Range<usize>> {
    let mut at = 0;
    let mut live = vec![false; widths.len()];
    for (i, &w) in widths.iter().enumerate() {
        live[i] = spans.iter().any(|s| s.start < at + w && at < s.end);
        at += w;
    }
    let mut out: Vec<Range<usize>> = Vec::new();
    for (i, _) in live.iter().enumerate().filter(|(_, &l)| l) {
        match out.last_mut() {
            Some(r) if r.end == i && widths[i - 1] == full => r.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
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

    /// **An anchor takes the whole chunks it touches**: 30..40 the first two,
    /// 70..80 the third, which joins them; past a short chunk a run ends.
    #[test]
    fn an_anchor_takes_the_chunks_it_touches() {
        let w = [32, 32, 32, 32, 7, 32];
        let live = |spans: &[(usize, usize)]| {
            let spans: Vec<Range<usize>> = spans.iter().map(|&(a, b)| a..b).collect();
            ends(&live_chunks(&w, &spans, 32))
        };
        assert_eq!(live(&[(30, 40)]), [(0, 2)]);
        assert_eq!(live(&[(30, 40), (70, 80)]), [(0, 3)]);
        assert_eq!(live(&[(0, 10), (100, 140)]), [(0, 1), (3, 5), (5, 6)]);
        assert!(live(&[]).is_empty());
    }
}
