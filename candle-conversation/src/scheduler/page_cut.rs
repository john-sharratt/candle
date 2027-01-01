//! Where a wave prefill's chunk stops so each page break lands on a page edge.
//!
//! A forward pools the index rows of every token it carries into the open page,
//! so a page can only close between two forwards. The single-sequence prefill
//! splits its span at every break token for that reason (`break_pieces`); a
//! creeping wave group carries each member's prompt in chunks, so the same cut is
//! made by ending a member's chunk just past the first break it would cross. The
//! next chunk then opens the next page, and the user record, its `<|im_end|>`
//! included, occupies whole pages that it can be placed with alone
//! (`docs/hit_driven_projection.md` §8.1).
//!
//! A prompt may hold the beginning of the assistant's own text, and that text may
//! open with a break: the `<think>` of a turn whose reasoning begins in its prefill.
//! The reasoning span starts at the assistant's text, so the page ends ahead of that
//! token and not behind it (`docs/thinking_span_projection.md` §8.2b).

/// Whether a page ends just before token `at` of `tokens`, whose assistant text begins
/// at `body`: behind every break token, and for a break the text opens with, ahead of it.
/// A prompt that says nothing of its halves has `body` 0.
fn page_ends(tokens: &[u32], at: usize, body: usize, breaks: &[u32]) -> bool {
    let breaks_at = |i: usize| tokens.get(i).is_some_and(|t| breaks.contains(t));
    if at == 0 {
        return false;
    }
    at == body && breaks_at(at) || breaks_at(at - 1) && (body == 0 || at - 1 != body)
}

/// How far a chunk of `tokens` starting at `offset` advances when it may carry
/// at most `advance` rows: to the first page end among them ([`page_ends`]), or all
/// `advance` when none falls before its last row. A break that is the chunk's own last
/// row cuts nothing, exactly as `break_pieces` leaves a trailing break in its piece.
pub(super) fn break_advance(
    tokens: &[u32],
    offset: usize,
    advance: usize,
    body: usize,
    breaks: &[u32],
) -> usize {
    let end = offset.saturating_add(advance).min(tokens.len());
    (offset + 1..end)
        .find(|&at| page_ends(tokens, at, body, breaks))
        .map_or(advance, |at| at - offset)
}

/// Whether a chunk of `tokens` committed up to `end` closes its member's page: one ends
/// there and the prompt goes on. The prompt's last chunk closes none — the turn's first
/// generated token opens the next page.
pub(super) fn chunk_closes_page(tokens: &[u32], end: usize, body: usize, breaks: &[u32]) -> bool {
    end < tokens.len() && page_ends(tokens, end, body, breaks)
}

#[cfg(test)]
mod tests {
    use super::{break_advance, chunk_closes_page};

    const IM_END: u32 = 900;
    const THINK: u32 = 901;
    const THINK_END: u32 = 902;
    const BREAKS: [u32; 3] = [THINK, THINK_END, IM_END];

    /// A user record of 91 tokens ending on its `<|im_end|>`, then an 18-token
    /// assistant opener carrying a closed think block — the npcd turn whose
    /// first page measured 109 against an edge of 91.
    fn npcd_turn() -> Vec<u32> {
        let mut t = vec![1u32; 90];
        t.push(IM_END);
        t.extend([2, 3, 4, THINK, 5]);
        t.push(THINK_END);
        t.extend([6u32; 12]);
        assert_eq!(t.len(), 109);
        t
    }

    /// Chunk widths a creep takes through `tokens` at `pass` rows a chunk.
    fn chunks(tokens: &[u32], pass: usize, body: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut off = 0;
        while off < tokens.len() {
            let a = break_advance(tokens, off, pass.min(tokens.len() - off), body, &BREAKS);
            out.push(a);
            off += a;
        }
        out
    }

    /// **The first chunk ends at the edge between the records: 91, not 109.**
    /// Then one chunk per break, the same pieces `break_pieces` cuts.
    #[test]
    fn the_first_chunk_ends_at_the_user_records_edge() {
        let t = npcd_turn();
        assert_eq!(chunks(&t, 512, 0), vec![91, 4, 2, 12]);
    }

    /// **A break the assistant's text opens with begins a page**, in as many chunks: the
    /// reasoning span starts at that text, and is taken out by whole pages.
    #[test]
    fn a_page_ends_ahead_of_the_think_block_a_prompt_opens() {
        let t = npcd_turn();
        assert_eq!(t[94], THINK);
        assert_eq!(chunks(&t, 512, 94), vec![91, 3, 3, 12]);
        // A pass that ends on the edge by itself, and one that begins there.
        assert_eq!(break_advance(&t, 91, 3, 94, &BREAKS), 3);
        assert_eq!(break_advance(&t, 94, 1, 94, &BREAKS), 1);
        assert!(chunk_closes_page(&t, 94, 94, &BREAKS));
        assert!(!chunk_closes_page(&t, 95, 94, &BREAKS));
        // Text that opens with a word is no edge.
        assert_eq!(chunks(&t, 512, 93), vec![91, 4, 2, 12]);
    }

    /// A pass narrower than the user record cuts on the pass, and the edge still
    /// lands on a chunk boundary.
    #[test]
    fn a_narrow_pass_still_lands_a_chunk_on_the_edge() {
        let t = npcd_turn();
        assert_eq!(chunks(&t, 40, 0), vec![40, 40, 11, 4, 2, 12]);
    }

    /// A break that is the chunk's last row is no cut; with no break tokens — a
    /// model keeping no positional index — nothing is cut at all.
    #[test]
    fn a_trailing_break_and_no_breaks_cut_nothing() {
        let t = [1, 2, IM_END, 3];
        assert_eq!(break_advance(&t, 0, 3, 0, &BREAKS), 3);
        assert_eq!(break_advance(&t, 0, 4, 0, &[]), 4);
        assert_eq!(break_advance(&t, 0, 4, 0, &BREAKS), 3);
    }

    /// The cut is found from the chunk's own offset, never from an earlier break.
    #[test]
    fn the_cut_is_relative_to_the_chunk() {
        let t = [IM_END, 1, 2, IM_END, 3];
        assert_eq!(break_advance(&t, 1, 4, 0, &BREAKS), 3);
    }

    /// A chunk ending on a break closes the page while the prompt goes on, and
    /// the prompt's last chunk leaves the close to its first generated token.
    #[test]
    fn a_chunk_closes_its_page_only_with_more_to_come() {
        assert!(chunk_closes_page(&[1, IM_END, 3], 2, 0, &BREAKS));
        assert!(!chunk_closes_page(&[1, IM_END], 2, 0, &BREAKS));
        assert!(!chunk_closes_page(&[1, 2, 3], 2, 0, &BREAKS));
        assert!(!chunk_closes_page(&[1, IM_END, 3], 2, 0, &[]));
    }
}
