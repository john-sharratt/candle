//! A turn's signature split into contiguous sub-windows at its seams.

/// Contiguous `[start, end)` sub-window bounds over a `len`-token sig, split at
/// sorted, deduped `seams`. An empty `seams` yields one window `[0, len)` — the
/// whole turn. Seams at 0, at/past `len`, or that don't advance are ignored, so
/// a malformed seam can never produce an empty or inverted range.
pub(super) fn subwindow_bounds(len: usize, seams: &[usize]) -> Vec<(usize, usize)> {
    let mut bounds = Vec::with_capacity(seams.len() + 1);
    let mut prev = 0usize;
    for &s in seams {
        if s > prev && s < len {
            bounds.push((prev, s));
            prev = s;
        }
    }
    bounds.push((prev, len));
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subwindow_bounds_splits_and_degrades_gracefully() {
        // No seams → one whole-turn window.
        assert_eq!(subwindow_bounds(688, &[]), vec![(0, 688)]);
        // Interior seams → contiguous, gap-free intervals covering [0, len).
        assert_eq!(
            subwindow_bounds(688, &[100, 300]),
            vec![(0, 100), (100, 300), (300, 688)]
        );
        // Seams at 0, at/past len, and non-advancing duplicates are no-ops — never
        // an empty or inverted range.
        assert_eq!(subwindow_bounds(688, &[0]), vec![(0, 688)]);
        assert_eq!(subwindow_bounds(688, &[688, 900]), vec![(0, 688)]);
        assert_eq!(
            subwindow_bounds(688, &[100, 100]),
            vec![(0, 100), (100, 688)]
        );
        // Empty turn → a single empty window (the caller filters `e > s`).
        assert_eq!(subwindow_bounds(0, &[]), vec![(0, 0)]);
    }
}
