//! The forwards a first-KV-layer pass makes over a prompt: at most `pass`
//! rows each, a new one at every row the state restarts at, each marked with
//! whether it carries the state the last one left or starts it over.

use std::ops::Range;

/// One forward of the pass: its rows, and whether its state starts over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::scheduler) struct PassPart {
    pub rows: Range<usize>,
    pub restart: bool,
}

/// The forwards over `len` rows in parts of at most `pass`, a part beginning
/// at each of `restarts` (rows inside `(0, len)`; others are ignored), and
/// those parts starting the state over. The first part starts it over.
pub(in crate::scheduler) fn pass_parts(
    len: usize,
    restarts: &[usize],
    pass: usize,
) -> Vec<PassPart> {
    let pass = pass.max(1);
    let mut cuts: Vec<usize> = restarts
        .iter()
        .copied()
        .filter(|&r| r > 0 && r < len)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut next_cut = cuts.iter().peekable();
    while start < len {
        while next_cut.peek().is_some_and(|&&c| c <= start) {
            next_cut.next();
        }
        let limit = next_cut.peek().map_or(len, |&&c| c);
        let end = (start + pass).min(limit);
        parts.push(PassPart {
            rows: start..end,
            restart: start == 0 || cuts.binary_search(&start).is_ok(),
        });
        start = end;
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(a: usize, b: usize, restart: bool) -> PassPart {
        PassPart {
            rows: a..b,
            restart,
        }
    }

    #[test]
    fn with_no_restarts_the_parts_carry_after_the_first() {
        assert_eq!(
            pass_parts(10, &[], 4),
            vec![part(0, 4, true), part(4, 8, false), part(8, 10, false)]
        );
    }

    #[test]
    fn a_restart_cuts_a_part_and_starts_its_state_over() {
        assert_eq!(
            pass_parts(10, &[6, 0, 10, 6], 4),
            vec![part(0, 4, true), part(4, 6, false), part(6, 10, true)]
        );
    }

    #[test]
    fn a_restart_on_a_part_boundary_adds_no_part() {
        assert_eq!(
            pass_parts(9, &[4], 4),
            vec![part(0, 4, true), part(4, 8, true), part(8, 9, false)]
        );
        assert_eq!(pass_parts(0, &[2], 4), vec![]);
    }
}
