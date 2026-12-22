//! The order a knowledge-base kind's choice takes its ranked sections in, a
//! placed section held against challengers within a margin
//! (`docs/placed_section_layout.md` §3.5c).

use crate::files::SectionKey;

/// How much stronger than a placed section a challenger must be to take its
/// place in a kind's choice: a quarter. The sections at a kind's cut sit
/// within a few points of one another, many at the momentum's ceiling, and
/// without a margin a file came in and another went out at nearly every
/// boundary of a thinking turn — on BlackWorld (2026-12-21) at 306K
/// positions, 395 relayouts a minute, two to four marginal sections trading
/// places each time around a core that never moved, and 22% of the wall
/// clock spent laying the slot out again.
pub(crate) const PLACED_HOLD: f32 = 0.25;

/// `ranked` (strongest first) in the order a kind's choice takes it: a
/// section `placed` already counts its momentum raised by [`PLACED_HOLD`],
/// ties by key. The momenta themselves are left as they are.
pub(crate) fn held_order(
    ranked: &[(SectionKey, f32)],
    placed: impl Fn(SectionKey) -> bool,
) -> Vec<(SectionKey, f32)> {
    let mut out: Vec<(SectionKey, f32, f32)> = ranked
        .iter()
        .map(|&(k, m)| {
            let held = if placed(k) {
                m * (1.0 + PLACED_HOLD)
            } else {
                m
            };
            (k, m, held)
        })
        .collect();
    out.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    out.into_iter().map(|(k, m, _)| (k, m)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A placed section keeps its place against a challenger within the
    /// hold, and yields to one past it.** Placed `1` at 800 against `2` at
    /// 900 holds (800 · 1.25 = 1000 > 900); against `3` at 1100 it yields; a
    /// tie at the ceiling goes to the placed one, whatever the keys.
    #[test]
    fn a_placed_section_yields_only_past_the_hold() {
        let k = SectionKey;
        let ranked = [(k(3), 1100.0), (k(2), 900.0), (k(1), 800.0)];
        assert_eq!(
            held_order(&ranked, |s| s == k(1)),
            vec![(k(3), 1100.0), (k(1), 800.0), (k(2), 900.0)]
        );
        let tied = [(k(1), 1000.0), (k(2), 1000.0)];
        assert_eq!(
            held_order(&tied, |s| s == k(2)),
            vec![(k(2), 1000.0), (k(1), 1000.0)]
        );
        assert_eq!(held_order(&tied, |_| false), tied.to_vec());
    }
}
