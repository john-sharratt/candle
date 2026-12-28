//! The house in halves: one side lit and the other dark, cut by a line across
//! the floor. The line is laid where the lights leave a gap, near the middle,
//! so a half is parts of the room — the kitchen and the entrance, say — and
//! not a track sawn through. It may change sides, and it may turn.

use super::super::colour::Glow;
use super::super::light::Light;
use super::along;

/// Which lights are on the side toward `bearing`, with at least a third of
/// them on each.
pub fn side(lights: &[Light], bearing: f64) -> Vec<bool> {
    let n = lights.len();
    let far = along(lights, bearing);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| far[b].total_cmp(&far[a]));
    let least = n.div_ceil(3).max(1);
    let gap = |k: usize| far[order[k - 1]] - far[order[k]];
    let off_middle = |k: usize| (2 * k).abs_diff(n);
    let cut = (least..=n.saturating_sub(least))
        .filter(|k| *k < n)
        .max_by(|&a, &b| {
            // To the millionth, so that equal gaps are told by the middle.
            let of = |k| (gap(k) * 1e6).round();
            of(a)
                .total_cmp(&of(b))
                .then(off_middle(b).cmp(&off_middle(a)))
        })
        .unwrap_or(n);
    let mut on = vec![false; n];
    order[..cut].iter().for_each(|&i| on[i] = true);
    on
}

/// Every light's glow with the side toward `bearing` in `colour`, the other
/// dark.
pub fn half(lights: &[Light], colour: Glow, bearing: f64) -> Vec<Glow> {
    side(lights, bearing)
        .into_iter()
        .map(|on| if on { colour } else { Glow::DARK })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::{house, square};

    /// **One half is lit and the other dark**, whichever way the line lies.
    #[test]
    fn one_half_is_lit() {
        let (r, d) = (Glow::hue(0.0), Glow::DARK);
        assert_eq!(half(&square(), r, 90.0), [r, r, d, d]);
        assert_eq!(half(&square(), r, 0.0), [r, d, d, r]);
        assert_eq!(half(&square(), r, 180.0), [d, r, r, d]);
    }

    /// **The line runs between the parts of the room**: east and west cut
    /// no track in two, and opposite halves make the whole.
    #[test]
    fn the_line_runs_between_the_parts() {
        let lights = house();
        let (east, west) = (side(&lights, 90.0), side(&lights, 270.0));
        for (i, l) in lights.iter().enumerate() {
            assert_eq!(east[i], l.run == "lounge" || l.run == "desk", "{}", l.run);
            assert_eq!(east[i], !west[i]);
        }
    }
}
