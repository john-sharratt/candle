//! Two zones of light passing through each other: each a colour of its own,
//! one from the room's first track and one from its last, sliding track to
//! track across the room and back. A track neither is on is dark; where they
//! lie over each other the two colours add, and white with them, so the
//! crossing is the bright moment of it.

use super::super::colour::Glow;
use super::super::light::Light;
use super::call::runs;

/// How far through its way across the room and back a zone is at `beat`, `over`
/// beats each way: 0 where it began, 1 at the far end.
fn way(over: f64, beat: f64) -> f64 {
    let x = (beat / over).rem_euclid(2.0);
    1.0 - (1.0 - x).abs()
}

/// Every light's glow at `beat`: the zones in `one` and `other` crossing the
/// room's tracks in `over` beats each way.
pub fn meet(lights: &[Light], one: Glow, other: Glow, over: f64, beat: f64) -> Vec<Glow> {
    let runs = runs(lights);
    let last = runs.len().saturating_sub(1) as f64;
    let head = way(over, beat) * last;
    lights
        .iter()
        .map(|l| {
            let at = runs.iter().position(|r| *r == l.run).unwrap_or(0) as f64;
            // Up in whole on the track it is on, giving way to the next.
            let on = |head: f64| (1.0 - (at - head).abs()).max(0.0);
            let (a, b) = (on(head), on(last - head));
            one.times(a)
                .plus(other.times(b))
                .plus(Glow::WHITE.times(a.min(b)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **The two begin at the ends, cross half way in white, and change
    /// ends**, then come back.
    #[test]
    fn the_zones_cross_and_change_ends() {
        let lights = square();
        let (red, blue) = (Glow::hue(0.0), Glow::hue(240.0));
        let at = |beat| meet(&lights, red, blue, 4.0, beat);
        assert_eq!(at(0.0), [red, red, blue, blue]);
        assert_eq!(at(4.0), [blue, blue, red, red]);
        assert_eq!(at(8.0), at(0.0));
        let crossing = red
            .times(0.5)
            .plus(blue.times(0.5))
            .plus(Glow::WHITE.times(0.5));
        assert_eq!(at(2.0), [crossing; 4]);
    }

    /// **A track neither is on is dark**: of three, the middle one at the
    /// start and both ends as they cross.
    #[test]
    fn a_track_neither_is_on_is_dark() {
        let light = |run: &str| Light {
            name: run.into(),
            angle: 0.0,
            depth: 0.0,
            run: run.into(),
            at: [0.0, 0.0],
        };
        let lights = [light("a"), light("b"), light("c")];
        let (red, blue) = (Glow::hue(0.0), Glow::hue(240.0));
        let d = Glow::DARK;
        assert_eq!(meet(&lights, red, blue, 2.0, 0.0), [red, d, blue]);
        let crossed = meet(&lights, red, blue, 2.0, 1.0);
        assert_eq!((crossed[0], crossed[2]), (d, d));
        assert!(crossed[1].level() > 0.99);
    }
}
