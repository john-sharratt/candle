//! Waves over the floor: a front of light crossing the house along any
//! bearing, and a ripple spreading from its middle or closing on it. Each
//! leaves on the far side before the next sets out, so the room goes dark
//! behind it.

use super::super::colour::Glow;
use super::super::light::Light;
use super::along;

/// Where a crest is on a way of 0 to 1 at `beat`, a crossing every `over`
/// beats, setting out and leaving `width` past either end.
fn crest(width: f64, over: f64, beat: f64) -> f64 {
    (beat / over).rem_euclid(1.0) * (1.0 + 2.0 * width) - width
}

fn lit(colour: Glow, places: Vec<f64>, width: f64, at: f64) -> Vec<Glow> {
    places
        .into_iter()
        .map(|p| colour.times((1.0 - ((p - at) / width).abs()).max(0.0)))
        .collect()
}

/// `values` laid on 0 to 1, the least to the greatest.
fn laid(values: Vec<f64>) -> Vec<f64> {
    let lo = values.iter().copied().fold(f64::MAX, f64::min);
    let hi = values.iter().copied().fold(f64::MIN, f64::max);
    let span = (hi - lo).max(f64::EPSILON);
    values.into_iter().map(|v| (v - lo) / span).collect()
}

/// Every light's glow under a front heading for `bearing`.
pub fn wave(
    lights: &[Light],
    colour: Glow,
    bearing: f64,
    width: f64,
    over: f64,
    beat: f64,
) -> Vec<Glow> {
    let at = crest(width, over, beat);
    lit(colour, laid(along(lights, bearing)), width, at)
}

/// Every light's glow under a ripple from the middle of the room out, or,
/// `back`, from its edges in.
pub fn ripple(
    lights: &[Light],
    colour: Glow,
    back: bool,
    width: f64,
    over: f64,
    beat: f64,
) -> Vec<Glow> {
    let out = laid(lights.iter().map(|l| l.at[0].hypot(l.at[1])).collect());
    let at = crest(width, over, beat);
    lit(colour, out, width, if back { 1.0 - at } else { at })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **A front crosses the way it heads and leaves the dark behind it.**
    #[test]
    fn a_front_crosses_the_floor() {
        let (w, d) = (Glow::WHITE, Glow::DARK);
        let at = |beat| wave(&square(), w, 90.0, 0.5, 4.0, beat);
        assert_eq!(at(0.0), [d; 4], "not yet in");
        assert_eq!(at(1.0), [d, d, w, w], "over the west");
        assert_eq!(at(3.0), [w, w, d, d], "over the east");
    }

    /// **A ripple reaches the middle before the edges, and the other way
    /// round closing in.**
    #[test]
    fn a_ripple_spreads_and_closes() {
        let mut lights = square();
        lights[0].at = [10.0, 0.0];
        let (w, d) = (Glow::WHITE, Glow::DARK);
        let at = |back, beat| ripple(&lights, w, back, 0.5, 4.0, beat);
        assert_eq!(at(false, 1.0), [w, d, d, d]);
        assert_eq!(at(false, 3.0), [d, w, w, w]);
        assert_eq!(at(true, 1.0), [d, w, w, w]);
    }
}
