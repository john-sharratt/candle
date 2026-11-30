//! Counter-rotation: two beams each way round the loop, one way in a colour
//! and the other in its complement, so they cross twice a turn.

use super::super::colour::Glow;
use super::super::light::Light;
use super::rotation::{beams, Beam};

/// Every light's glow at `beat`: beams of `width` in the colour at `hue`
/// turning clockwise and in its complement counter-clockwise, each way a turn
/// every `beats_per_turn` beats.
pub fn counter(
    lights: &[Light],
    hue: f64,
    width: f64,
    beats_per_turn: f64,
    beat: f64,
) -> Vec<Glow> {
    let (one, other) = (Glow::hue(hue), Glow::hue(hue + 180.0));
    let turn = |colour, dir, from| Beam::turning(colour, width, beats_per_turn, dir, from, beat);
    beams(
        lights,
        &[
            turn(one, 1.0, 0.0),
            turn(one, 1.0, 180.0),
            turn(other, -1.0, 90.0),
            turn(other, -1.0, 270.0),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **The two ways cross on opposite lights, a colour and its complement
    /// together**, and between the crossings only the beams' trails show.
    #[test]
    fn the_two_ways_cross_twice_a_turn() {
        let lights = square();
        // Half a beat on, the clockwise pair has turned 45° onto 45° and
        // 225°, and the counter-clockwise pair 45° back onto the same two.
        let half = counter(&lights, 0.0, 28.0, 4.0, 0.5);
        let both = Glow::hue(0.0).plus(Glow::hue(180.0));
        assert_eq!((half[0], half[2]), (both, both));
        assert!(half[1].level() < 0.2, "at 135° only the trails");
        // A quarter turn later they meet on the other two.
        let later = counter(&lights, 0.0, 28.0, 4.0, 1.5);
        assert!(later[1].level() > 0.99 && later[3].level() > 0.99);
        assert!(later[0].level() < 0.2);
    }
}
