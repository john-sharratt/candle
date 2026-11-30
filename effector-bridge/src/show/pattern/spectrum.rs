//! The spectrum round the loop: the colour wheel laid on the room, each light
//! the hue of its bearing, the whole wheel turning.

use super::super::colour::Glow;
use super::super::light::Light;

/// Every light's glow at `beat`: the hue of its bearing, the wheel turning
/// once every `beats_per_turn` beats.
pub fn spectrum(lights: &[Light], beats_per_turn: f64, beat: f64) -> Vec<Glow> {
    let turned = 360.0 * beat / beats_per_turn;
    lights
        .iter()
        .map(|l| Glow::hue(l.angle - turned))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **Each light is the hue of its bearing, and the wheel turns**: a
    /// quarter turn on, each light shows what its neighbour anticlockwise
    /// showed.
    #[test]
    fn the_wheel_turns_round_the_room() {
        let lights = square();
        let now = spectrum(&lights, 4.0, 0.0);
        assert_eq!(now[0], Glow::hue(45.0));
        let later = spectrum(&lights, 4.0, 1.0);
        assert_eq!(later[1], now[0], "the 45° light's colour has moved on");
        assert_eq!(later[0], now[3]);
    }
}
