//! Tides: a crest running from the glass to the far end of the room and back,
//! by each light's depth.

use super::super::colour::Glow;
use super::super::light::Light;

/// Where the crest is at `beat`, 0 at the glass to 1 at the far end: there
/// in `beats` beats, and back in as many again.
pub fn crest(beats: f64, beat: f64) -> f64 {
    let t = (beat / beats).rem_euclid(2.0);
    if t <= 1.0 {
        t
    } else {
        2.0 - t
    }
}

/// Every light's glow at `beat`: `colour` at the crest, `width` of the room's
/// depth wide, running there and back every `beats` beats each way.
pub fn tide(lights: &[Light], colour: Glow, width: f64, beats: f64, beat: f64) -> Vec<Glow> {
    let at = crest(beats, beat);
    lights
        .iter()
        .map(|l| colour.times((-((l.depth - at) / width).powi(2)).exp()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **The crest runs to the far end in its beats and back in as many.**
    #[test]
    fn the_crest_runs_there_and_back() {
        assert_eq!(crest(4.0, 0.0), 0.0);
        assert_eq!(crest(4.0, 2.0), 0.5);
        assert_eq!(crest(4.0, 4.0), 1.0);
        assert_eq!(crest(4.0, 6.0), 0.5, "on its way back");
        assert_eq!(crest(4.0, 8.0), 0.0);
    }

    /// **The lights by the glass light first, the far ones as the crest
    /// arrives.**
    #[test]
    fn the_lights_by_the_glass_light_first() {
        let lights = square();
        let white = Glow::WHITE;
        let start = tide(&lights, white, 0.2, 4.0, 0.0);
        assert_eq!((start[0], start[3]), (white, white));
        assert!(start[1].level() < 1e-6);
        let there = tide(&lights, white, 0.2, 4.0, 4.0);
        assert_eq!((there[1], there[2]), (white, white));
        assert!(there[0].level() < 1e-6);
    }
}
