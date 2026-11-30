//! Rotation round the loop: beams turning round the room's middle, drawn
//! continuously rather than spot to spot. Each light shows the sum of every
//! beam near it on the loop — its bearing — so a beam fades in, passes and
//! trails off, and two beams blend where they cross. A turn is a musical
//! length, never a speed in degrees.

use super::super::colour::Glow;
use super::super::light::Light;

/// How much longer a beam's trail is than its leading edge.
pub const TAIL: f64 = 2.5;

/// One beam on the loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beam {
    pub colour: Glow,
    /// Where its head is, degrees clockwise from north.
    pub head: f64,
    /// How wide its leading edge is, in degrees.
    pub width: f64,
    /// Which way it turns: 1 clockwise, -1 counter-clockwise.
    pub dir: f64,
}

impl Beam {
    /// A beam of `colour` and `width` that started at `from` degrees and
    /// turns once every `beats_per_turn` beats in direction `dir`, as it is at
    /// `beat`.
    pub fn turning(
        colour: Glow,
        width: f64,
        beats_per_turn: f64,
        dir: f64,
        from: f64,
        beat: f64,
    ) -> Beam {
        Beam {
            colour,
            head: from + dir * 360.0 * beat / beats_per_turn,
            width,
            dir,
        }
    }

    /// How much of it a light at bearing `angle` shows: 1 under its head,
    /// falling away ahead of it and, more slowly, behind it.
    pub fn near(&self, angle: f64) -> f64 {
        let d = (angle - self.head + 540.0).rem_euclid(360.0) - 180.0;
        let behind = d * self.dir < 0.0;
        let w = if behind {
            self.width * TAIL
        } else {
            self.width
        };
        (-(d / w) * (d / w)).exp()
    }
}

/// Every light's glow under `beams`.
pub fn beams(lights: &[Light], beams: &[Beam]) -> Vec<Glow> {
    lights
        .iter()
        .map(|l| {
            beams
                .iter()
                .fold(Glow::DARK, |g, b| g.plus(b.colour.times(b.near(l.angle))))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    fn red() -> Glow {
        Glow::hue(0.0)
    }

    /// **A beam is full under its head, trails longer than it leads, and is
    /// gone across the room.**
    #[test]
    fn a_beam_leads_short_and_trails_long() {
        let b = Beam {
            colour: red(),
            head: 90.0,
            width: 30.0,
            dir: 1.0,
        };
        assert_eq!(b.near(90.0), 1.0);
        assert!(
            (b.near(120.0) - (-1.0f64).exp()).abs() < 1e-12,
            "one width ahead"
        );
        let behind = b.near(60.0);
        assert!(behind > 0.85 && behind < 0.86, "one width behind: {behind}");
        assert!(
            b.near(270.0) < 0.01,
            "across the room, only the trail's end"
        );
        assert_eq!(b.near(450.0), 1.0, "a bearing round the wheel is the same");
    }

    /// **A beam turns once in its turn's beats**, the way it is told.
    #[test]
    fn a_beam_turns_in_its_beats() {
        let at = |beat| Beam::turning(red(), 30.0, 4.0, 1.0, 0.0, beat).head;
        assert_eq!(at(0.0), 0.0);
        assert_eq!(at(1.0), 90.0, "a quarter turn a beat");
        assert_eq!(at(4.0), 360.0);
        let back = Beam::turning(red(), 30.0, 4.0, -1.0, 0.0, 1.0);
        assert_eq!(back.head, -90.0);
        assert_eq!(back.near(270.0), 1.0, "counter-clockwise to the west");
    }

    /// **Each light shows the beams near it on the loop, added.**
    #[test]
    fn each_light_shows_the_beams_near_it() {
        let lights = square();
        let one = Beam {
            colour: red(),
            head: 45.0,
            width: 20.0,
            dir: 1.0,
        };
        let g = beams(&lights, &[one]);
        assert_eq!(g[0], red(), "the north-east light, under the head");
        assert!(g[2].level() < 1e-3, "the south-west, across the room");
        let two = Beam { head: 225.0, ..one };
        let g = beams(&lights, &[one, two]);
        assert_eq!((g[0], g[2]), (red(), red()), "a beam each side");
        assert!(beams(&lights, &[]).iter().all(|g| *g == Glow::DARK));
    }
}
