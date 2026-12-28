//! Laps of the house: what runs from light to light round the loop they hang
//! in, by the distance between them on the floor. By bearing alone a track
//! that points away from the middle would light all at once; by distance a
//! comet runs down it, crosses the room, and comes up the next.

use super::super::colour::Glow;
use super::super::light::Light;

/// How far ahead of a comet's head a light begins to rise, as a share of the
/// lap.
const LEAD: f64 = 0.05;

/// The lights in loop order: by bearing round the middle, clockwise.
pub fn order(lights: &[Light]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lights.len()).collect();
    order.sort_by(|&a, &b| lights[a].angle.total_cmp(&lights[b].angle));
    order
}

fn apart(a: &Light, b: &Light) -> f64 {
    (a.at[0] - b.at[0]).hypot(a.at[1] - b.at[1])
}

/// Each light's place on the lap, `0..1`, by the distance walked to it from
/// the first.
pub fn places(lights: &[Light]) -> Vec<f64> {
    let order = order(lights);
    let mut places = vec![0.0; lights.len()];
    let mut walked = 0.0;
    for (k, &i) in order.iter().enumerate() {
        places[i] = walked;
        walked += apart(&lights[i], &lights[order[(k + 1) % order.len()]]);
    }
    if walked > 0.0 {
        places.iter_mut().for_each(|p| *p /= walked);
    }
    places
}

/// Comets running the lap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comets {
    pub colour: Glow,
    /// How many, evenly spaced.
    pub count: usize,
    /// How long each one's tail is, as a share of the lap.
    pub tail: f64,
    /// 1 clockwise, -1 counter-clockwise.
    pub dir: f64,
}

/// Every light's glow with `c` having run `laps`: full under a head, falling
/// away along its tail, dark elsewhere.
pub fn orbit(lights: &[Light], c: Comets, laps: f64) -> Vec<Glow> {
    let level = |place: f64| {
        (0..c.count)
            .map(|k| {
                let head = c.dir * laps + k as f64 / c.count as f64;
                let behind = (c.dir * (head - place)).rem_euclid(1.0);
                let ahead = 1.0 - behind;
                (1.0 - behind / c.tail).max(1.0 - ahead / LEAD).max(0.0)
            })
            .fold(0.0, f64::max)
    };
    places(lights)
        .into_iter()
        .map(|p| c.colour.times(level(p)))
        .collect()
}

/// Every light's glow as the lap fills light by light, `t` of the way
/// through, or, `back`, empties.
pub fn fill(lights: &[Light], colour: Glow, back: bool, t: f64) -> Vec<Glow> {
    let n = lights.len();
    let lit = (t * n as f64).floor() as usize + 1;
    let mut out = vec![Glow::DARK; n];
    for (rank, i) in order(lights).into_iter().enumerate() {
        let on = if back { rank >= lit } else { rank < lit };
        if on {
            out[i] = colour;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **A lap is measured on the floor**: four lights at a square's corners
    /// stand a quarter apart, and one moved close to its neighbour is reached
    /// soon after it.
    #[test]
    fn a_lap_is_measured_on_the_floor() {
        let mut lights = square();
        assert_eq!(places(&lights), [0.0, 0.25, 0.5, 0.75]);
        lights[3].at = [-100.0, 50.0];
        let p = places(&lights);
        assert!(p[3] - p[2] < 0.1, "{p:?}");
    }

    /// **A comet lights the corner it is at, its tail the one behind**, the
    /// rest dark; two are opposite each other.
    #[test]
    fn a_comet_runs_the_lap() {
        let red = Glow::hue(0.0);
        let mut c = Comets {
            colour: red,
            count: 1,
            tail: 0.5,
            dir: 1.0,
        };
        let d = Glow::DARK;
        let half = red.times(0.5);
        assert_eq!(orbit(&square(), c, 0.0), [red, d, d, half]);
        assert_eq!(orbit(&square(), c, 0.25), [half, red, d, d]);
        c.dir = -1.0;
        assert_eq!(orbit(&square(), c, 0.25), [half, d, d, red]);
        (c.count, c.tail) = (2, 0.2);
        assert_eq!(orbit(&square(), c, 0.0), [red, d, red, d]);
    }

    /// **The lap fills a light at a time and empties the same way.**
    #[test]
    fn the_lap_fills_and_empties() {
        let (w, d) = (Glow::WHITE, Glow::DARK);
        assert_eq!(fill(&square(), w, false, 0.0), [w, d, d, d]);
        assert_eq!(fill(&square(), w, false, 0.75), [w, w, w, w]);
        assert_eq!(fill(&square(), w, true, 0.5), [d, d, d, w]);
    }
}
