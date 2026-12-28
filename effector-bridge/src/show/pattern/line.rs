//! Along the lines: what moves down each track the lights hang on, light by
//! light, in time. Every track runs the same way across the floor and at the
//! same pace whatever its number of lights, so all of them land together.
//! A light's step is a musical length: lights hung far apart are seen as one
//! thing moving as long as each has its own beat of it.

use super::super::colour::Glow;
use super::super::light::Light;
use super::call::runs;

/// Which way what runs down a line goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// From its first light to its last, and from the first again.
    Along,
    /// From its last light to its first.
    Back,
    /// To the last and back again.
    Bounce,
    /// From its middle to both ends.
    Outward,
    /// From both ends to its middle.
    Inward,
}

/// What runs down every line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Runner {
    pub colour: Glow,
    pub way: Way,
    /// How many steps its tail takes to die away.
    pub tail: f64,
    /// Lights it has reached stay lit until the line is full.
    pub build: bool,
    /// The line lit, and what runs down it dark.
    pub gap: bool,
    /// Every other line runs the opposite way.
    pub cross: bool,
    /// Each line a step behind the one before it, west to east.
    pub canon: bool,
}

/// Where a light hangs on its line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seat {
    /// Its line, counted from the west.
    pub line: usize,
    /// Its place down the line, counted from the north or, on a line laid
    /// east and west, from the west.
    pub place: usize,
    /// How many lights the line has.
    pub of: usize,
}

/// Every light's seat.
pub fn seats(lights: &[Light]) -> Vec<Seat> {
    let mut lines: Vec<Vec<usize>> = runs(lights)
        .into_iter()
        .map(|run| {
            (0..lights.len())
                .filter(|&i| lights[i].run == run)
                .collect()
        })
        .collect();
    let mean = |line: &[usize]| {
        line.iter().map(|&i| lights[i].at[0]).sum::<f64>() / line.len().max(1) as f64
    };
    lines.sort_by(|a, b| mean(a).total_cmp(&mean(b)));
    let mut seats = vec![
        Seat {
            line: 0,
            place: 0,
            of: 1
        };
        lights.len()
    ];
    for (n, line) in lines.iter_mut().enumerate() {
        let spread = |axis: usize| {
            let at = |i: &usize| lights[*i].at[axis];
            line.iter().map(at).fold(f64::MIN, f64::max)
                - line.iter().map(at).fold(f64::MAX, f64::min)
        };
        let axis = usize::from(spread(1) >= spread(0));
        line.sort_by(|&a, &b| lights[a].at[axis].total_cmp(&lights[b].at[axis]));
        for (place, &i) in line.iter().enumerate() {
            seats[i] = Seat {
                line: n,
                place,
                of: line.len(),
            };
        }
    }
    seats
}

/// The steps one passage down a line of `longest` lights takes.
fn passage(way: Way, longest: usize) -> usize {
    match way {
        Way::Along | Way::Back => longest,
        Way::Bounce => (2 * longest).saturating_sub(2).max(1),
        Way::Outward | Way::Inward => longest.div_ceil(2),
    }
}

/// The step of a passage at which `s` is reached, and the one at which it is
/// passed again on the way back.
fn reached(way: Way, s: Seat, longest: usize) -> (f64, Option<f64>) {
    // A shorter line takes the longest one's time.
    let on = |place: usize, of: usize, steps: usize| (place * steps).div_ceil(of) as f64;
    let ring = |s: Seat| {
        let from_middle = (2 * s.place).abs_diff(s.of - 1) / 2;
        (from_middle, s.of.div_ceil(2))
    };
    let half = longest.div_ceil(2);
    match way {
        Way::Along => (on(s.place, s.of, longest), None),
        Way::Back => (on(s.of - 1 - s.place, s.of, longest), None),
        Way::Bounce => {
            let there = on(s.place, s.of, longest);
            let back = passage(way, longest) as f64 - there;
            (there, (there > 0.0 && back > there).then_some(back))
        }
        Way::Outward => {
            let (r, of) = ring(s);
            (on(r, of, half), None)
        }
        Way::Inward => {
            let (r, of) = ring(s);
            (on(of - 1 - r, of, half), None)
        }
    }
}

/// Every light's glow `step` steps in: full where the runner is, dying away
/// behind it.
pub fn chase(lights: &[Light], r: Runner, step: f64) -> Vec<Glow> {
    let seats = seats(lights);
    let longest = seats.iter().map(|s| s.of).max().unwrap_or(1);
    let passage = passage(r.way, longest) as f64;
    let step = step.floor();
    seats
        .into_iter()
        .map(|s| {
            let seat = match r.cross && s.line % 2 == 1 {
                true => Seat {
                    place: s.of - 1 - s.place,
                    ..s
                },
                false => s,
            };
            let now = step - if r.canon { s.line as f64 } else { 0.0 };
            if now < 0.0 {
                return if r.gap { r.colour } else { Glow::DARK };
            }
            let (there, back) = reached(r.way, seat, longest);
            let level = [Some(there), back]
                .into_iter()
                .flatten()
                .map(|at| {
                    if r.build {
                        return f64::from(now.rem_euclid(passage) >= at);
                    }
                    let behind = (now - at).rem_euclid(passage);
                    // Not yet reached on the first passage.
                    match now < at {
                        true => 0.0,
                        false => (1.0 - behind / (r.tail + 1.0)).max(0.0),
                    }
                })
                .fold(0.0, f64::max);
            r.colour
                .times(if r.gap { 1.0 - level.floor() } else { level })
        })
        .collect()
}

/// Every light's glow `step` steps in, neighbours down each line taking
/// turns: one half in `one`, the other in `other` or dark; `cross` has every
/// other line begin with the other half.
pub fn alternate(
    lights: &[Light],
    one: Glow,
    other: Option<Glow>,
    cross: bool,
    step: usize,
) -> Vec<Glow> {
    seats(lights)
        .into_iter()
        .map(|s| {
            let shift = if cross { s.line } else { 0 };
            match (s.place + shift + step).is_multiple_of(2) {
                true => one,
                false => other.unwrap_or(Glow::DARK),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::house;

    const RUN: Runner = Runner {
        colour: Glow::WHITE,
        way: Way::Along,
        tail: 0.0,
        build: false,
        gap: false,
        cross: false,
        canon: false,
    };

    /// The levels down the track `run` of the house at `step`, first light
    /// first.
    fn down(run: &str, r: Runner, step: f64) -> Vec<f64> {
        let lights = house();
        let glows = chase(&lights, r, step);
        let mut on: Vec<(f64, f64)> = lights
            .iter()
            .zip(glows)
            .filter(|(l, _)| l.run == run)
            .map(|(l, g)| (l.at[1], g.level()))
            .collect();
        on.sort_by(|a, b| a.0.total_cmp(&b.0));
        on.into_iter().map(|(_, l)| l).collect()
    }

    /// **The lines are counted from the west and each from the north.**
    #[test]
    fn the_seats_are_read_off_the_floor() {
        let lights = house();
        let seats = seats(&lights);
        let of = |run: &str| {
            lights
                .iter()
                .zip(&seats)
                .find(|(l, _)| l.run == run)
                .map(|(_, s)| (s.line, s.place, s.of))
                .unwrap()
        };
        assert_eq!(of("kitchen"), (0, 0, 3));
        assert_eq!(of("entrance"), (1, 0, 2));
        assert_eq!(of("desk"), (2, 0, 4));
        assert_eq!(of("lounge"), (3, 0, 4));
    }

    /// **One light at a time runs down each line, and every line lands on its
    /// first again together.**
    #[test]
    fn a_light_runs_down_each_line() {
        assert_eq!(down("desk", RUN, 0.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(down("desk", RUN, 2.9), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(down("desk", RUN, 4.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(down("entrance", RUN, 0.0), [1.0, 0.0]);
        assert_eq!(down("entrance", RUN, 2.0), [0.0, 1.0]);
        assert_eq!(down("entrance", RUN, 4.0), [1.0, 0.0]);
        let back = Runner {
            way: Way::Back,
            ..RUN
        };
        assert_eq!(down("desk", back, 0.0), [0.0, 0.0, 0.0, 1.0]);
    }

    /// **A tail dies away behind it, and nothing is lit it has not reached.**
    #[test]
    fn a_tail_dies_away() {
        let r = Runner { tail: 1.0, ..RUN };
        assert_eq!(down("desk", r, 0.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(down("desk", r, 2.0), [0.0, 0.5, 1.0, 0.0]);
        assert_eq!(down("desk", r, 4.0), [1.0, 0.0, 0.0, 0.5]);
    }

    /// **It bounces off the ends without waiting there.**
    #[test]
    fn it_bounces() {
        let r = Runner {
            way: Way::Bounce,
            ..RUN
        };
        let lit: Vec<usize> = (0..8)
            .map(|k| {
                let on = down("desk", r, f64::from(k));
                assert_eq!(on.iter().sum::<f64>(), 1.0, "step {k}");
                on.iter().position(|l| *l == 1.0).unwrap()
            })
            .collect();
        assert_eq!(lit, [0, 1, 2, 3, 2, 1, 0, 1]);
    }

    /// **It opens from the middle and closes on it**, a line of three round
    /// its middle light.
    #[test]
    fn it_opens_and_closes() {
        let way = |way| Runner { way, ..RUN };
        assert_eq!(down("desk", way(Way::Outward), 0.0), [0.0, 1.0, 1.0, 0.0]);
        assert_eq!(down("desk", way(Way::Outward), 1.0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(down("kitchen", way(Way::Outward), 0.0), [0.0, 1.0, 0.0]);
        assert_eq!(down("desk", way(Way::Inward), 0.0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(down("desk", way(Way::Inward), 1.0), [0.0, 1.0, 1.0, 0.0]);
    }

    /// **A build keeps what it has reached; a gap is the dark running.**
    #[test]
    fn a_build_fills_and_a_gap_runs() {
        let build = Runner { build: true, ..RUN };
        assert_eq!(down("desk", build, 0.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(down("desk", build, 2.0), [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(down("desk", build, 3.0), [1.0; 4]);
        assert_eq!(down("desk", build, 4.0), [1.0, 0.0, 0.0, 0.0]);
        let gap = Runner { gap: true, ..RUN };
        assert_eq!(down("desk", gap, 1.0), [1.0, 0.0, 1.0, 1.0]);
    }

    /// **Crossed, neighbouring lines run against each other; in canon each
    /// begins a step after the last.**
    #[test]
    fn the_lines_cross_and_follow() {
        let cross = Runner { cross: true, ..RUN };
        assert_eq!(down("desk", cross, 0.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(down("lounge", cross, 0.0), [0.0, 0.0, 0.0, 1.0]);
        let canon = Runner { canon: true, ..RUN };
        assert_eq!(down("desk", canon, 1.0), [0.0; 4], "two behind");
        assert_eq!(down("desk", canon, 2.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(down("lounge", canon, 4.0), [0.0, 1.0, 0.0, 0.0]);
    }

    /// **Neighbours take turns.**
    #[test]
    fn neighbours_take_turns() {
        let lights = house();
        let (r, b) = (Glow::hue(0.0), Glow::hue(240.0));
        let desk = |other, cross, step| alternate(&lights, r, other, cross, step)[4..8].to_vec();
        assert_eq!(desk(Some(b), false, 0), [r, b, r, b]);
        assert_eq!(desk(Some(b), false, 1), [b, r, b, r]);
        assert_eq!(desk(None, false, 0), [r, Glow::DARK, r, Glow::DARK]);
        assert_eq!(desk(Some(b), true, 0), [r, b, r, b], "the third line");
        assert_eq!(
            alternate(&lights, r, Some(b), true, 0)[..4],
            [b, r, b, r],
            "the fourth"
        );
    }
}
