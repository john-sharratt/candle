//! A look with its settings, and the score it is drawn from
//! (`zenj/kb/nye/lights.md`, *The looks*): the ten John chose by eye, and the
//! rest, a slow swell of the song's own colours. Every look begins on its first beat at its fullest or
//! at the glass, so one that starts on a downbeat stays on the bar.

use std::fmt;

use super::falling;
use super::flood;
use super::house::{kitchen, off, on, MOVING};
use super::pulse::{self, Pair};
use super::speed::{rounds, seconds, swell};
use super::spotlight;
use super::strobe;

/// A look, with every setting it is played with. Beats are the song's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Look {
    /// Steady amber: what the room rests on with no song planned.
    Base,
    /// What the room rests on within a song: a low `glow`, and a wide soft swell
    /// of `wave` going down the house and back, `over` beats each way.
    Rest {
        glow: &'static str,
        wave: &'static str,
        over: f64,
    },
    /// A wide band of orange crossing from the glass, over a dim one.
    Rolling { over: f64 },
    /// A narrow band on black, there and back, `over` beats each way.
    Bounce { colour: &'static str, over: f64 },
    /// One of `bars` bars of white lit at a time, `step` beats each.
    BarFlash { bars: u8, step: f64 },
    /// Every bulb pulsing on its own: the climax before a big drop.
    Strobe,
    /// Two colours trading places on crossed diagonals with the beat.
    Pulse(Pair),
    /// `count` lights at full and the rest off, new ones every `step` beats.
    Spotlight { count: usize, step: f64, seed: u64 },
    /// Every light off but a low kitchen.
    Dark,
    /// The whole house at full warm white, falling over `over` beats to its
    /// last glow: red in a song whose colours have it, else a low white.
    Drop { over: f64, red: bool },
    /// The house filling with a colour from the glass, `each` beats a light.
    Flood { colour: &'static str, each: f64 },
}

impl Look {
    pub fn name(self) -> &'static str {
        match self {
            Look::Base => "base",
            Look::Rest { .. } => "rest",
            Look::Rolling { .. } => "rolling wave",
            Look::Bounce { .. } => "bouncing wave",
            Look::BarFlash { .. } => "bar flash",
            Look::Strobe => "strobe",
            Look::Pulse(_) => "pulse",
            Look::Spotlight { .. } => "spotlight",
            Look::Dark => "dark",
            Look::Drop { .. } => "the drop",
            Look::Flood { .. } => "flood",
        }
    }

    /// Whether it plays round and round; the drop and the flood happen once.
    pub fn repeats(self) -> bool {
        !matches!(self, Look::Drop { .. } | Look::Flood { .. })
    }

    /// Whether it lights up from dark over and over.
    pub fn flashes(self) -> bool {
        matches!(
            self,
            Look::BarFlash { .. } | Look::Strobe | Look::Spotlight { .. }
        )
    }

    /// Its score for a song at `bpm`.
    pub fn score(self, bpm: f64) -> String {
        let (tempo, text) = match self {
            Look::Base => (
                bpm,
                format!(
                    "8 bars: {} + {}",
                    on("wash amber @.9", &MOVING),
                    kitchen(1.0)
                ),
            ),
            Look::Rest { glow, wave, over } => (
                bpm,
                format!(
                    "{} beats: {} + {} + {}",
                    over * 8.0,
                    on(&format!("wash {glow} @.15"), &MOVING),
                    on(&format!("tide {wave} @.4 width .5 over {over}"), &MOVING),
                    kitchen(0.33)
                ),
            ),
            Look::Rolling { over } => (
                bpm,
                format!(
                    "{} beats: {} + {} + {}",
                    over * 4.0,
                    on("wash orange @.4", &MOVING),
                    on(
                        &format!("wave orange from 180 width .4 over {over}"),
                        &MOVING
                    ),
                    kitchen(1.0)
                ),
            ),
            Look::Bounce { colour, over } => (
                bpm,
                format!(
                    "{} beats: {} + {}",
                    over * 8.0,
                    on(&format!("tide {colour} width .18 over {over}"), &MOVING),
                    kitchen(1.0)
                ),
            ),
            Look::BarFlash { bars, step } => (bpm, bar_flash(bars, step)),
            Look::Strobe => (rounds(bpm) * bpm / 2.0, strobe::text()),
            Look::Pulse(pair) => (bpm * 2.0 / swell(bpm), pulse::text(pair)),
            Look::Spotlight { count, step, seed } => (bpm, spotlight::text(count, step, seed)),
            Look::Dark => (bpm, format!("8 bars: {} + {}", off(), kitchen(0.33))),
            Look::Drop { over, red } => falling::text(seconds(over, bpm), red),
            Look::Flood { colour, each } => (bpm, flood::text(colour, each)),
        };
        format!("tempo {tempo}\n{text}")
    }

    /// Its settings for a song at `bpm`, in words.
    pub fn settings(self, bpm: f64) -> String {
        let s = |beats: f64| format!("{:.2} s", seconds(beats, bpm));
        match self {
            Look::Base => "amber, still".into(),
            Look::Rest { glow, wave, over } => format!(
                "a low {glow} glow, a soft swell of {wave}, {over} beats each way ({})",
                s(over)
            ),
            Look::Rolling { over } => format!("orange, a crossing in {over} beats ({})", s(over)),
            Look::Bounce { colour, over } => {
                format!("{colour}, {over} beats each way ({})", s(over))
            }
            Look::BarFlash { bars, step } => {
                format!("white, {bars} bars, {step} beats a step ({})", s(step))
            }
            Look::Strobe => format!(
                "white, {} rounds a bar ({})",
                rounds(bpm),
                s(4.0 / rounds(bpm))
            ),
            Look::Pulse(p) => {
                format!(
                    "{} and {}, a swell every {} beats ({})",
                    p.a,
                    p.b,
                    swell(bpm),
                    s(swell(bpm))
                )
            }
            Look::Spotlight { count, step, .. } => {
                format!("{count} at a time, new every {step} beats ({})", s(step))
            }
            Look::Dark => "all off, the kitchen low".into(),
            Look::Drop { over, red } => {
                let to = if red { "red" } else { "a low glow" };
                format!("warm white to {to} over {over} beats ({})", s(over))
            }
            Look::Flood { colour, each } => {
                let all = each * flood::ORDER.len() as f64;
                format!(
                    "{colour}, a light every {each} beats, full in {all} ({})",
                    s(all)
                )
            }
        }
    }
}

impl fmt::Display for Look {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The bar flash: the kitchen, the desks with the entrance, and the lounge
/// are the house's three bars. With two, the lounge stands against the rest;
/// with three, one is lit at a time, across the house and back.
fn bar_flash(bars: u8, step: f64) -> String {
    let lit = |now: &[&str]| {
        let each: Vec<String> = ["lounge", "desk", "entrance", "kitchen"]
            .iter()
            .map(|t| format!("white 4000 @{} where {t}", u8::from(now.contains(t))))
            .collect();
        format!("{step} beats: {}", each.join(" + "))
    };
    let desks: &[&str] = &["desk", "entrance"];
    match bars {
        2 => [&["lounge"][..], &["desk", "entrance", "kitchen"]]
            .map(lit)
            .join("\n"),
        _ => [&["kitchen"][..], desks, &["lounge"], desks]
            .map(lit)
            .join("\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::super::house::{DESK, ENTRANCE, KITCHEN, LOUNGE};
    use super::super::pulse::{ANGER, GENERAL, INTENSE};
    use super::*;
    use crate::proto::wiz::Pilot;
    use crate::show::light::Light;
    use crate::show::render::{render, Frame};
    use crate::show::score::parse;

    /// The house's thirteen lights, each on its track, from the glass.
    fn house() -> Vec<Light> {
        let tracks: [(&str, &[&str], f64); 4] = [
            ("desk", &DESK, 0.0),
            ("lounge", &LOUNGE, 500.0),
            ("kitchen", &KITCHEN, -500.0),
            ("entrance", &ENTRANCE, -200.0),
        ];
        let mut out = Vec::new();
        for (run, names, x) in tracks {
            for (i, name) in names.iter().enumerate() {
                let y = i as f64 * 200.0 - 400.0;
                out.push(Light {
                    name: name.to_string(),
                    angle: 90.0,
                    depth: i as f64 / 3.0,
                    run: run.into(),
                    at: [x, y],
                });
            }
        }
        out
    }

    fn drawn(look: Look, bpm: f64) -> Vec<Frame> {
        render(&parse(&look.score(bpm)).unwrap(), &house()).unwrap()
    }

    fn at(f: &Frame, name: &str) -> Pilot {
        let i = house().iter().position(|l| l.name == name).unwrap();
        f.lights[i].unwrap()
    }

    fn all() -> Vec<Look> {
        let mut out = vec![
            Look::Base,
            Look::Rest {
                glow: "blue",
                wave: "pink",
                over: 4.0,
            },
            Look::Rolling { over: 8.0 },
            Look::Bounce {
                colour: "white",
                over: 1.5,
            },
            Look::Bounce {
                colour: "blue",
                over: 2.0,
            },
            Look::BarFlash { bars: 2, step: 2.0 },
            Look::BarFlash { bars: 3, step: 2.0 },
            Look::Strobe,
            Look::Spotlight {
                count: 3,
                step: 2.0,
                seed: 1,
            },
            Look::Dark,
            Look::Drop {
                over: 4.0,
                red: true,
            },
            Look::Drop {
                over: 8.0,
                red: true,
            },
            Look::Drop {
                over: 4.0,
                red: false,
            },
            Look::Drop {
                over: 8.0,
                red: false,
            },
            Look::Flood {
                colour: "cyan",
                each: 4.0,
            },
        ];
        out.extend(GENERAL.map(Look::Pulse));
        out.extend([INTENSE, ANGER].map(Look::Pulse));
        out
    }

    /// **Every look draws the house at any tempo a song has.**
    #[test]
    fn every_look_draws_at_any_tempo() {
        for bpm in [60.0, 72.5, 99.9, 100.0, 127.98, 140.0, 174.0, 200.0] {
            for look in all() {
                assert!(!drawn(look, bpm).is_empty(), "{look} at {bpm}");
                assert!(!look.settings(bpm).is_empty());
            }
        }
    }

    /// **The strobe keeps the bar**: three rounds to a bar of 128 BPM, no
    /// round under 0.6 s at any tempo, each bulb lit three eighths of it.
    #[test]
    fn the_strobe_keeps_the_bar() {
        assert!(Look::Strobe.score(128.0).starts_with("tempo 192\n"));
        assert!(Look::Strobe.score(100.0).starts_with("tempo 200\n"));
        let f = drawn(Look::Strobe, 128.0);
        assert_eq!(f.len(), 8);
        for l in house() {
            let lit: Vec<bool> = f.iter().map(|f| at(f, &l.name) != Pilot::Off).collect();
            assert_eq!(
                lit.iter().filter(|on| **on).count(),
                3,
                "{}: {lit:?}",
                l.name
            );
        }
    }

    /// **The pulse is full on the beat it begins on and on every swell**, its
    /// two colours traded each time.
    #[test]
    fn the_pulse_is_full_on_the_swell() {
        let full = |r, g, b| Pilot::Colour {
            r,
            g,
            b,
            dimming: 100,
        };
        for (bpm, tempo) in [(128.0, "tempo 128\n"), (90.0, "tempo 180\n")] {
            assert!(Look::Pulse(ANGER).score(bpm).starts_with(tempo));
            let f = drawn(Look::Pulse(ANGER), bpm);
            assert_eq!(f.len(), 16, "two swells of eight steps");
            assert_eq!(at(&f[0], "wiz_b2d96c"), full(255, 0, 0));
            assert_eq!(at(&f[8], "wiz_b2da4e"), full(255, 0, 0));
        }
    }

    /// **The flood fills the house from the glass and holds it full.**
    #[test]
    fn the_flood_fills_from_the_glass() {
        let f = drawn(
            Look::Flood {
                colour: "cyan",
                each: 4.0,
            },
            128.0,
        );
        let lit = |f: &Frame| {
            house()
                .iter()
                .filter(|l| l.run != "kitchen" && at(f, &l.name) != Pilot::Off)
                .count()
        };
        let each: Vec<usize> = f.iter().step_by(16).map(lit).collect();
        assert_eq!(each, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10]);
        assert_eq!(
            at(&f[160], "wiz_cd3144"),
            Pilot::White {
                kelvin: 4000,
                dimming: 100
            }
        );
    }

    /// **The bar flash lights one bar at a time**, the others switched off.
    #[test]
    fn the_bar_flash_lights_one_bar() {
        let of = |bars| -> Vec<Vec<String>> {
            let f = drawn(Look::BarFlash { bars, step: 2.0 }, 128.0);
            f.iter()
                .step_by(8)
                .map(|f| {
                    let mut on: Vec<String> = house()
                        .iter()
                        .filter(|l| at(f, &l.name) != Pilot::Off)
                        .map(|l| l.run.clone())
                        .collect();
                    on.dedup();
                    on
                })
                .collect()
        };
        assert_eq!(of(2), [vec!["lounge"], vec!["desk", "kitchen", "entrance"]]);
        let desks = vec!["desk", "entrance"];
        assert_eq!(
            of(3),
            [vec!["kitchen"], desks.clone(), vec!["lounge"], desks]
        );
    }

    /// **The drop is every light at full at once, and ends on red**, or on a
    /// white as low in a song without it.
    #[test]
    fn the_drop_falls_from_full_to_its_glow() {
        let red = Pilot::Colour {
            r: 255,
            g: 0,
            b: 0,
            dimming: 10,
        };
        let low = Pilot::White {
            kelvin: 2200,
            dimming: 10,
        };
        for (over, is_red) in [(4.0, true), (8.0, true), (4.0, false), (8.0, false)] {
            let f = drawn(Look::Drop { over, red: is_red }, 128.0);
            let full = Some(Pilot::White {
                kelvin: 2700,
                dimming: 100,
            });
            assert!(f[0].lights.iter().all(|l| *l == full));
            let last = Some(if is_red { red } else { low });
            assert!(f.last().unwrap().lights.iter().all(|l| *l == last));
            let at = drawn(Look::Drop { over, red: true }, 128.0).len();
            assert_eq!(f.len(), at, "as long either way");
        }
    }
}
