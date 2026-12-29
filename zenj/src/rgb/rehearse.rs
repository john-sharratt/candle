//! A set's lights with no set: under a minute of made-up music, for trying a
//! computer's lights with nothing playing. It is drawn as the house's bulbs
//! would be told it and fed to the lights as ZenJ feeds them
//! ([`super::run::serve`]), and they are put back at its end.

use std::io::{self, pipe, BufReader, Write};
use std::thread;
use std::time::{Duration, Instant};

use super::glow::{Glow, Rgb};
use super::run::{find, serve, EVERY};

const BPM: f64 = 128.0;
/// The lights of a house: as many as the show goes round.
const LIGHTS: usize = 13;
const BAR: f64 = 4.0;

/// A part of it: what it is, its bars, and light `at` (0–1 round the house)
/// `beat` beats into it, `through` (0–1) the part.
struct Part {
    name: &'static str,
    bars: f64,
    light: fn(at: f64, beat: f64, through: f64) -> Rgb,
}

fn scaled(c: Rgb, by: f64) -> Rgb {
    c.map(|v| (f64::from(v) * by.clamp(0.0, 1.0)).round() as u8)
}

/// How near `at` is behind a light running at `head`, 1 on it and 0 a third
/// of a lap behind.
fn tail(at: f64, head: f64) -> f64 {
    1.0 - (head - at).rem_euclid(1.0) * 3.0
}

/// Full on each beat, falling until the next.
fn kick(beat: f64) -> f64 {
    1.0 - beat.fract() * 0.85
}

const PARTS: [Part; 7] = [
    Part {
        name: "red, then green, then blue, a bar each",
        bars: 3.0,
        light: |_, beat, _| {
            let mut c = [0; 3];
            c[((beat / BAR) as usize).min(2)] = 255;
            c
        },
    },
    Part {
        name: "a verse: amber, breathing",
        bars: 3.0,
        light: |_, beat, _| {
            let swell = 0.5 - 0.5 * (beat / BAR * std::f64::consts::TAU).cos();
            scaled([255, 120, 0], 0.15 + 0.6 * swell)
        },
    },
    Part {
        name: "a groove: cyan running round the house",
        bars: 4.0,
        light: |at, beat, _| scaled([0, 200, 255], tail(at, beat / BAR)),
    },
    Part {
        name: "a build: white filling up",
        bars: 4.0,
        light: |at, beat, through| match at < through {
            true => scaled([255, 255, 255], (0.2 + 0.8 * through) * kick(beat)),
            false => [0; 3],
        },
    },
    Part {
        name: "dark, before the drop",
        bars: 1.0,
        light: |_, _, _| [0; 3],
    },
    Part {
        name: "the drop: magenta and blue changing sides on the beat",
        bars: 4.0,
        light: |at, beat, _| {
            let side = (at >= 0.5) != (beat as u64 % 2 == 1);
            scaled(if side { [255, 0, 120] } else { [0, 40, 255] }, kick(beat))
        },
    },
    Part {
        name: "the end: warm, fading out",
        bars: 2.0,
        light: |_, _, through| scaled([255, 140, 40], 1.0 - through),
    },
];

/// The part `seconds` in, and what the house shows then; none once it is over.
fn at(seconds: f64) -> Option<(&'static str, Glow)> {
    let mut beat = seconds * BPM / 60.0;
    for p in &PARTS {
        let beats = p.bars * BAR;
        if beat < beats {
            let light = |i| (p.light)(i as f64 / LIGHTS as f64, beat, beat / beats);
            let glow = Glow {
                calm: false,
                lights: (0..LIGHTS).map(light).collect(),
                header: None,
            };
            return Some((p.name, glow));
        }
        beat -= beats;
    }
    None
}

/// Play it on this computer's lights, saying each part as it begins, and put
/// them back.
pub fn rehearse() -> io::Result<()> {
    let (reads, mut says) = pipe()?;
    let serving = thread::spawn(move || serve(BufReader::new(reads), find));
    let began = Instant::now();
    let mut said = "";
    while let Some((name, glow)) = at(began.elapsed().as_secs_f64()) {
        if name != said {
            println!("{name}");
            said = name;
        }
        writeln!(says, "{}", serde_json::to_string(&Some(glow))?)?;
        thread::sleep(EVERY);
    }
    drop(says);
    if serving.join().is_err() {
        return Err(io::Error::other("the lights' thread fell over"));
    }
    println!(
        "Done after {:.0?}.",
        Duration::from_secs(began.elapsed().as_secs())
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lights `bars` bars in.
    fn lights(bars: f64) -> Vec<Rgb> {
        at(bars * BAR * 60.0 / BPM).unwrap().1.lights
    }

    /// **It goes through every part and ends**: each primary alone, so a wrong
    /// order of colours is seen; dark before the drop; the drop's sides
    /// changing over on the beat; nothing after 21 bars.
    #[test]
    fn it_goes_through_a_set() {
        assert_eq!(lights(0.5), [[255, 0, 0]; LIGHTS]);
        assert_eq!(lights(1.5), [[0, 255, 0]; LIGHTS]);
        assert_eq!(lights(2.5), [[0, 0, 255]; LIGHTS]);
        assert_eq!(lights(14.5), [[0; 3]; LIGHTS]);
        let (first, second) = (lights(15.001), lights(15.251));
        assert!(first[0][2] > first[0][0], "blue");
        assert!(second[0][0] > second[0][2], "magenta");
        assert!(first[12][0] > first[12][2] && second[12][2] > second[12][0]);
        assert!(at(21.01 * BAR * 60.0 / BPM).is_none());
    }
}
