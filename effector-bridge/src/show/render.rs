//! A score drawn on the room ([`super::score`]): every light's state on every
//! sixteenth of the set, each layer of a phrase drawn with the room's
//! patterns ([`super::pattern`]) and added where they cross. Pure: the score
//! and the lights in, the frames out.

use crate::proto::wiz::{Pilot, DIM_FLOOR};

use super::colour::{Glow, FAINTEST};
use super::light::Light;
use super::pattern::call::{call, runs};
use super::pattern::counter::counter;
use super::pattern::half::half;
use super::pattern::lap::{fill, orbit, Comets};
use super::pattern::line::{alternate, chase, Runner, Way};
use super::pattern::meet::meet;
use super::pattern::rotation::{beams, Beam};
use super::pattern::spectrum::spectrum;
use super::pattern::tide::tide;
use super::pattern::twinkle::{breath, twinkle};
use super::pattern::wave::{ripple, wave};
use super::score::{Kind, Layer, Phrase, Score};

/// How often the room is drawn, in beats: on the sixteenths.
pub const STEP: f64 = 0.25;

/// The most a strobe flashes in a second: what strobes in public are held to
/// for the sake of whoever is sensitive to them.
pub const FLASHES: f64 = 4.0;

/// The room at one sixteenth.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// When, from the show's start.
    pub at_ms: f64,
    /// A moment the room was waiting for: sent at once, and again.
    pub key: bool,
    /// Every light's state, in the lights' order; `None` for a light handed
    /// back to what it showed before the show.
    pub lights: Vec<Option<Pilot>>,
}

/// What a light shows on one sixteenth: a glow, the bulb's own white at a
/// temperature and a brightness, or the light handed back to what it showed
/// before the show.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cell {
    Glow(Glow),
    White { kelvin: f64, level: f64 },
    Back,
}

impl Cell {
    /// What a bulb is told for it; `None` for a light handed back. A white
    /// too faint to show is the bulb switched off: a look leaves a light
    /// off, where a show leaves it black and on for its next flash.
    pub fn pilot(self) -> Option<Pilot> {
        match self {
            Cell::Glow(g) => Some(g.pilot()),
            Cell::White { level, .. } if level < FAINTEST => Some(Pilot::Off),
            Cell::White { kelvin, level } => Some(Pilot::White {
                kelvin: kelvin.round() as u16,
                dimming: ((level.min(1.0) * 100.0).round() as u8).max(DIM_FLOOR),
            }),
            Cell::Back => None,
        }
    }

    /// It as a glow, for blending with a colour: a white as the colour of
    /// its temperature, a light handed back as dark.
    pub fn glow(self) -> Glow {
        match self {
            Cell::Glow(g) => g,
            Cell::White { kelvin, level } => Glow::kelvin(kelvin).times(level),
            Cell::Back => Glow::DARK,
        }
    }

    /// It at `k` of its brightness; a light handed back stays handed back.
    pub fn times(self, k: f64) -> Cell {
        match self {
            Cell::Glow(g) => Cell::Glow(g.times(k)),
            Cell::White { kelvin, level } => Cell::White {
                kelvin,
                level: level * k,
            },
            Cell::Back => Cell::Back,
        }
    }

    /// It and `other` together, as two layers that cross: whites add to a
    /// white whose temperature leans to the brighter, a white over nothing is
    /// itself, and a white meeting a colour is blended as the colour of its
    /// temperature.
    pub fn plus(self, other: Cell) -> Cell {
        match (self, other) {
            (Cell::Back, _) | (_, Cell::Back) => Cell::Back,
            (Cell::Glow(a), Cell::Glow(b)) => Cell::Glow(a.plus(b)),
            (w @ Cell::White { .. }, Cell::Glow(g)) | (Cell::Glow(g), w @ Cell::White { .. })
                if g.level() <= 0.0 =>
            {
                w
            }
            (
                Cell::White {
                    kelvin: ka,
                    level: la,
                },
                Cell::White {
                    kelvin: kb,
                    level: lb,
                },
            ) => {
                let kelvin = match la + lb {
                    sum if sum > 0.0 => (ka * la + kb * lb) / sum,
                    _ => kb,
                };
                Cell::White {
                    kelvin,
                    level: (la + lb).min(1.0),
                }
            }
            (a, b) => Cell::Glow(a.glow().plus(b.glow())),
        }
    }
}

/// One sixteenth of a score, as glows: what a conductor blends.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// A moment the room was waiting for: sent at once, and again.
    pub key: bool,
    /// Every light's cell, in the lights' order.
    pub cells: Vec<Cell>,
}

fn at(across: (f64, f64), t: f64) -> f64 {
    across.0 + (across.1 - across.0) * t
}

/// Where an accelerating beam's head is `b` beats into its phrase: a turn
/// every `turn` beats in the first bar, twice as fast each bar after, so it
/// never jumps.
fn accel_turns(turn: f64, b: f64) -> f64 {
    let bar = (b / 4.0).floor();
    let mut turns = 0.0;
    for i in 0..bar as i32 {
        turns += 4.0 / (turn / 2f64.powi(i));
    }
    turns + (b - 4.0 * bar) / (turn / 2f64.powf(bar))
}

/// Each light's place round the loop, 0 first, by bearing.
fn ranks(lights: &[Light]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lights.len()).collect();
    order.sort_by(|&a, &b| lights[a].angle.total_cmp(&lights[b].angle));
    let mut rank = vec![0; lights.len()];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    rank
}

/// Whether a strobe of `every` beats is lit `b` beats in at `tempo`: lit for
/// `every`, then dark for as long, or for as many sixteenths more as keep it
/// to [`FLASHES`].
fn strobing(every: f64, tempo: f64, b: f64) -> bool {
    let least = tempo / 60.0 / FLASHES;
    let period = (2.0 * every).max((least / STEP - 1e-9).ceil() * STEP);
    b.rem_euclid(period) < every
}

/// What `layer` of `score` draws on every light, `b` beats into a phrase of
/// `len`.
fn draw(layer: &Layer, score: &Score, lights: &[Light], b: f64, len: f64) -> Vec<Cell> {
    let t = (b / len).clamp(0.0, 1.0);
    let level = at((layer.level.from, layer.level.to), t);
    let kick = match layer.hit {
        Some((hit, rest)) if !hit.falls(b) => rest,
        _ => 1.0,
    };
    let turned = score.turned;
    let dir = |back: bool| if back != turned { -1.0 } else { 1.0 };
    let toward = |bearing: f64| bearing + if turned { 180.0 } else { 0.0 };
    let colour = layer.colour.from.toward(layer.colour.to, t);
    let n = lights.len();
    if let Kind::White { kelvin } = layer.kind {
        return vec![
            Cell::White {
                kelvin,
                level: level * kick,
            };
            n
        ];
    }
    let glows: Vec<Glow> = match &layer.kind {
        Kind::Wash => vec![colour; n],
        Kind::Beam {
            width,
            turn,
            from,
            back,
            accel,
        } => {
            let dir = dir(*back);
            let turned = if *accel {
                accel_turns(*turn, b)
            } else {
                b / turn
            };
            let beam = Beam {
                colour,
                head: from + dir * 360.0 * turned,
                width: *width,
                dir,
            };
            beams(lights, &[beam])
        }
        Kind::Counter { width, turn } => {
            let hue = hue_of(colour);
            counter(lights, hue, *width, *turn, b)
                .into_iter()
                .map(|g| g.times(colour.level()))
                .collect()
        }
        Kind::Tide { width, over } => tide(lights, colour, *width, *over, b),
        Kind::Call { colours, every } => call(lights, colours, (b / every).floor() as usize),
        Kind::Meet { other, over } => meet(lights, colour, *other, *over, b),
        Kind::Orbit {
            turn,
            count,
            tail,
            back,
            accel,
        } => {
            let laps = if *accel {
                accel_turns(*turn, b)
            } else {
                b / turn
            };
            let comets = Comets {
                colour,
                count: *count,
                tail: *tail,
                dir: dir(*back),
            };
            orbit(lights, comets, laps)
        }
        Kind::Half {
            other,
            from,
            every,
            turn,
        } => {
            let swapped = every.is_some_and(|e| ((b / e).floor() as u64) % 2 == 1);
            let round = turn.map_or(0.0, |t| dir(false) * 360.0 * b / t);
            let bearing = toward(*from) + round + if swapped { 180.0 } else { 0.0 };
            half(lights, if swapped { *other } else { colour }, bearing)
        }
        Kind::Wave { from, width, over } => wave(lights, colour, toward(*from), *width, *over, b),
        Kind::Ripple { width, over, back } => ripple(lights, colour, *back, *width, *over, b),
        Kind::Chase {
            every,
            way,
            tail,
            build,
            gap,
            cross,
            canon,
        } => {
            let way = match (turned, way) {
                (true, Way::Along) => Way::Back,
                (true, Way::Back) => Way::Along,
                (_, way) => *way,
            };
            let runner = Runner {
                colour,
                way,
                tail: *tail,
                build: *build,
                gap: *gap,
                cross: *cross,
                canon: *canon,
            };
            chase(lights, runner, b / every)
        }
        Kind::Alternate {
            other,
            every,
            cross,
        } => alternate(lights, colour, *other, *cross, (b / every).floor() as usize),
        Kind::Twinkle { share, every } => twinkle(lights, colour, *share, *every, b),
        Kind::Fill { back } => fill(lights, colour, *back, t),
        Kind::Breathe { over } => vec![colour.times(breath(*over, b)); n],
        Kind::Spectrum { turn } => spectrum(lights, dir(false) * *turn, b),
        Kind::Strobe { every } => {
            let on = strobing(*every, score.tempo, b);
            vec![if on { colour } else { Glow::DARK }; n]
        }
        Kind::Black | Kind::White { .. } => vec![Glow::DARK; n],
        Kind::Hit => vec![Glow::WHITE; n],
        Kind::Handback => {
            let back = (t * n as f64).floor() as usize;
            return ranks(lights)
                .into_iter()
                .map(|r| {
                    if r <= back {
                        Cell::Back
                    } else {
                        Cell::Glow(Glow::DARK)
                    }
                })
                .collect();
        }
    };
    let scale = match layer.kind {
        Kind::Hit => 1.0,
        _ => level * kick,
    };
    glows
        .into_iter()
        .map(|g| Cell::Glow(g.times(scale)))
        .collect()
}

/// The hue a colour is nearest, in degrees: what a counter-rotation turns it
/// and its complement from.
fn hue_of(g: Glow) -> f64 {
    let [r, gr, b] = g.0;
    let (max, min) = (r.max(gr).max(b), r.min(gr).min(b));
    let d = max - min;
    if d <= f64::EPSILON {
        return 0.0;
    }
    let h = if max == r {
        ((gr - b) / d).rem_euclid(6.0)
    } else if max == gr {
        (b - r) / d + 2.0
    } else {
        (r - gr) / d + 4.0
    };
    h * 60.0
}

/// The track that is zone `n` of `lights`, counted from 1 and round again.
fn zone(lights: &[Light], n: usize) -> Option<&str> {
    let runs = runs(lights);
    let i = n.checked_sub(1)?.checked_rem(runs.len())?;
    runs.get(i).copied()
}

/// Whether `layer` draws on `light` of `lights`.
fn reaches(layer: &Layer, light: &Light, lights: &[Light]) -> bool {
    if layer
        .zone
        .is_some_and(|n| zone(lights, n) != Some(&light.run))
    {
        return false;
    }
    layer
        .on
        .as_deref()
        .is_none_or(|on| light.run.eq_ignore_ascii_case(on) || light.name.eq_ignore_ascii_case(on))
}

/// The phrase at `beat` of `score`, and the beat within it.
fn phrase_at(score: &Score, beat: f64) -> Option<(&Phrase, f64)> {
    let mut from = 0.0;
    for p in &score.phrases {
        if beat < from + p.beats {
            return Some((p, beat - from));
        }
        from += p.beats;
    }
    None
}

/// `score` drawn on `lights`: a frame every sixteenth to its end. Refused
/// when a layer is put `on` a track or light the room does not have.
pub fn render(score: &Score, lights: &[Light]) -> Result<Vec<Frame>, String> {
    let ms_a_beat = 60_000.0 / score.tempo;
    Ok(steps(score, lights)?
        .into_iter()
        .enumerate()
        .map(|(k, s)| Frame {
            at_ms: k as f64 * STEP * ms_a_beat,
            key: s.key,
            lights: s.cells.into_iter().map(Cell::pilot).collect(),
        })
        .collect())
}

/// `score` drawn on `lights` as glows, a step every sixteenth to its end.
/// Refused when a layer is put `on` a track or light the room does not have;
/// one put `where` such a track is draws nothing.
pub fn steps(score: &Score, lights: &[Light]) -> Result<Vec<Step>, String> {
    for p in &score.phrases {
        for l in &p.layers {
            if let Some(on) = &l.on {
                if !l.spare && !lights.iter().any(|x| reaches(l, x, lights)) {
                    return Err(format!("there is no track or light `{on}` in the room"));
                }
            }
        }
    }
    let count = (score.beats() / STEP).ceil() as usize;
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let beat = k as f64 * STEP;
        let Some((phrase, b)) = phrase_at(score, beat) else {
            break;
        };
        let mut cells = vec![Cell::Glow(Glow::DARK); lights.len()];
        let mut key = false;
        for layer in &phrase.layers {
            key |= layer.kind == Kind::Hit && b < STEP;
            for (i, c) in draw(layer, score, lights, b, phrase.beats)
                .into_iter()
                .enumerate()
            {
                if !reaches(layer, &lights[i], lights) {
                    continue;
                }
                cells[i] = cells[i].plus(c);
            }
        }
        out.push(Step { key, cells });
    }
    Ok(out)
}

/// When `score` ends, from its start, in milliseconds.
pub fn end_ms(score: &Score) -> f64 {
    score.beats() * 60_000.0 / score.tempo
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::colour::BLACK;
    use crate::show::light::tests::square;
    use crate::show::score::parse;

    fn frames(text: &str) -> Vec<Frame> {
        render(&parse(text).unwrap(), &square()).unwrap()
    }

    fn white() -> Option<Pilot> {
        Some(Glow::WHITE.pilot())
    }

    /// **A frame every sixteenth, at its time**: four a beat, at 128 BPM
    /// 117.1875 ms apart.
    #[test]
    fn a_frame_every_sixteenth() {
        let f = frames("2 beats: wash red");
        assert_eq!(f.len(), 8);
        assert_eq!(f[1].at_ms, 117.1875);
        assert_eq!(f[7].at_ms, 7.0 * 117.1875);
        assert_eq!(end_ms(&parse("2 beats: wash red").unwrap()), 937.5);
        assert!(f
            .iter()
            .all(|fr| fr.lights == vec![Some(Glow::hue(0.0).pilot()); 4]));
    }

    /// **A strobe flashes at most four times a second**: at 120 BPM a
    /// sixteenth on and one off, faster a sixteenth on and two off.
    #[test]
    fn a_strobe_is_held_to_four_a_second() {
        let lit = |tempo: f64, every: f64| -> Vec<usize> {
            (0..16)
                .filter(|k| strobing(every, tempo, *k as f64 * STEP))
                .collect()
        };
        assert_eq!(lit(120.0, 0.25), [0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(lit(128.0, 0.25), [0, 3, 6, 9, 12, 15]);
        assert_eq!(lit(174.0, 0.25), [0, 3, 6, 9, 12, 15]);
        assert_eq!(lit(200.0, 0.25), [0, 4, 8, 12]);
        assert_eq!(lit(174.0, 0.5), [0, 1, 4, 5, 8, 9, 12, 13]);
    }

    /// **A score turned round goes the other way**, and what opens still
    /// opens.
    #[test]
    fn a_score_turned_goes_the_other_way() {
        let first = |t: &str| frames(t)[0].lights.clone();
        assert_eq!(
            first("turned\n1 bar: chase red width 0"),
            first("1 bar: chase red width 0 back")
        );
        assert_ne!(
            first("1 bar: chase red width 0"),
            first("1 bar: chase red width 0 back")
        );
        assert_eq!(
            frames("turned\n1 bar: half red + wave blue"),
            frames("1 bar: half red from 270 + wave blue from 270")
        );
        assert_eq!(
            frames("turned\n1 bar: chase red outward + ripple blue"),
            frames("1 bar: chase red outward + ripple blue")
        );
    }

    /// **The hit is every light full white, keyed on its first sixteenth**;
    /// a strobe flips white and black on the sixteenths.
    #[test]
    fn the_hit_and_the_strobe() {
        let f = frames("tempo 120\n1/4 beat: hit\n1 beat: strobe white");
        assert!(f[0].key && f[0].lights == vec![white(); 4]);
        assert_eq!(
            f[1..].iter().map(|fr| fr.lights[0]).collect::<Vec<_>>(),
            [white(), Some(BLACK), white(), Some(BLACK)]
        );
        assert!(f[1..].iter().all(|fr| !fr.key));
    }

    /// **Layers add, and `on` keeps a layer to its track**: a red wash on the
    /// lounge under a blue wash everywhere.
    #[test]
    fn layers_add_and_keep_to_their_track() {
        let f = frames("1 beat: wash red on lounge + wash #0000ff");
        let magenta = Some(Glow([1.0, 0.0, 1.0]).pilot());
        let blue = Some(Glow::hue(240.0).pilot());
        assert_eq!(f[0].lights, [magenta, magenta, blue, blue]);
        assert_eq!(
            render(&parse("1 beat: wash red on kitchen").unwrap(), &square()),
            Err("there is no track or light `kitchen` in the room".into())
        );
        let f = frames("1 beat: wash red where kitchen + wash #0000ff");
        assert_eq!(f[0].lights, [blue; 4]);
    }

    /// **Brightness and colour run across the phrase**, and a kick leaves
    /// all of it on each beat's first sixteenth and its share after.
    #[test]
    fn brightness_colour_and_kick_run_across_the_phrase() {
        let f = frames("1 bar: wash white @.2>1");
        assert_eq!(f[0].lights[0], Some(Glow::WHITE.times(0.2).pilot()));
        assert_eq!(f[8].lights[0], Some(Glow::WHITE.times(0.6).pilot()));
        let k = frames("1 beat: wash red kick .5");
        assert_eq!(k[0].lights[0], Some(Glow::hue(0.0).pilot()));
        assert_eq!(k[1].lights[0], Some(Glow::hue(0.0).times(0.5).pilot()));
    }

    /// **A beam goes round the room by the lights' bearings**: a turn a bar,
    /// it is over the 45° light at the start of the bar's second half-beat
    /// and the 135° light a beat later.
    #[test]
    fn a_beam_goes_round_the_room() {
        let f = frames("1 bar: beam red width 20");
        let red = Some(Glow::hue(0.0).pilot());
        assert_eq!(f[2].lights[0], red, "45° at half a beat");
        assert_eq!(f[6].lights[1], red, "135° a beat later");
        assert_eq!(f[2].lights[2], Some(BLACK), "across the room, dark");
    }

    /// **An accelerating beam doubles its speed each bar and never jumps.**
    #[test]
    fn an_accelerating_beam_doubles_each_bar() {
        assert_eq!(accel_turns(4.0, 4.0), 1.0);
        assert_eq!(accel_turns(4.0, 8.0), 3.0, "a turn, then two");
        assert_eq!(accel_turns(4.0, 12.0), 7.0, "then four");
        assert_eq!(
            accel_turns(4.0, 6.0),
            2.0,
            "half way through the second bar"
        );
    }

    /// **The hand-back gives each light back in turn round the room**, until
    /// every light shows what it did before the show.
    #[test]
    fn the_handback_gives_the_lights_back_in_turn() {
        let f = frames("1 bar: handback");
        assert_eq!(f[0].lights, [None, Some(BLACK), Some(BLACK), Some(BLACK)]);
        assert_eq!(f[8].lights, [None, None, None, Some(BLACK)]);
        assert_eq!(f[15].lights, [None; 4]);
    }

    /// **A look is the bulbs' own white, light by light**: each at its
    /// temperature and brightness, a light at nothing switched off rather
    /// than left black.
    #[test]
    fn a_look_is_each_bulbs_own_white() {
        let f = frames(
            "1 beat: white 2700 @.35 on wiz_000001 + white 4000 @.6 on desk + white 3000 @0 on wiz_000002",
        );
        assert_eq!(
            f[0].lights,
            [
                Some(Pilot::White {
                    kelvin: 2700,
                    dimming: 35
                }),
                Some(Pilot::Off),
                Some(Pilot::White {
                    kelvin: 4000,
                    dimming: 60
                }),
                Some(Pilot::White {
                    kelvin: 4000,
                    dimming: 60
                }),
            ]
        );
        assert_eq!(f.len(), 4, "a frame every sixteenth, still");
    }

    /// **Whites crossing add, the temperature leaning to the brighter; a
    /// white crossing a colour blends as the colour of its temperature.**
    #[test]
    fn whites_add_and_blend_with_colours() {
        let warm = Cell::White {
            kelvin: 2700.0,
            level: 0.25,
        };
        let cool = Cell::White {
            kelvin: 6000.0,
            level: 0.5,
        };
        assert_eq!(
            warm.plus(cool),
            Cell::White {
                kelvin: 4900.0,
                level: 0.75
            }
        );
        assert_eq!(Cell::Glow(Glow::DARK).plus(warm), warm, "over nothing");
        let red = Cell::Glow(Glow::hue(0.0).times(0.5));
        assert_eq!(
            warm.plus(red),
            Cell::Glow(
                Glow::kelvin(2700.0)
                    .times(0.25)
                    .plus(Glow::hue(0.0).times(0.5))
            )
        );
        assert_eq!(warm.plus(Cell::Back), Cell::Back);
        assert_eq!(
            warm.times(0.5),
            Cell::White {
                kelvin: 2700.0,
                level: 0.125
            }
        );
    }

    /// **Half the house is lit and the halves change over**, in the second
    /// colour, and a turning line sweeps every light round.
    #[test]
    fn the_halves_change_over() {
        let f = frames("2 bars: half red blue every 4");
        let (red, blue) = (Some(Glow::hue(0.0).pilot()), Some(Glow::hue(228.0).pilot()));
        let d = Some(BLACK);
        assert_eq!(f[0].lights, [red, red, d, d], "the east");
        assert_eq!(f[16].lights, [d, d, blue, blue], "the west");
        let f = frames("1 bar: half red turn 4");
        assert_eq!(f[4].lights, [d, red, red, d], "the south, a beat on");
        assert_eq!(f[8].lights, [d, d, red, red]);
    }

    /// **The new layers are read with what they take and refused what they do
    /// not.**
    #[test]
    fn the_floor_layers_are_read() {
        let f = frames(
            "1 bar: orbit red width .2 turn 4\n1 bar: fill white\n1 bar: breathe red over 4",
        );
        let red = Some(Glow::hue(0.0).pilot());
        assert_eq!((f[0].lights[0], f[4].lights[1]), (red, red));
        assert_eq!(f[31].lights, vec![white(); 4], "filled");
        assert_eq!(f[40].lights, vec![red; 4], "the breath full");
        for bad in [
            "orbit red count 1.5",
            "half",
            "wave",
            "twinkle red share 0",
            "fill red over 2",
        ] {
            assert!(parse(&format!("1 bar: {bad}")).is_err(), "{bad}");
        }
    }

    /// **A counter-rotation turns the colour's hue and its complement**, at
    /// the colour's brightness.
    #[test]
    fn a_counter_rotation_turns_a_hue_and_its_complement() {
        assert_eq!(hue_of(Glow::hue(185.0)).round(), 185.0);
        assert_eq!(hue_of(Glow::WHITE), 0.0);
        let f = frames("1 bar: counter red");
        // Half a beat in, both ways cross over the 45° light.
        assert_eq!(f[2].lights[0], white());
    }
}
