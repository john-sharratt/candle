//! A score drawn on the room ([`super::score`]): every light's state on every
//! sixteenth of the set, each layer of a phrase drawn with the room's
//! patterns ([`super::pattern`]) and added where they cross. Pure: the score
//! and the lights in, the frames out.

use crate::proto::wiz::Pilot;

use super::colour::Glow;
use super::light::Light;
use super::pattern::call::call;
use super::pattern::counter::counter;
use super::pattern::rotation::{beams, Beam};
use super::pattern::spectrum::spectrum;
use super::pattern::tide::tide;
use super::score::{Kind, Layer, Phrase, Score};

/// How often the room is drawn, in beats: on the sixteenths.
pub const STEP: f64 = 0.25;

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

/// What a light shows on one sixteenth: a glow, or the light handed back to
/// what it showed before the show.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cell {
    Glow(Glow),
    Back,
}

impl Cell {
    /// What a bulb is told for it; `None` for a light handed back.
    pub fn pilot(self) -> Option<Pilot> {
        match self {
            Cell::Glow(g) => Some(g.pilot()),
            Cell::Back => None,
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

/// What `layer` draws on every light, `b` beats into a phrase of `len`.
fn draw(layer: &Layer, lights: &[Light], b: f64, len: f64) -> Vec<Cell> {
    let t = (b / len).clamp(0.0, 1.0);
    let level = at((layer.level.from, layer.level.to), t);
    let kick = match layer.kick {
        Some(rest) if b.rem_euclid(1.0) >= STEP => rest,
        _ => 1.0,
    };
    let colour = layer.colour.from.toward(layer.colour.to, t);
    let n = lights.len();
    let glows: Vec<Glow> = match &layer.kind {
        Kind::Wash => vec![colour; n],
        Kind::Beam {
            width,
            turn,
            from,
            back,
            accel,
        } => {
            let dir = if *back { -1.0 } else { 1.0 };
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
        Kind::Spectrum { turn } => spectrum(lights, *turn, b),
        Kind::Strobe { every } => {
            let on = ((b / every).floor() as u64).is_multiple_of(2);
            vec![if on { colour } else { Glow::DARK }; n]
        }
        Kind::Black => vec![Glow::DARK; n],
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

/// Whether `layer` draws on `light`.
fn reaches(layer: &Layer, light: &Light) -> bool {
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
/// Refused when a layer is put `on` a track or light the room does not have.
pub fn steps(score: &Score, lights: &[Light]) -> Result<Vec<Step>, String> {
    for p in &score.phrases {
        for l in &p.layers {
            if let Some(on) = &l.on {
                if !lights.iter().any(|x| reaches(l, x)) {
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
            for (i, c) in draw(layer, lights, b, phrase.beats).into_iter().enumerate() {
                if !reaches(layer, &lights[i]) {
                    continue;
                }
                cells[i] = match (cells[i], c) {
                    (Cell::Back, _) | (_, Cell::Back) => Cell::Back,
                    (Cell::Glow(a), Cell::Glow(g)) => Cell::Glow(a.plus(g)),
                };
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

    /// **The hit is every light full white, keyed on its first sixteenth**;
    /// a strobe flips white and black on the sixteenths.
    #[test]
    fn the_hit_and_the_strobe() {
        let f = frames("1/4 beat: hit\n1 beat: strobe white");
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
