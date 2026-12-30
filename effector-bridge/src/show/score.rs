//! The show's dialect: a set written as a few lines, compact enough for a
//! person or a model to write in one go, in the room's own terms. The room's
//! geometry is not written — the house knows where every light stands — so a
//! score says only what happens, phrase by phrase:
//!
//! ```text
//! tempo 128
//! 4 bars: beam blue @.6 width 35 turn 4         -- one slow beam round the room
//! 4 bars: call amber cyan magenta lime kick .5  -- the tracks answer each other
//! 3 bars: beam red>white @.4>1 accel            -- the build
//! 1 bar: black
//! 1/4 beat: hit
//! 1 bar: strobe white
//! 4 bars: counter red turn 4 + wash white @.15 kick 0
//! 1 bar: handback
//! ```
//!
//! **A line is a phrase**: its length — `N bar(s)` or `N beat(s)`, `N` a
//! number or a fraction — a colon, and its layers joined by `+`, which add
//! where they cross. `tempo N` sets the beats a minute (128 if it is not
//! said); `--` begins a comment.
//!
//! **The layers**:
//!
//! | Layer | Draws |
//! |---|---|
//! | `wash <colour>` | every light the colour |
//! | `beam <colour>` | a beam turning round the room; `width` degrees (30), `turn` beats a turn (4), `from` degrees (0), `back` to turn anticlockwise, `accel` to double its speed every bar |
//! | `counter <colour>` | two beams each way, the colour clockwise and its complement back; `width` (28), `turn` (4) |
//! | `tide <colour>` | a crest from the glass to the far end and back; `width` of the room's depth (0.2), `over` beats each way (4) |
//! | `call <colour> <colour> …` | the tracks lit in turn, each its own colour; `every` beats a turn (1) |
//! | `meet <colour> <colour>` | two zones of light, one from the first track and one from the last, passing through each other and back, white where they lie over each other and dark where neither is; `over` beats each way (4) |
//! | `orbit <colour>` | comets running light to light round the house, as far apart in time as the lights are on the floor; `turn` beats a lap (4), `count` of them (1), `width` the tail's share of the lap (0.3), `back`, `accel` |
//! | `half <colour> [<colour>]` | the half of the house toward `from` degrees (90, the east) lit, the other dark; `every` beats it changes sides, in the second colour if there is one, and with `turn` the line between them turns, once in so many beats |
//! | `wave <colour>` | a front of light crossing the floor toward `from` degrees (90), dark before and behind it; `width` of the way (0.3), `over` beats a crossing (4) |
//! | `ripple <colour>` | a ring of light from the middle of the house out, or `back`, from its edges in; `width` (0.35), `over` (4) |
//! | `chase <colour>` | a light running down each track, all of them in step; `every` beats a light (1/2), `width` the steps its tail dies in (1); `back`, `bounce`, `outward` from the middle, `inward` to it; `build` keeps what it has reached lit, `gap` runs a dark light down a lit track, `cross` turns every other track against its neighbour, `canon` begins each track a step after the last |
//! | `alternate <colour> [<colour>]` | neighbours down each track taking turns, the others in the second colour or dark; `every` beats (1), `cross` |
//! | `twinkle <colour>` | lights glinting by themselves and dying away; `share` of them at once (0.25), `every` beats (1) |
//! | `fill <colour>` | the house filling a light at a time round the loop across the phrase, or `back`, emptying |
//! | `breathe <colour>` | every light swelling and falling; `over` beats a breath (8) |
//! | `spectrum` | the colour wheel laid round the room, turning; `turn` (4) |
//! | `strobe <colour>` | the colour lit for `every` beats (1/4) and black for as long, held to four flashes a second whatever the tempo |
//! | `black` | nothing |
//! | `hit` | every light full white, sent at once and again |
//! | `handback` | every light back to what it showed before the show, in turn round the room |
//! | `white <kelvin>` | every light white at that temperature, 2200 to 6500, from the bulb's own white; at `@0` the bulb is switched off — what the house's looks are drawn with |
//!
//! **Every layer also takes** `@L` — its brightness, 0 to 1, or `@A>B` rising
//! or falling across the phrase — `kick K`, full on each beat's first
//! sixteenth and `K` of it for the rest, `snare K`, the same on the second and
//! fourth beats alone, `hat K`, on the half beats, `on <track or light>`, to draw
//! only there (`where <track>` the same, and nothing in a room without it), and `zone N`, to draw only on the room's `N`th track, counted
//! round again in a room with fewer: how a script written for no one room gives
//! each part of it something of its own, and leaves the rest dark. **A colour** is a name (`red orange amber yellow lime green
//! cyan blue violet purple magenta pink white black`), `#rrggbb` or
//! `hue:<degrees>`, and `A>B` fades from one to the other across the phrase.

//!
//! A line reading `turned` turns the whole score round: what goes clockwise,
//! down a track or toward a bearing goes the other way. What opens still
//! opens, and what closes still closes.

use super::colour::Glow;
use super::pattern::line::Way;

/// The tempo a score that names none plays at.
pub const TEMPO: f64 = 128.0;
/// The fastest tempo a score may name: at a change a sixteenth, a bulb is
/// asked at most 13 times a second, under the 17 the room's bulbs keep up
/// with.
pub const MAX_TEMPO: f64 = 200.0;
/// The longest a show may run, in seconds.
pub const MAX_SECONDS: f64 = 600.0;

/// The colours a score names by name.
const NAMED: [(&str, f64); 12] = [
    ("red", 0.0),
    ("orange", 25.0),
    ("amber", 40.0),
    ("yellow", 58.0),
    ("lime", 95.0),
    ("green", 125.0),
    ("cyan", 185.0),
    ("blue", 228.0),
    ("violet", 268.0),
    ("purple", 285.0),
    ("magenta", 305.0),
    ("pink", 330.0),
];

/// A value across a phrase: what it is at the start, and at the end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Across<T> {
    pub from: T,
    pub to: T,
}

impl<T: Copy> Across<T> {
    pub fn steady(v: T) -> Across<T> {
        Across { from: v, to: v }
    }
}

/// What a layer draws.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Wash,
    Beam {
        width: f64,
        turn: f64,
        from: f64,
        back: bool,
        accel: bool,
    },
    Counter {
        width: f64,
        turn: f64,
    },
    Tide {
        width: f64,
        over: f64,
    },
    Call {
        colours: Vec<Glow>,
        every: f64,
    },
    /// Two zones crossing the tracks, `one` the layer's colour.
    Meet {
        other: Glow,
        over: f64,
    },
    /// Comets running the lap of the house.
    Orbit {
        turn: f64,
        count: usize,
        tail: f64,
        back: bool,
        accel: bool,
    },
    /// The half of the house toward `from` lit.
    Half {
        other: Glow,
        from: f64,
        every: Option<f64>,
        turn: Option<f64>,
    },
    /// A front crossing the floor toward `from`.
    Wave {
        from: f64,
        width: f64,
        over: f64,
    },
    Ripple {
        width: f64,
        over: f64,
        back: bool,
    },
    Twinkle {
        share: f64,
        every: f64,
    },
    /// What runs down every track.
    Chase {
        every: f64,
        way: Way,
        tail: f64,
        build: bool,
        gap: bool,
        cross: bool,
        canon: bool,
    },
    /// Neighbours down every track taking turns.
    Alternate {
        other: Option<Glow>,
        every: f64,
        cross: bool,
    },
    /// The lap filling light by light across the phrase.
    Fill {
        back: bool,
    },
    Breathe {
        over: f64,
    },
    Spectrum {
        turn: f64,
    },
    Strobe {
        every: f64,
    },
    Black,
    Hit,
    Handback,
    /// The bulb's own white at a temperature.
    White {
        kelvin: f64,
    },
}

/// The warmest white a bulb's own white makes.
pub const WARMEST: f64 = 2200.0;
/// The coolest white a bulb's own white makes.
pub const COOLEST: f64 = 6500.0;

/// What of the beat a layer is full on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hit {
    /// Every beat.
    Kick,
    /// The second and fourth beats of the bar.
    Snare,
    /// Half way between the beats.
    Hat,
}

impl Hit {
    /// Whether it falls on the sixteenth `b` beats in.
    pub fn falls(self, b: f64) -> bool {
        let (every, at) = match self {
            Hit::Kick => (1.0, 0.0),
            Hit::Snare => (2.0, 1.0),
            Hit::Hat => (1.0, 0.5),
        };
        (at..at + 0.25).contains(&b.rem_euclid(every))
    }

    fn parse(s: &str) -> Option<Hit> {
        Some(match s {
            "kick" => Hit::Kick,
            "snare" => Hit::Snare,
            "hat" => Hit::Hat,
            _ => return None,
        })
    }
}

/// One layer of a phrase.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub kind: Kind,
    pub colour: Across<Glow>,
    pub level: Across<f64>,
    /// What it is full on, and what of it shows the rest of the time; `None`
    /// for all of it always.
    pub hit: Option<(Hit, f64)>,
    /// The track or the light it alone draws on.
    pub on: Option<String>,
    /// Whether a room without that track or light is drawn without it,
    /// rather than refused.
    pub spare: bool,
    /// The track it alone draws on, by its place among the room's, from 1.
    pub zone: Option<usize>,
}

/// One line of a score.
#[derive(Debug, Clone, PartialEq)]
pub struct Phrase {
    pub beats: f64,
    pub layers: Vec<Layer>,
}

/// A score, read.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub tempo: f64,
    /// Whether everything with a direction goes the other way.
    pub turned: bool,
    pub phrases: Vec<Phrase>,
}

impl Score {
    /// Its length in beats.
    pub fn beats(&self) -> f64 {
        self.phrases.iter().map(|p| p.beats).sum()
    }

    /// Its length in seconds.
    pub fn seconds(&self) -> f64 {
        self.beats() * 60.0 / self.tempo
    }
}

/// A number as a score writes it: `4`, `.6`, `8/3`.
fn number(s: &str) -> Option<f64> {
    let v = match s.split_once('/') {
        Some((a, b)) => a.trim().parse::<f64>().ok()? / b.trim().parse::<f64>().ok()?,
        None => s.trim().parse::<f64>().ok()?,
    };
    v.is_finite().then_some(v)
}

/// A colour as a score writes it: a name, `#rrggbb` or `hue:<degrees>`.
pub fn colour(s: &str) -> Result<Glow, String> {
    match NAMED.iter().find(|(name, _)| *name == s) {
        Some((_, hue)) => Ok(Glow::hue(*hue)),
        None => Glow::parse(s),
    }
}

/// Whether `s` is a colour, or a fade between two.
fn is_colour(s: &str) -> bool {
    s.split('>').all(|c| colour(c).is_ok())
}

fn across<T: Copy>(s: &str, one: impl Fn(&str) -> Result<T, String>) -> Result<Across<T>, String> {
    match s.split_once('>') {
        Some((a, b)) => Ok(Across {
            from: one(a)?,
            to: one(b)?,
        }),
        None => one(s).map(Across::steady),
    }
}

fn level(s: &str) -> Result<f64, String> {
    number(s)
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| format!("`@{s}` is no brightness: a number from 0 to 1"))
}

/// One layer, `text`.
fn layer(text: &str) -> Result<Layer, String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let Some((&name, rest)) = words.split_first() else {
        return Err("a `+` with no layer after it".into());
    };
    let (kelvin, rest) = match (name, rest.split_first()) {
        ("white", Some((&k, after))) => {
            let kelvin = number(k)
                .filter(|k| (WARMEST..=COOLEST).contains(k))
                .ok_or_else(|| {
                    format!("`white {k}` is no white: kelvin from {WARMEST} to {COOLEST}")
                })?;
            (Some(kelvin), after)
        }
        ("white", None) => return Err("`white` names no temperature: `white 2700`".into()),
        _ => (None, rest),
    };
    let mut l = Layer {
        kind: Kind::Black,
        colour: Across::steady(Glow::WHITE),
        level: Across::steady(1.0),
        hit: None,
        on: None,
        spare: false,
        zone: None,
    };
    let mut colours = Vec::new();
    let mut named: Vec<(&str, f64)> = Vec::new();
    let mut flags: Vec<&str> = Vec::new();
    let mut it = rest.iter().copied();
    while let Some(w) = it.next() {
        match w {
            _ if w.starts_with('@') => l.level = across(&w[1..], level)?,
            "on" | "where" => {
                let named = it.next();
                l.on = Some(
                    named
                        .ok_or_else(|| format!("`{w}` names no track or light"))?
                        .to_string(),
                );
                l.spare = w == "where";
            }
            "zone" => {
                let n = it.next().and_then(|n| n.parse().ok()).filter(|n| *n > 0);
                l.zone = Some(n.ok_or("`zone` is followed by no number from 1")?);
            }
            "width" | "turn" | "from" | "over" | "every" | "kick" | "snare" | "hat" | "count"
            | "share" => {
                let v = it
                    .next()
                    .and_then(number)
                    .ok_or_else(|| format!("`{w}` is followed by no number"))?;
                named.push((w, v));
            }
            "back" | "accel" | "bounce" | "outward" | "inward" | "build" | "gap" | "cross"
            | "canon" => flags.push(w),
            _ if is_colour(w) => colours.push(across(w, colour)?),
            _ => return Err(format!("`{w}` means nothing to `{name}`")),
        }
    }
    let get = |key: &str, default: f64| -> f64 {
        named
            .iter()
            .rev()
            .find(|(k, _)| *k == key)
            .map_or(default, |(_, v)| *v)
    };
    let mut hits = named.iter().filter_map(|(k, v)| Some((Hit::parse(k)?, *v)));
    l.hit = hits.next();
    if hits.next().is_some() {
        return Err("a layer takes one of `kick`, `snare` and `hat`".into());
    }
    let allowed: &[&str] = match name {
        "beam" => &["width", "turn", "from", "back", "accel"],
        "counter" => &["width", "turn"],
        "tide" => &["width", "over"],
        "call" => &["every"],
        "meet" => &["over"],
        "orbit" => &["turn", "count", "width", "back", "accel"],
        "half" => &["from", "every", "turn"],
        "wave" => &["from", "width", "over"],
        "ripple" => &["width", "over", "back"],
        "chase" => &[
            "every", "width", "back", "bounce", "outward", "inward", "build", "gap", "cross",
            "canon",
        ],
        "alternate" => &["every", "cross"],
        "twinkle" => &["share", "every"],
        "fill" => &["back"],
        "breathe" => &["over"],
        "spectrum" => &["turn"],
        "strobe" => &["every"],
        _ => &[],
    };
    if let Some(w) = named
        .iter()
        .map(|(k, _)| *k)
        .chain(flags.iter().copied())
        .find(|k| !allowed.contains(k) && (Hit::parse(k).is_none() || name == "strobe"))
    {
        return Err(format!("`{w}` means nothing to `{name}`"));
    }
    let one_colour = |l: &mut Layer| -> Result<(), String> {
        match colours.as_slice() {
            [c] => {
                l.colour = *c;
                Ok(())
            }
            [] => Err(format!("`{name}` names no colour")),
            _ => Err(format!("`{name}` takes one colour")),
        }
    };
    let positive = |key: &str, default: f64| -> Result<f64, String> {
        let v = get(key, default);
        (v > 0.0)
            .then_some(v)
            .ok_or_else(|| format!("`{key}` must be more than 0"))
    };
    let given = |key: &str| named.iter().any(|(k, _)| *k == key);
    let kind = match name {
        "orbit" => {
            one_colour(&mut l)?;
            let count = positive("count", 1.0)?;
            if count.fract() != 0.0 {
                return Err("`count` must be a whole number".into());
            }
            Kind::Orbit {
                turn: positive("turn", 4.0)?,
                count: count as usize,
                tail: positive("width", 0.3)?,
                back: flags.contains(&"back"),
                accel: flags.contains(&"accel"),
            }
        }
        "half" => {
            let (one, other) = match colours.as_slice() {
                [one] => (*one, one.from),
                [one, other] => (*one, other.from),
                _ => return Err("`half` takes one colour or two".into()),
            };
            l.colour = one;
            Kind::Half {
                other,
                from: get("from", 90.0),
                every: given("every").then(|| positive("every", 4.0)).transpose()?,
                turn: given("turn").then(|| positive("turn", 4.0)).transpose()?,
            }
        }
        "wave" => {
            one_colour(&mut l)?;
            Kind::Wave {
                from: get("from", 90.0),
                width: positive("width", 0.3)?,
                over: positive("over", 4.0)?,
            }
        }
        "ripple" => {
            one_colour(&mut l)?;
            Kind::Ripple {
                width: positive("width", 0.35)?,
                over: positive("over", 4.0)?,
                back: flags.contains(&"back"),
            }
        }
        "chase" => {
            one_colour(&mut l)?;
            let ways: Vec<Way> = flags
                .iter()
                .filter_map(|f| {
                    Some(match *f {
                        "back" => Way::Back,
                        "bounce" => Way::Bounce,
                        "outward" => Way::Outward,
                        "inward" => Way::Inward,
                        _ => return None,
                    })
                })
                .collect();
            let way = match ways.as_slice() {
                [] => Way::Along,
                [way] => *way,
                _ => {
                    return Err(
                        "a chase goes one way: `back`, `bounce`, `outward` or `inward`".into(),
                    )
                }
            };
            Kind::Chase {
                every: positive("every", 0.5)?,
                way,
                tail: get("width", 1.0).max(0.0),
                build: flags.contains(&"build"),
                gap: flags.contains(&"gap"),
                cross: flags.contains(&"cross"),
                canon: flags.contains(&"canon"),
            }
        }
        "alternate" => {
            let (one, other) = match colours.as_slice() {
                [one] => (*one, None),
                [one, other] => (*one, Some(other.from)),
                _ => return Err("`alternate` takes one colour or two".into()),
            };
            l.colour = one;
            Kind::Alternate {
                other,
                every: positive("every", 1.0)?,
                cross: flags.contains(&"cross"),
            }
        }
        "twinkle" => {
            one_colour(&mut l)?;
            Kind::Twinkle {
                share: positive("share", 0.25)?,
                every: positive("every", 1.0)?,
            }
        }
        "fill" => {
            one_colour(&mut l)?;
            Kind::Fill {
                back: flags.contains(&"back"),
            }
        }
        "breathe" => {
            one_colour(&mut l)?;
            Kind::Breathe {
                over: positive("over", 8.0)?,
            }
        }
        "wash" => {
            one_colour(&mut l)?;
            Kind::Wash
        }
        "beam" => {
            one_colour(&mut l)?;
            Kind::Beam {
                width: positive("width", 30.0)?,
                turn: positive("turn", 4.0)?,
                from: get("from", 0.0),
                back: flags.contains(&"back"),
                accel: flags.contains(&"accel"),
            }
        }
        "counter" => {
            one_colour(&mut l)?;
            Kind::Counter {
                width: positive("width", 28.0)?,
                turn: positive("turn", 4.0)?,
            }
        }
        "tide" => {
            one_colour(&mut l)?;
            Kind::Tide {
                width: positive("width", 0.2)?,
                over: positive("over", 4.0)?,
            }
        }
        "call" => {
            if colours.is_empty() {
                return Err("`call` names no colours".into());
            }
            Kind::Call {
                colours: colours.iter().map(|c| c.from).collect(),
                every: positive("every", 1.0)?,
            }
        }
        "meet" => {
            let [one, other] = colours.as_slice() else {
                return Err("`meet` takes two colours".into());
            };
            l.colour = *one;
            Kind::Meet {
                other: other.from,
                over: positive("over", 4.0)?,
            }
        }
        "spectrum" | "black" | "hit" | "handback" | "white" if !colours.is_empty() => {
            return Err(format!("`{name}` takes no colour"))
        }
        "white" => Kind::White {
            kelvin: kelvin.unwrap_or(WARMEST),
        },
        "spectrum" => Kind::Spectrum {
            turn: positive("turn", 4.0)?,
        },
        "strobe" => {
            one_colour(&mut l)?;
            let every = positive("every", 0.25)?;
            if (every / 0.25).fract() != 0.0 {
                return Err("a strobe flips on the sixteenths: `every` 1/4, 1/2, 1 …".into());
            }
            Kind::Strobe { every }
        }
        "black" => Kind::Black,
        "hit" => Kind::Hit,
        "handback" => Kind::Handback,
        other => {
            return Err(format!(
                "`{other}` is no layer: wash, beam, counter, tide, call, meet, orbit, half, wave, \
                 ripple, chase, alternate, twinkle, fill, breathe, spectrum, strobe, black, hit, \
                 handback or white"
            ))
        }
    };
    l.kind = kind;
    Ok(l)
}

/// A phrase's length: `4 bars`, `1 bar`, `2 beats`, `1/4 beat`.
fn length(s: &str) -> Result<f64, String> {
    let mut words = s.split_whitespace();
    let (Some(n), Some(unit), None) = (words.next(), words.next(), words.next()) else {
        return Err(format!("`{s}` is no length: `4 bars` or `2 beats`"));
    };
    let n = number(n)
        .filter(|n| *n > 0.0)
        .ok_or_else(|| format!("`{s}` is no length: `4 bars` or `2 beats`"))?;
    match unit {
        "bar" | "bars" => Ok(n * 4.0),
        "beat" | "beats" => Ok(n),
        _ => Err(format!("`{s}` is no length: `4 bars` or `2 beats`")),
    }
}

/// Read a score, whole: refused at its first fault, naming the line.
pub fn parse(text: &str) -> Result<Score, String> {
    let mut score = Score {
        tempo: TEMPO,
        turned: false,
        phrases: Vec::new(),
    };
    for (i, raw) in text.lines().enumerate() {
        let at = |e: String| format!("line {}: {e}", i + 1);
        let line = raw.split("--").next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "turned" {
            score.turned = true;
            continue;
        }
        if let Some(t) = line.strip_prefix("tempo ") {
            score.tempo = number(t)
                .filter(|t| *t > 0.0 && *t <= MAX_TEMPO)
                .ok_or_else(|| {
                    at(format!(
                        "`{t}` is no tempo: beats a minute, up to {MAX_TEMPO}"
                    ))
                })?;
            continue;
        }
        let Some((len, layers)) = line.split_once(':') else {
            return Err(at(format!(
                "`{line}` is no phrase: a length, a colon, and its layers"
            )));
        };
        let beats = length(len).map_err(at)?;
        let layers = layers
            .split('+')
            .map(|l| layer(l.trim()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(at)?;
        score.phrases.push(Phrase { beats, layers });
    }
    if score.phrases.is_empty() {
        return Err("the score has no phrases".into());
    }
    if score.seconds() > MAX_SECONDS {
        return Err(format!(
            "the score runs {:.0} seconds: a show is at most {MAX_SECONDS:.0}",
            score.seconds()
        ));
    }
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layer may be a zone's alone, and two zones may meet.**
    #[test]
    fn zones_are_read() {
        let s = parse("1 bar: meet red blue over 2 @.5 + wash lime zone 3").unwrap();
        let [meet, wash] = s.phrases[0].layers.as_slice() else {
            panic!()
        };
        let other = Glow::hue(228.0);
        assert_eq!(meet.kind, Kind::Meet { other, over: 2.0 });
        assert_eq!((meet.colour.from, meet.zone), (Glow::hue(0.0), None));
        assert_eq!(wash.zone, Some(3));
        assert!(parse("1 bar: meet red").is_err());
        assert!(parse("1 bar: wash red zone 0").is_err());
    }

    /// **A chase says how it runs, an alternation what the others show, and
    /// either what it hits on.**
    #[test]
    fn the_lines_are_read() {
        let s = parse(
            "turned\n1 bar: chase red every 1 width 2 bounce gap canon + alternate red blue cross snare .2",
        )
        .unwrap();
        assert!(s.turned && !parse("1 bar: black").unwrap().turned);
        let [chase, alternate] = s.phrases[0].layers.as_slice() else {
            panic!()
        };
        assert_eq!(
            chase.kind,
            Kind::Chase {
                every: 1.0,
                way: Way::Bounce,
                tail: 2.0,
                build: false,
                gap: true,
                cross: false,
                canon: true,
            }
        );
        assert_eq!(
            alternate.kind,
            Kind::Alternate {
                other: Some(Glow::hue(228.0)),
                every: 1.0,
                cross: true,
            }
        );
        assert_eq!(alternate.hit, Some((Hit::Snare, 0.2)));
        let fault = |t: &str| parse(t).unwrap_err();
        assert_eq!(
            fault("1 bar: chase red inward outward"),
            "line 1: a chase goes one way: `back`, `bounce`, `outward` or `inward`"
        );
        assert_eq!(
            fault("1 bar: wash red kick 0 hat 0"),
            "line 1: a layer takes one of `kick`, `snare` and `hat`"
        );
        assert_eq!(
            fault("1 bar: beam red gap"),
            "line 1: `gap` means nothing to `beam`"
        );
    }

    /// **The kick is every beat, the snare the second and fourth, the hat
    /// half way between.**
    #[test]
    fn a_hit_falls_on_its_beats() {
        let on = |h: Hit| -> Vec<f64> {
            (0..16)
                .map(|k| f64::from(k) * 0.25)
                .filter(|b| h.falls(*b))
                .collect()
        };
        assert_eq!(on(Hit::Kick), [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(on(Hit::Snare), [1.0, 3.0]);
        assert_eq!(on(Hit::Hat), [0.5, 1.5, 2.5, 3.5]);
    }

    /// **A score reads phrase by phrase**: lengths in bars and beats, its
    /// tempo, comments and blank lines left out.
    #[test]
    fn a_score_reads_phrase_by_phrase() {
        let s = parse(
            "tempo 120\n\
             -- the set\n\
             4 bars: beam blue @.6 width 35 turn 4\n\
             \n\
             1/4 beat: hit -- the drop\n",
        )
        .unwrap();
        assert_eq!(s.tempo, 120.0);
        assert_eq!(s.phrases.len(), 2);
        assert_eq!(s.phrases[0].beats, 16.0);
        assert_eq!(s.phrases[1].beats, 0.25);
        assert_eq!(s.beats(), 16.25);
        assert_eq!(s.seconds(), 8.125);
        let beam = &s.phrases[0].layers[0];
        assert_eq!(beam.colour, Across::steady(Glow::hue(228.0)));
        assert_eq!(beam.level, Across::steady(0.6));
        assert_eq!(
            beam.kind,
            Kind::Beam {
                width: 35.0,
                turn: 4.0,
                from: 0.0,
                back: false,
                accel: false
            }
        );
        assert_eq!(s.phrases[1].layers[0].kind, Kind::Hit);
    }

    /// **Layers join with `+`, and each takes its brightness, kick, track,
    /// fades and fractions.**
    #[test]
    fn layers_join_and_take_their_words() {
        let s = parse(
            "3 bars: beam red>white @.4>1 turn 8/3 back accel on lounge + wash #ff00c8 @.12 kick 0",
        )
        .unwrap();
        let [beam, wash] = s.phrases[0].layers.as_slice() else {
            panic!("two layers")
        };
        assert_eq!(
            beam.colour,
            Across {
                from: Glow::hue(0.0),
                to: Glow::WHITE
            }
        );
        assert_eq!(beam.level, Across { from: 0.4, to: 1.0 });
        assert_eq!(beam.on.as_deref(), Some("lounge"));
        assert_eq!(
            beam.kind,
            Kind::Beam {
                width: 30.0,
                turn: 8.0 / 3.0,
                from: 0.0,
                back: true,
                accel: true
            }
        );
        assert_eq!(wash.colour.from, Glow::rgb(255, 0, 200));
        assert_eq!(wash.hit, Some((Hit::Kick, 0.0)));
        let call = &parse("4 bars: call amber cyan every 2").unwrap().phrases[0].layers[0];
        assert_eq!(
            call.kind,
            Kind::Call {
                colours: vec![Glow::hue(40.0), Glow::hue(185.0)],
                every: 2.0
            }
        );
        assert_eq!(
            parse("1 bar: strobe white").unwrap().phrases[0].layers[0].kind,
            Kind::Strobe { every: 0.25 }
        );
        assert_eq!(parse("1 bar: handback").unwrap().tempo, TEMPO);
        let white = &parse("4 beats: white 2700 @.35 on wiz_1").unwrap().phrases[0].layers[0];
        assert_eq!(white.kind, Kind::White { kelvin: 2700.0 });
        assert_eq!(white.level, Across::steady(0.35));
        assert_eq!(white.on.as_deref(), Some("wiz_1"));
    }

    /// **A fault refuses the score, naming its line and what was wrong.**
    #[test]
    fn a_fault_names_its_line() {
        let fault = |s: &str| parse(s).unwrap_err();
        assert_eq!(
            fault("4 bars: wash red\n2 bars: sparkle red"),
            "line 2: `sparkle` is no layer: wash, beam, counter, tide, call, meet, orbit, half, wave, ripple, chase, alternate, twinkle, fill, breathe, spectrum, strobe, \
             black, hit, handback or white"
        );
        assert_eq!(
            fault("1 bar: white"),
            "line 1: `white` names no temperature: `white 2700`"
        );
        assert_eq!(
            fault("1 bar: white 1800"),
            "line 1: `white 1800` is no white: kelvin from 2200 to 6500"
        );
        assert_eq!(
            fault("1 bar: white 2700 red"),
            "line 1: `white` takes no colour"
        );
        assert_eq!(fault("4 bars: beam"), "line 1: `beam` names no colour");
        assert_eq!(
            fault("4 bars: wash red over 2"),
            "line 1: `over` means nothing to `wash`"
        );
        assert_eq!(
            fault("4 bars: beam red wiggle"),
            "line 1: `wiggle` means nothing to `beam`"
        );
        assert_eq!(
            fault("4 bars: beam red turn"),
            "line 1: `turn` is followed by no number"
        );
        assert_eq!(
            fault("4 bars: beam red turn 0"),
            "line 1: `turn` must be more than 0"
        );
        assert_eq!(
            fault("4 bars: wash red @2"),
            "line 1: `@2` is no brightness: a number from 0 to 1"
        );
        assert_eq!(
            fault("4 furlongs: wash red"),
            "line 1: `4 furlongs` is no length: `4 bars` or `2 beats`"
        );
        assert_eq!(
            fault("wash red"),
            "line 1: `wash red` is no phrase: a length, a colon, and its layers"
        );
        assert_eq!(
            fault("tempo 400\n1 bar: hit"),
            "line 1: `400` is no tempo: beats a minute, up to 200"
        );
        assert_eq!(
            fault("1 bar: strobe white every 1/8"),
            "line 1: a strobe flips on the sixteenths: `every` 1/4, 1/2, 1 …"
        );
        assert_eq!(fault("1 bar: hit red"), "line 1: `hit` takes no colour");
        assert_eq!(fault("-- nothing"), "the score has no phrases");
        assert_eq!(
            fault("400 bars: black"),
            "the score runs 750 seconds: a show is at most 600"
        );
    }
}
