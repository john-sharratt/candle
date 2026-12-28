//! How one script hands the room to the next (`docs/house_lights.md` §6.9):
//! a parameter of every ask. Each light's outgoing and incoming cells are
//! blended over the transition's window, measured in the incoming script's
//! beats.

use serde::{Deserialize, Serialize};

use super::colour::Glow;
use super::render::Cell;

/// A hand-over.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "beats", rename_all = "snake_case")]
pub enum Transition {
    /// The new look at once.
    Cut,
    /// The old look cross-faded into the new over these beats.
    Fade(f64),
    /// The old look down to dark, then the new look up, over these beats.
    Black(f64),
    /// Every light full white for a sixteenth, sent at once, then the new look.
    Hit,
    /// The new look coming in across the floor from the west over these
    /// beats, light by light, the old one leaving ahead of it.
    Sweep(f64),
}

/// How much of a sweep each light's own change takes.
const EDGE: f64 = 0.35;

/// A sixteenth, in beats: how long a hit's flash lasts.
pub const FLASH: f64 = 0.25;

/// `p` of the way from `old` to `new`. Two whites fade in the bulbs' own
/// white, temperature and brightness both running; a white fades up from or
/// down to nothing in its own white; anything else fades as colours, a white
/// as the colour of its temperature.
fn fade(old: Cell, new: Cell, p: f64) -> Cell {
    let dark = |c: Cell| matches!(c, Cell::Back) || matches!(c, Cell::Glow(g) if g.level() <= 0.0);
    match (old, new) {
        (
            Cell::White {
                kelvin: ka,
                level: la,
            },
            Cell::White {
                kelvin: kb,
                level: lb,
            },
        ) => Cell::White {
            kelvin: ka + (kb - ka) * p,
            level: la + (lb - la) * p,
        },
        (o, Cell::White { kelvin, level }) if dark(o) => Cell::White {
            kelvin,
            level: level * p,
        },
        (Cell::White { kelvin, level }, n) if dark(n) => Cell::White {
            kelvin,
            level: level * (1.0 - p),
        },
        (o, n) => Cell::Glow(o.glow().toward(n.glow(), p)),
    }
}

impl Transition {
    /// A transition as an ask writes it: `cut`, `fade 2`, `black 1`, `hit`,
    /// `sweep 8`.
    pub fn parse(s: &str) -> Result<Transition, String> {
        let mut words = s.split_whitespace();
        let (kind, beats) = (words.next().unwrap_or_default(), words.next());
        let beats = |default: f64| -> Result<f64, String> {
            match beats {
                None => Ok(default),
                Some(b) => b
                    .parse::<f64>()
                    .ok()
                    .filter(|b| b.is_finite() && *b > 0.0)
                    .ok_or_else(|| format!("`{b}` is no number of beats")),
            }
        };
        let t = match kind {
            "cut" => Transition::Cut,
            "fade" => Transition::Fade(beats(2.0)?),
            "black" => Transition::Black(beats(1.0)?),
            "hit" => Transition::Hit,
            "sweep" => Transition::Sweep(beats(8.0)?),
            other => {
                return Err(format!(
                    "`{other}` is no transition: cut, fade N, black N, hit or sweep N"
                ))
            }
        };
        if words.next().is_some() {
            return Err(format!(
                "`{s}` is no transition: cut, fade N, black N, hit or sweep N"
            ));
        }
        Ok(t)
    }

    /// How long it takes, in beats.
    pub fn beats(self) -> f64 {
        match self {
            Transition::Cut => 0.0,
            Transition::Fade(b) | Transition::Black(b) | Transition::Sweep(b) => b,
            Transition::Hit => FLASH,
        }
    }

    /// What a light `east` of the way across the floor, 0 to 1, shows `into`
    /// beats into the transition, from `old` to `new`; past its window, `new`.
    pub fn blend(self, old: Cell, new: Cell, into: f64, east: f64) -> Cell {
        let len = self.beats();
        if len <= 0.0 || into >= len {
            return new;
        }
        let p = (into / len).clamp(0.0, 1.0);
        match self {
            Transition::Cut => new,
            Transition::Hit => Cell::Glow(Glow::WHITE),
            Transition::Fade(_) => fade(old, new, p),
            Transition::Sweep(_) => {
                let own = (p - east * (1.0 - EDGE)) / EDGE;
                match own {
                    own if own <= 0.0 => old,
                    own if own >= 1.0 => new,
                    own => fade(old, new, own),
                }
            }
            Transition::Black(_) if p < 0.5 => match old {
                Cell::Back => Cell::Glow(Glow::DARK),
                o => o.times(1.0 - 2.0 * p),
            },
            Transition::Black(_) => match new {
                Cell::Back => Cell::Glow(Glow::DARK),
                n => n.times(2.0 * p - 1.0),
            },
        }
    }

    /// Whether the moment `into` beats in is one the room waits for: a hit's
    /// flash.
    pub fn key(self, into: f64) -> bool {
        matches!(self, Transition::Hit) && into < FLASH
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn red() -> Cell {
        Cell::Glow(Glow::hue(0.0))
    }

    fn blue() -> Cell {
        Cell::Glow(Glow::hue(240.0))
    }

    /// **A transition reads as an ask writes it**, with its beats or a
    /// default, and anything else is refused.
    #[test]
    fn a_transition_reads_as_written() {
        assert_eq!(Transition::parse("cut"), Ok(Transition::Cut));
        assert_eq!(Transition::parse("fade"), Ok(Transition::Fade(2.0)));
        assert_eq!(Transition::parse("fade 4"), Ok(Transition::Fade(4.0)));
        assert_eq!(
            Transition::parse("black 1/1"),
            Err("`1/1` is no number of beats".into())
        );
        assert_eq!(Transition::parse("black 0.5"), Ok(Transition::Black(0.5)));
        assert_eq!(Transition::parse("hit"), Ok(Transition::Hit));
        assert_eq!(
            Transition::parse("wipe"),
            Err("`wipe` is no transition: cut, fade N, black N, hit or sweep N".into())
        );
        assert!(Transition::parse("fade 2 3").is_err());
        assert!(Transition::parse("fade -1").is_err());
    }

    /// **A fade runs from the old glow to the new**, halfway at its middle.
    #[test]
    fn a_fade_runs_from_old_to_new() {
        let t = Transition::Fade(2.0);
        assert_eq!(t.blend(red(), blue(), 0.0, 0.0), red());
        assert_eq!(
            t.blend(red(), blue(), 1.0, 0.0),
            Cell::Glow(Glow([0.5, 0.0, 0.5]))
        );
        assert_eq!(
            t.blend(red(), blue(), 2.0, 0.0),
            blue(),
            "past the window, the new"
        );
        assert_eq!(
            t.blend(red(), Cell::Back, 3.0, 0.0),
            Cell::Back,
            "a fade home ends home"
        );
        assert_eq!(
            t.blend(red(), Cell::Back, 1.0, 0.0),
            Cell::Glow(Glow([0.5, 0.0, 0.0])),
            "and fades down on its way"
        );
    }

    /// **A black dips to dark at its middle and rises into the new look.**
    #[test]
    fn a_black_dips_to_dark() {
        let t = Transition::Black(2.0);
        assert_eq!(
            t.blend(red(), blue(), 0.5, 0.0),
            Cell::Glow(Glow([0.5, 0.0, 0.0]))
        );
        assert_eq!(t.blend(red(), blue(), 1.0, 0.0), Cell::Glow(Glow::DARK));
        assert_eq!(
            t.blend(red(), blue(), 1.5, 0.0),
            Cell::Glow(Glow([0.0, 0.0, 0.5]))
        );
        assert_eq!(t.blend(red(), Cell::Back, 1.5, 0.0), Cell::Glow(Glow::DARK));
    }

    /// **Two whites fade in the bulbs' own white**, temperature and
    /// brightness both running; a white rises from nothing and falls to it
    /// in its own white; a white meeting a colour fades as colours.
    #[test]
    fn whites_fade_in_their_own_white() {
        let warm = Cell::White {
            kelvin: 2700.0,
            level: 0.2,
        };
        let cool = Cell::White {
            kelvin: 4700.0,
            level: 0.6,
        };
        let t = Transition::Fade(4.0);
        assert_eq!(
            t.blend(warm, cool, 1.0, 0.0),
            Cell::White {
                kelvin: 3200.0,
                level: 0.3
            }
        );
        assert_eq!(
            t.blend(Cell::Back, cool, 2.0, 0.0),
            Cell::White {
                kelvin: 4700.0,
                level: 0.3
            }
        );
        assert_eq!(
            t.blend(warm, Cell::Glow(Glow::DARK), 2.0, 0.0),
            Cell::White {
                kelvin: 2700.0,
                level: 0.1
            }
        );
        assert_eq!(
            t.blend(warm, red(), 2.0, 0.0),
            Cell::Glow(Glow::kelvin(2700.0).times(0.2).toward(Glow::hue(0.0), 0.5))
        );
        assert_eq!(
            Transition::Black(2.0).blend(warm, cool, 0.5, 0.0),
            Cell::White {
                kelvin: 2700.0,
                level: 0.1
            }
        );
    }

    /// **A sweep crosses the floor**: the west has changed before the east
    /// begins to, and both have by its end.
    #[test]
    fn a_sweep_crosses_the_floor() {
        let t = Transition::Sweep(8.0);
        assert_eq!(Transition::parse("sweep"), Ok(t));
        let at = |into, east| t.blend(red(), blue(), into, east);
        assert_eq!((at(0.0, 0.0), at(0.0, 1.0)), (red(), red()));
        assert_eq!((at(4.0, 0.0), at(4.0, 1.0)), (blue(), red()));
        assert_eq!((at(8.0, 0.0), at(8.0, 1.0)), (blue(), blue()));
        assert_eq!(
            serde_json::to_string(&t).unwrap(),
            r#"{"kind":"sweep","beats":8.0}"#
        );
    }

    /// **A hit is a white sixteenth, keyed, then the new look; a cut is the
    /// new look at once.**
    #[test]
    fn a_hit_flashes_and_a_cut_cuts() {
        let h = Transition::Hit;
        assert_eq!(h.blend(red(), blue(), 0.0, 0.0), Cell::Glow(Glow::WHITE));
        assert!(h.key(0.0) && !h.key(0.25));
        assert_eq!(h.blend(red(), blue(), 0.25, 0.0), blue());
        assert_eq!(Transition::Cut.blend(red(), blue(), 0.0, 0.0), blue());
        assert!(!Transition::Fade(1.0).key(0.0));
    }

    /// **A transition travels as its JSON.**
    #[test]
    fn a_transition_is_its_json() {
        assert_eq!(
            serde_json::to_string(&Transition::Fade(2.0)).unwrap(),
            r#"{"kind":"fade","beats":2.0}"#
        );
        assert_eq!(
            serde_json::to_string(&Transition::Hit).unwrap(),
            r#"{"kind":"hit"}"#
        );
        let back: Transition = serde_json::from_str(r#"{"kind":"black","beats":1.0}"#).unwrap();
        assert_eq!(back, Transition::Black(1.0));
    }
}
