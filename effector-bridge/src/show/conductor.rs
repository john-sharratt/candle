//! The conductor (`docs/house_lights.md` §6.9): a timeline
//! ([`super::timeline`]) drawn on the room, and what every light shows at any
//! instant on it, each hand-over blended by its transition. Pure: a timeline
//! and instants in, cells out; the host that sends them is `super::stage`.
//!
//! Times are milliseconds on the Unix clock, the timeline's.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::light::Light;
use super::overlay::{add, showing_by, trim_at, Overlay, Trim};
use super::render::{steps, Cell, Step, STEP};
use super::rise::Rise;
use super::score::{parse, Score};
use super::timeline::{Cue, Timeline};

/// When an ask begins.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "when", rename_all = "snake_case")]
pub enum When {
    /// At once, over what is playing; what is queued stays queued.
    Now,
    /// At once, and everything queued after it is let go.
    Interrupt,
    /// When the script before it ends — a repeating one at its next bar.
    Queue,
    /// At this instant, on the caller's clock.
    At { ms: f64 },
}

/// A script drawn on the room, ready to play.
#[derive(Debug, Clone, PartialEq)]
pub struct Script {
    pub name: String,
    pub tempo: f64,
    pub steps: Vec<Step>,
}

impl Script {
    /// `score` drawn on `lights`, called `name`.
    pub fn new(name: &str, score: &Score, lights: &[Light]) -> Result<Script, String> {
        let steps = steps(score, lights)?;
        if steps.is_empty() {
            return Err(format!("`{name}` draws nothing"));
        }
        Ok(Script {
            name: name.to_string(),
            tempo: score.tempo,
            steps,
        })
    }

    pub fn ms_a_beat(&self) -> f64 {
        60_000.0 / self.tempo
    }
}

/// The scores already drawn on a room, by their text, so a timeline sent
/// again draws only what is new in it.
#[derive(Debug, Default)]
pub struct Drawings {
    lights: Vec<Light>,
    by_score: HashMap<String, Arc<Script>>,
}

impl Drawings {
    fn get(&mut self, name: &str, score: &str, lights: &[Light]) -> Result<Arc<Script>, String> {
        if self.lights != lights {
            self.lights = lights.to_vec();
            self.by_score.clear();
        }
        if let Some(s) = self.by_score.get(score) {
            return Ok(Arc::clone(s));
        }
        let parsed = parse(score).map_err(|e| format!("{name}: {e}"))?;
        let s = Arc::new(Script::new(name, &parsed, lights).map_err(|e| format!("{name}: {e}"))?);
        self.by_score.insert(score.to_string(), Arc::clone(&s));
        Ok(s)
    }

    /// Forget every drawing `timeline` does not use.
    fn keep_only(&mut self, timeline: &Timeline) {
        self.by_score.retain(|score, _| {
            let in_cues = timeline
                .cues()
                .iter()
                .any(|c| c.piece.as_ref().is_some_and(|p| &p.score == score));
            let in_overlays = timeline
                .overlays()
                .iter()
                .any(|o| o.piece.as_ref().is_some_and(|p| &p.score == score));
            in_cues || in_overlays
        });
    }
}

/// An overlay drawn on the room.
#[derive(Debug, Clone)]
struct DrawnOverlay {
    overlay: Overlay,
    /// `None` for one that clears its slot.
    script: Option<Arc<Script>>,
}

impl DrawnOverlay {
    /// Its cells at `t`, and the step a keyed moment there belongs to;
    /// `None` when it shows nothing then.
    fn cells(&self, t: f64) -> Option<(Vec<Cell>, Option<usize>)> {
        let s = self.script.as_ref()?;
        if !self.overlay.shows(t) {
            return None;
        }
        let k = (((t - self.overlay.start).max(0.0) / s.ms_a_beat()) / STEP).floor() as usize;
        let step = &s.steps[k % s.steps.len()];
        Some((step.cells.clone(), step.key.then_some(k)))
    }
}

#[derive(Debug, Clone)]
struct Drawn {
    cue: Cue,
    /// `None` for the room handed back: a stop.
    script: Option<Arc<Script>>,
}

impl Drawn {
    /// Its cells at `t`, and the step a keyed moment there belongs to.
    fn cells(&self, t: f64, lights: usize) -> (Vec<Cell>, Option<usize>) {
        let Some(s) = &self.script else {
            return (vec![Cell::Back; lights], None);
        };
        if self.cue.end().is_some_and(|e| t >= e) {
            return (vec![Cell::Back; lights], None);
        }
        // A moment is marked by its step counted from the start, repeats and
        // all, so each time round is a moment of its own.
        let k = (((t - self.cue.start).max(0.0) / s.ms_a_beat()) / STEP).floor() as usize;
        let step = &s.steps[k % s.steps.len()];
        (step.cells.clone(), step.key.then_some(k))
    }
}

/// What the room shows at an instant.
#[derive(Debug, Clone, PartialEq)]
pub struct Shown {
    /// Every light's cell.
    pub cells: Vec<Cell>,
    /// A moment the room waits for, and which one — the same moment is the
    /// same mark however often it is asked, so it is sent once.
    pub key: Option<(u64, usize)>,
}

/// How far east each of `lights` hangs, from 0 for the westmost to 1; all 0
/// in a room with no width.
fn across(lights: &[Light]) -> Vec<f64> {
    let x = lights.iter().map(|l| l.at[0]);
    let (lo, hi) = (
        x.clone().fold(f64::MAX, f64::min),
        x.clone().fold(f64::MIN, f64::max),
    );
    let span = (hi - lo).max(f64::EPSILON);
    x.map(|x| (x - lo) / span).collect()
}

/// A timeline drawn on a room.
#[derive(Debug, Clone, Default)]
pub struct Conductor {
    /// How far east across the floor each light hangs, 0 to 1.
    east: Vec<f64>,
    cues: Vec<Drawn>,
    overlays: Vec<DrawnOverlay>,
    trims: Vec<Trim>,
    rise: Option<Rise>,
}

impl Conductor {
    /// `timeline` drawn on `lights`, reusing what `drawings` holds; refused
    /// whole when a score cannot be drawn on the room.
    pub fn draw(
        timeline: &Timeline,
        lights: &[Light],
        drawings: &mut Drawings,
    ) -> Result<Conductor, String> {
        let cues = timeline
            .cues()
            .iter()
            .map(|c| {
                let script = match &c.piece {
                    Some(p) => Some(drawings.get(&p.name, &p.score, lights)?),
                    None => None,
                };
                Ok(Drawn {
                    cue: c.clone(),
                    script,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let overlays = timeline
            .overlays()
            .iter()
            .map(|o| {
                let script = match &o.piece {
                    Some(p) => Some(drawings.get(&p.name, &p.score, lights)?),
                    None => None,
                };
                Ok(DrawnOverlay {
                    overlay: o.clone(),
                    script,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        drawings.keep_only(timeline);
        Ok(Conductor {
            east: across(lights),
            cues,
            overlays,
            trims: timeline.trims().to_vec(),
            rise: timeline.rise(),
        })
    }

    /// What the room shows at `t`; `None` before anything has played.
    pub fn frame(&self, t: f64) -> Option<Shown> {
        let i = self
            .cues
            .partition_point(|c| c.cue.start <= t)
            .checked_sub(1)?;
        let drawn = &self.cues[i];
        let before = i.checked_sub(1).map(|b| &self.cues[b]);
        let lights = self.east.len();
        let (new, step) = drawn.cells(t, lights);
        let old = match before {
            Some(b) => b.cells(t, lights).0,
            None => vec![Cell::Back; lights],
        };
        let into = (t - drawn.cue.start) / drawn.cue.ms_a_beat(before.map(|b| &b.cue));
        let mut cells: Vec<Cell> = old
            .into_iter()
            .zip(new)
            .zip(&self.east)
            .map(|((o, n), east)| drawn.cue.transition.blend(o, n, into, *east))
            .collect();
        let mark = drawn.cue.start.to_bits();
        let mut key = if drawn.cue.transition.key(into) {
            Some((mark, usize::MAX))
        } else {
            step.map(|k| (mark, k))
        };
        // What rides on the cue: shown only while a script plays, never over
        // a room handed back.
        if drawn.script.is_some() && drawn.cue.end().is_none_or(|e| t < e) {
            for d in showing_by(&self.overlays, t, |d| &d.overlay) {
                let Some((over, k)) = d.cells(t) else {
                    continue;
                };
                for (c, x) in cells.iter_mut().zip(over) {
                    *c = add(*c, x);
                }
                if key.is_none() {
                    key = k.map(|k| (d.overlay.start.to_bits(), k));
                }
            }
            let trim = trim_at(&self.trims, t);
            if !trim.is_none() {
                for c in &mut cells {
                    *c = trim.apply_cell(*c);
                }
            }
            if let Some(rise) = self.rise {
                for c in &mut cells {
                    *c = rise.apply(*c, t);
                }
            }
        }
        Some(Shown { cells, key })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::arrange::Planned;
    use crate::show::colour::Glow;
    use crate::show::light::tests::square;
    use crate::show::timeline::Piece;
    use crate::show::transition::Transition;

    const RED: Cell = Cell::Glow(Glow([1.0, 0.0, 0.0]));
    const BLUE: Cell = Cell::Glow(Glow([0.0, 0.0, 1.0]));

    /// An ask of `text` at 120 BPM — a beat 500 ms, a sixteenth 125 ms.
    fn ask(name: &str, text: &str, when: When, transition: Transition) -> Planned {
        Planned {
            name: name.into(),
            score: format!("tempo 120\n{text}"),
            when,
            repeat: true,
            transition,
        }
    }

    fn drawn(t: &Timeline) -> Conductor {
        Conductor::draw(t, &square(), &mut Drawings::default()).unwrap()
    }

    fn at(c: &Conductor, t: f64) -> Cell {
        c.frame(t).unwrap().cells[0]
    }

    /// **A once-only script hands the room back when it ends**, and nothing
    /// is shown before the first.
    #[test]
    fn a_script_then_the_room_handed_back() {
        let mut t = Timeline::default();
        assert!(drawn(&t).frame(0.0).is_none());
        let once = Planned {
            repeat: false,
            ..ask("red", "1 bar: wash #ff0000", When::Now, Transition::Cut)
        };
        t.ask(0.0, &once, &square()).unwrap();
        let c = drawn(&t);
        assert_eq!(at(&c, 100.0), RED);
        assert_eq!(at(&c, 2_000.0), Cell::Back, "a bar at 120 is 2 s");
    }

    /// **The hand-over is the transition's**: a fade blends over its beats,
    /// a hit flashes white once — keyed once, however often it is asked.
    #[test]
    fn the_hand_over_is_the_transitions() {
        let mut t = Timeline::default();
        let sq = square();
        t.ask(
            0.0,
            &ask("red", "1 bar: wash #ff0000", When::Now, Transition::Cut),
            &sq,
        )
        .unwrap();
        t.ask(
            1_000.0,
            &ask(
                "blue",
                "1 bar: wash #0000ff",
                When::Now,
                Transition::Fade(2.0),
            ),
            &sq,
        )
        .unwrap();
        t.ask(
            3_000.0,
            &ask("red", "1 bar: wash #ff0000", When::Now, Transition::Hit),
            &sq,
        )
        .unwrap();
        let c = drawn(&t);
        assert_eq!(at(&c, 1_000.0), RED);
        assert_eq!(at(&c, 1_500.0), Cell::Glow(Glow([0.5, 0.0, 0.5])));
        assert_eq!(at(&c, 2_000.0), BLUE);
        let flash = c.frame(3_010.0).unwrap();
        assert_eq!(flash.cells[0], Cell::Glow(Glow::WHITE));
        assert_eq!(
            flash.key,
            c.frame(3_100.0).unwrap().key,
            "one moment, one mark"
        );
        assert!(flash.key.is_some());
        assert_eq!(at(&c, 3_200.0), RED);
        assert!(c.frame(3_200.0).unwrap().key.is_none());
    }

    /// **At midnight's stroke the room is dark whatever plays**, and it comes
    /// back to the script; a stop ends it.
    #[test]
    fn the_room_goes_dark_and_comes_back() {
        let mut t = Timeline::default();
        let red = ask(
            "red",
            "1 bar: wash red",
            When::At { ms: 0.0 },
            Transition::Cut,
        );
        t.ask(
            0.0,
            &Planned {
                repeat: true,
                ..red
            },
            &square(),
        )
        .unwrap();
        t.go_dark(0.0, 1_000.0, 900_000.0);
        let c = Conductor::draw(&t, &square(), &mut Drawings::default()).unwrap();
        let at = |ms| c.frame(ms).unwrap().cells[0];
        assert_eq!(at(900.0), RED);
        assert_eq!(at(1_000.0), Cell::Glow(Glow::DARK));
        assert_eq!(at(226_000.0), RED.times(0.125));
        assert_eq!(at(901_000.0), RED);
        t.stop(2_000.0, Transition::Cut);
        assert_eq!(t.rise(), None);
    }

    /// **An overlay rides on the playing script and the trim on both; with
    /// the script run out the room is handed back, overlay and all.**
    #[test]
    fn overlays_ride_only_on_a_script() {
        let sq = square();
        let mut t = Timeline::default();
        let once = Planned {
            repeat: false,
            ..ask("red", "1 bar: wash #800000", When::Now, Transition::Cut)
        };
        t.ask(0.0, &once, &sq).unwrap();
        let blue = Piece::of("blue", "tempo 120\n1 bar: wash #000080", &sq).unwrap();
        t.overlay(0.0, 500.0, "blend", Some(blue), true);
        t.trim(0.0, 1_000.0, 0.5, 0.0);
        let c = drawn(&t);
        let half = 128.0 / 255.0;
        assert_eq!(at(&c, 100.0), Cell::Glow(Glow([half, 0.0, 0.0])));
        assert_eq!(at(&c, 600.0), Cell::Glow(Glow([half, 0.0, half])));
        assert_eq!(
            at(&c, 1_100.0),
            Cell::Glow(Glow([half / 2.0, 0.0, half / 2.0]))
        );
        assert_eq!(at(&c, 2_000.0), Cell::Back, "the script ran out");
    }

    /// **A stop fades the room back over its beats.**
    #[test]
    fn a_stop_fades_the_room_back() {
        let mut t = Timeline::default();
        t.ask(
            0.0,
            &ask("red", "1 bar: wash #ff0000", When::Now, Transition::Cut),
            &square(),
        )
        .unwrap();
        t.stop(1_000.0, Transition::Fade(2.0));
        let c = drawn(&t);
        assert_eq!(at(&c, 1_500.0), Cell::Glow(Glow([0.5, 0.0, 0.0])));
        assert_eq!(at(&c, 2_000.0), Cell::Back);
    }

    /// **A script's own keyed moment — a hit inside it — is marked by its
    /// step**, each beat's a moment of its own.
    #[test]
    fn keyed_steps() {
        let mut t = Timeline::default();
        t.ask(
            0.0,
            &ask(
                "drop",
                "1/4 beat: hit\n3/4 beat: wash #ff0000",
                When::Now,
                Transition::Cut,
            ),
            &square(),
        )
        .unwrap();
        let c = drawn(&t);
        assert_eq!(c.frame(10.0).unwrap().key, Some((0f64.to_bits(), 0)));
        assert_eq!(c.frame(110.0).unwrap().key, Some((0f64.to_bits(), 0)));
        assert_eq!(c.frame(510.0).unwrap().key, Some((0f64.to_bits(), 4)));
    }

    /// **A timeline drawn again draws only its new scores**, and forgets the
    /// ones it no longer has.
    #[test]
    fn drawings_are_reused() {
        let sq = square();
        let mut d = Drawings::default();
        let mut t = Timeline::default();
        t.ask(
            0.0,
            &ask("red", "1 bar: wash #ff0000", When::Now, Transition::Cut),
            &sq,
        )
        .unwrap();
        Conductor::draw(&t, &sq, &mut d).unwrap();
        let first = Arc::clone(d.by_score.values().next().unwrap());
        t.ask(
            1_000.0,
            &ask("blue", "1 bar: wash #0000ff", When::Now, Transition::Cut),
            &sq,
        )
        .unwrap();
        Conductor::draw(&t, &sq, &mut d).unwrap();
        assert_eq!(d.by_score.len(), 2);
        assert!(
            d.by_score.values().any(|s| Arc::ptr_eq(s, &first)),
            "red reused"
        );
        t.prune(5_000.0);
        t.ask(
            5_000.0,
            &ask(
                "blue",
                "1 bar: wash #0000ff",
                When::Interrupt,
                Transition::Cut,
            ),
            &sq,
        )
        .unwrap();
        t.prune(6_000.0);
        Conductor::draw(&t, &sq, &mut d).unwrap();
        assert_eq!(d.by_score.len(), 1, "red forgotten");
    }
}
