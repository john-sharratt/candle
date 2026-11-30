//! The conductor (`docs/house_lights.md` §6.9): the house's timeline of
//! scripts — one playing, others queued or scheduled behind it — and what
//! every light shows at any instant on it, each hand-over blended by its
//! transition. Pure: asks and instants in, cells out; the host that sends
//! them is `super::stage`.
//!
//! Times are milliseconds on one clock the caller chooses (the host uses
//! Unix time, so a DJ feed's instants are times on it).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::light::Light;
use super::render::{steps, Cell, Step, STEP};
use super::score::Score;
use super::transition::Transition;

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

    /// How long it plays once, in milliseconds.
    pub fn len_ms(&self) -> f64 {
        self.steps.len() as f64 * STEP * self.ms_a_beat()
    }
}

#[derive(Debug, Clone)]
struct Cue {
    /// `None` for the room handed back: a stop.
    script: Option<Arc<Script>>,
    start: f64,
    repeat: bool,
    transition: Transition,
}

impl Cue {
    /// When it stops playing of itself; `None` while it plays on.
    fn end(&self) -> Option<f64> {
        match (&self.script, self.repeat) {
            (Some(s), false) => Some(self.start + s.len_ms()),
            _ => None,
        }
    }

    /// Its cells at `t`, and the step a keyed moment there belongs to.
    fn cells(&self, t: f64, lights: usize) -> (Vec<Cell>, Option<usize>) {
        let Some(s) = &self.script else {
            return (vec![Cell::Back; lights], None);
        };
        if self.end().is_some_and(|e| t >= e) {
            return (vec![Cell::Back; lights], None);
        }
        // A moment is marked by its step counted from the start, repeats and
        // all, so each time round is a moment of its own.
        let k = (((t - self.start).max(0.0) / s.ms_a_beat()) / STEP).floor() as usize;
        let step = &s.steps[k % s.steps.len()];
        (step.cells.clone(), step.key.then_some(k))
    }

    fn ms_a_beat(&self, before: Option<&Cue>) -> f64 {
        self.script
            .as_ref()
            .or(before.and_then(|b| b.script.as_ref()))
            .map_or(500.0, |s| s.ms_a_beat())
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
    /// The script playing, by name; `None` once the room is handed back.
    pub playing: Option<String>,
}

/// The timeline.
#[derive(Debug, Clone, Default)]
pub struct Conductor {
    lights: usize,
    cues: Vec<Cue>,
}

impl Conductor {
    /// A conductor for a room of `lights` lights.
    pub fn new(lights: usize) -> Conductor {
        Conductor {
            lights,
            cues: Vec::new(),
        }
    }

    /// Play `script` as `when` says, at `now`, once or `repeat`ing, handed
    /// over to by `transition`. When it begins.
    pub fn ask(
        &mut self,
        now: f64,
        script: Script,
        when: When,
        repeat: bool,
        transition: Transition,
    ) -> f64 {
        let start = match when {
            When::Now => now,
            When::Interrupt => {
                self.clear_from(now);
                now
            }
            When::Queue => self.queue_at(now),
            When::At { ms } => ms.max(now),
        };
        self.insert(Cue {
            script: Some(Arc::new(script)),
            start,
            repeat,
            transition,
        });
        start
    }

    /// Hand the room back at `now`, by `transition`; everything after is let
    /// go.
    pub fn stop(&mut self, now: f64, transition: Transition) {
        self.clear_from(now);
        self.insert(Cue {
            script: None,
            start: now,
            repeat: false,
            transition,
        });
    }

    /// Let go every script that begins at or after `ms`.
    pub fn clear_from(&mut self, ms: f64) {
        self.cues.retain(|c| c.start < ms);
    }

    /// Where a queued script begins: when the last one ends, or, the last
    /// repeating, at its first bar boundary after `now`.
    fn queue_at(&self, now: f64) -> f64 {
        let Some(last) = self.cues.last() else {
            return now;
        };
        match (&last.script, last.end()) {
            (None, _) => now,
            (Some(_), Some(end)) => end.max(now),
            (Some(s), None) => {
                let bar = 4.0 * s.ms_a_beat();
                let from = now.max(last.start);
                let n = ((from - last.start) / bar).floor() + 1.0;
                last.start + n * bar
            }
        }
    }

    fn insert(&mut self, cue: Cue) {
        // After every cue that begins no later: of two at one instant, the
        // newer plays.
        let at = self.cues.partition_point(|c| c.start <= cue.start);
        self.cues.insert(at, cue);
    }

    /// The cue playing at `t`, by index.
    fn current(&self, t: f64) -> Option<usize> {
        self.cues.partition_point(|c| c.start <= t).checked_sub(1)
    }

    /// What the room shows at `t`; `None` before anything has played.
    pub fn frame(&self, t: f64) -> Option<Shown> {
        let i = self.current(t)?;
        let cue = &self.cues[i];
        let before = i.checked_sub(1).map(|b| &self.cues[b]);
        let (new, step) = cue.cells(t, self.lights);
        let old = match before {
            Some(b) => b.cells(t, self.lights).0,
            None => vec![Cell::Back; self.lights],
        };
        let into = (t - cue.start) / cue.ms_a_beat(before);
        let cells = old
            .into_iter()
            .zip(new)
            .map(|(o, n)| cue.transition.blend(o, n, into))
            .collect();
        let mark = cue.start.to_bits();
        let key = if cue.transition.key(into) {
            Some((mark, usize::MAX))
        } else {
            step.map(|k| (mark, k))
        };
        let playing = match cue.end() {
            Some(e) if t >= e => None,
            _ => cue.script.as_ref().map(|s| s.name.clone()),
        };
        Some(Shown {
            cells,
            key,
            playing,
        })
    }

    /// Whether the room is handed back at `t` with nothing to follow: a
    /// stop whose transition has run, or the last script played out.
    pub fn done(&self, t: f64) -> bool {
        let Some(i) = self.current(t) else {
            return self.cues.is_empty();
        };
        if i + 1 < self.cues.len() {
            return false;
        }
        let cue = &self.cues[i];
        let before = i.checked_sub(1).map(|b| &self.cues[b]);
        match (&cue.script, cue.end()) {
            (None, _) => (t - cue.start) / cue.ms_a_beat(before) >= cue.transition.beats(),
            (Some(_), Some(end)) => t >= end,
            (Some(_), None) => false,
        }
    }

    /// Forget what can no longer be seen at or after `t`: every cue before
    /// the one the playing one hands over from.
    pub fn prune(&mut self, t: f64) {
        if let Some(i) = self.current(t) {
            let keep_from = i.saturating_sub(1);
            self.cues.drain(..keep_from);
        }
    }

    /// The scripts waiting to begin after `t`, by name, with their start.
    pub fn queued(&self, t: f64) -> Vec<(String, f64)> {
        self.cues
            .iter()
            .filter(|c| c.start > t)
            .map(|c| {
                let name = c
                    .script
                    .as_ref()
                    .map_or("the room handed back", |s| &s.name);
                (name.to_string(), c.start)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::colour::Glow;
    use crate::show::light::tests::square;
    use crate::show::score::parse;

    /// A script of `text` on the square room, at 120 BPM: a beat is 500 ms,
    /// a sixteenth 125 ms.
    fn script(name: &str, text: &str) -> Script {
        Script::new(
            name,
            &parse(&format!("tempo 120\n{text}")).unwrap(),
            &square(),
        )
        .unwrap()
    }

    fn red() -> Script {
        script("red", "1 bar: wash #ff0000")
    }

    fn blue() -> Script {
        script("blue", "1 bar: wash #0000ff")
    }

    fn at(c: &Conductor, t: f64) -> Cell {
        c.frame(t).unwrap().cells[0]
    }

    const RED: Cell = Cell::Glow(Glow([1.0, 0.0, 0.0]));
    const BLUE: Cell = Cell::Glow(Glow([0.0, 0.0, 1.0]));

    /// **A script plays once and hands the room back, or repeats until
    /// something follows it.**
    #[test]
    fn once_or_repeating() {
        let mut c = Conductor::new(4);
        assert!(c.frame(0.0).is_none() && c.done(0.0), "nothing yet");
        c.ask(0.0, red(), When::Now, false, Transition::Cut);
        assert_eq!(at(&c, 100.0), RED);
        assert!(!c.done(1_999.0));
        assert_eq!(at(&c, 2_000.0), Cell::Back, "a bar at 120 is 2 s");
        assert!(c.done(2_000.0));
        assert_eq!(c.frame(2_000.0).unwrap().playing, None);
        let mut r = Conductor::new(4);
        r.ask(0.0, red(), When::Now, true, Transition::Cut);
        assert_eq!(at(&r, 9_000.0), RED, "round and round");
        assert!(!r.done(9_000.0));
    }

    /// **A queued script follows the one before**: when a once-only script
    /// ends, or at the next bar of a repeating one.
    #[test]
    fn a_queued_script_follows() {
        let mut c = Conductor::new(4);
        c.ask(0.0, red(), When::Now, false, Transition::Cut);
        assert_eq!(
            c.ask(500.0, blue(), When::Queue, false, Transition::Cut),
            2_000.0
        );
        assert_eq!(at(&c, 1_900.0), RED);
        assert_eq!(at(&c, 2_100.0), BLUE);
        let mut r = Conductor::new(4);
        r.ask(0.0, red(), When::Now, true, Transition::Cut);
        assert_eq!(
            r.ask(4_500.0, blue(), When::Queue, true, Transition::Cut),
            6_000.0,
            "the bar after 4.5 s"
        );
        assert_eq!(r.queued(4_500.0), [("blue".to_string(), 6_000.0)]);
    }

    /// **`now` plays over what plays and keeps the queue; `interrupt` lets
    /// the queue go; `at` waits for its instant.**
    #[test]
    fn now_interrupt_and_at() {
        let mut c = Conductor::new(4);
        c.ask(0.0, red(), When::Now, true, Transition::Cut);
        c.ask(
            0.0,
            blue(),
            When::At { ms: 10_000.0 },
            true,
            Transition::Cut,
        );
        c.ask(
            1_000.0,
            script("green", "1 bar: wash #00ff00"),
            When::Now,
            true,
            Transition::Cut,
        );
        assert_eq!(at(&c, 1_500.0), Cell::Glow(Glow([0.0, 1.0, 0.0])));
        assert_eq!(at(&c, 10_500.0), BLUE, "the scheduled one still comes");
        c.ask(2_000.0, red(), When::Interrupt, true, Transition::Cut);
        assert_eq!(at(&c, 10_500.0), RED, "interrupted: nothing queued is left");
        assert_eq!(
            c.ask(
                5_000.0,
                blue(),
                When::At { ms: 1_000.0 },
                true,
                Transition::Cut
            ),
            5_000.0,
            "an instant gone is now"
        );
    }

    /// **The hand-over is the transition's**: a fade blends over its beats,
    /// a hit flashes white once — keyed once, however often it is asked.
    #[test]
    fn the_hand_over_is_the_transitions() {
        let mut c = Conductor::new(4);
        c.ask(0.0, red(), When::Now, true, Transition::Cut);
        c.ask(1_000.0, blue(), When::Now, true, Transition::Fade(2.0));
        assert_eq!(at(&c, 1_000.0), RED);
        assert_eq!(at(&c, 1_500.0), Cell::Glow(Glow([0.5, 0.0, 0.5])));
        assert_eq!(at(&c, 2_000.0), BLUE);
        c.ask(3_000.0, red(), When::Now, true, Transition::Hit);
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

    /// **A stop hands the room back by its transition, and then the
    /// conductor is done.**
    #[test]
    fn a_stop_hands_the_room_back() {
        let mut c = Conductor::new(4);
        c.ask(0.0, red(), When::Now, true, Transition::Cut);
        c.ask(0.0, blue(), When::At { ms: 9_000.0 }, true, Transition::Cut);
        c.stop(1_000.0, Transition::Fade(2.0));
        assert_eq!(at(&c, 1_500.0), Cell::Glow(Glow([0.5, 0.0, 0.0])));
        assert!(!c.done(1_500.0));
        assert_eq!(at(&c, 2_000.0), Cell::Back);
        assert!(c.done(2_000.0));
        assert!(c.queued(2_000.0).is_empty(), "what was scheduled is let go");
        assert_eq!(c.frame(2_000.0).unwrap().playing, None);
    }

    /// **A script's own keyed moment — a hit inside it — is marked by its
    /// step**, and what is out of sight is forgotten.
    #[test]
    fn keyed_steps_and_pruning() {
        let mut c = Conductor::new(4);
        c.ask(
            0.0,
            script("drop", "1/4 beat: hit\n3/4 beat: wash #ff0000"),
            When::Now,
            true,
            Transition::Cut,
        );
        assert_eq!(c.frame(10.0).unwrap().key, Some((0f64.to_bits(), 0)));
        assert_eq!(
            c.frame(110.0).unwrap().key,
            Some((0f64.to_bits(), 0)),
            "the same moment"
        );
        assert_eq!(
            c.frame(510.0).unwrap().key,
            Some((0f64.to_bits(), 4)),
            "the next beat's hit is a moment of its own"
        );
        c.ask(1_000.0, red(), When::Now, true, Transition::Cut);
        c.ask(2_000.0, blue(), When::Now, true, Transition::Cut);
        c.prune(2_500.0);
        assert_eq!(at(&c, 2_500.0), BLUE);
        assert_eq!(c.cues.len(), 2, "the one it handed over from, and it");
    }
}
