//! The show as data (`docs/house_lights.md` §2, §6.9): the house's timeline
//! of scripts — each as its score, from an instant, once or repeating, handed
//! to by its transition — which the world keeps and the owning agent draws
//! ([`super::conductor`]). Where an ask begins is worked out here, when it is
//! made, so the timeline alone says what the room does at any instant: none of
//! it is state a player keeps.
//!
//! Times are milliseconds on the Unix clock, the clock a DJ feed's instants
//! are on.

use serde::{Deserialize, Serialize};

use super::arrange::Planned;
use super::conductor::When;
use super::light::Light;
use super::overlay::{
    place, prune_overlays, prune_trims, set_trim, showing, stale, trim_at, Overlay, Trim,
};
use super::render::{steps, STEP};
use super::rise::Rise;
use super::score::parse;
use super::transition::Transition;

/// A script on the timeline: its score, and what drawing it on the room gave
/// — its tempo and how long it plays once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Piece {
    pub name: String,
    pub score: String,
    pub tempo: f64,
    pub len_ms: f64,
}

impl Piece {
    /// `score`, called `name`, checked by drawing it on `lights`: refused when
    /// it is no score, names a track the room does not have, or draws nothing.
    pub fn of(name: &str, score: &str, lights: &[Light]) -> Result<Piece, String> {
        let parsed = parse(score).map_err(|e| format!("{name}: {e}"))?;
        let drawn = steps(&parsed, lights).map_err(|e| format!("{name}: {e}"))?;
        if drawn.is_empty() {
            return Err(format!("`{name}` draws nothing"));
        }
        Ok(Piece {
            name: name.to_string(),
            score: score.to_string(),
            tempo: parsed.tempo,
            len_ms: drawn.len() as f64 * STEP * 60_000.0 / parsed.tempo,
        })
    }

    pub fn ms_a_beat(&self) -> f64 {
        60_000.0 / self.tempo
    }
}

/// One cue: a piece from `start`, or — with no piece — the room handed back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cue {
    pub piece: Option<Piece>,
    pub start: f64,
    pub repeat: bool,
    pub transition: Transition,
    /// Whether a light set by hand while it plays is left as it was set,
    /// though the cue moves on.
    #[serde(default)]
    pub yields: bool,
}

impl Cue {
    /// When it stops playing of itself; `None` while it plays on.
    pub fn end(&self) -> Option<f64> {
        match (&self.piece, self.repeat) {
            (Some(p), false) => Some(self.start + p.len_ms),
            _ => None,
        }
    }

    /// The beat its transition is counted in: its own tempo, the one before's
    /// for a stop, 120 BPM with neither.
    pub fn ms_a_beat(&self, before: Option<&Cue>) -> f64 {
        self.piece
            .as_ref()
            .or(before.and_then(|b| b.piece.as_ref()))
            .map_or(500.0, Piece::ms_a_beat)
    }
}

/// The timeline: every cue the room can still see, in the order they begin,
/// and what rides on them — the overlays and the trim ([`super::overlay`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Timeline {
    cues: Vec<Cue>,
    #[serde(default)]
    overlays: Vec<Overlay>,
    #[serde(default)]
    trims: Vec<Trim>,
    /// The room coming back from midnight's dark, while it does.
    #[serde(default)]
    rise: Option<Rise>,
}

impl Timeline {
    pub fn cues(&self) -> &[Cue] {
        &self.cues
    }

    pub fn overlays(&self) -> &[Overlay] {
        &self.overlays
    }

    pub fn trims(&self) -> &[Trim] {
        &self.trims
    }

    pub fn rise(&self) -> Option<Rise> {
        self.rise
    }

    /// Put the room out at `at`, made at `now`, and bring it back over `over`
    /// ms; an instant gone is now.
    pub fn go_dark(&mut self, now: f64, at: f64, over: f64) {
        self.rise = Some(Rise {
            start: at.max(now),
            over: over.max(1.0),
        });
    }

    /// Put `piece` — or, with none, nothing — in `slot` from `at`, made at
    /// `now`: the slot's overlay from then on, over whatever cue plays. An
    /// instant gone is now.
    pub fn overlay(
        &mut self,
        now: f64,
        at: f64,
        slot: &str,
        piece: Option<Piece>,
        repeat: bool,
    ) -> f64 {
        let start = at.max(now);
        place(
            &mut self.overlays,
            Overlay {
                slot: slot.to_string(),
                piece,
                start,
                repeat,
            },
        );
        start
    }

    /// Put the filter's `level` and `white` on the room from `at`, made at
    /// `now`; an instant gone is now.
    pub fn trim(&mut self, now: f64, at: f64, level: f64, white: f64) -> f64 {
        let start = at.max(now);
        set_trim(
            &mut self.trims,
            Trim {
                start,
                level: level.clamp(0.0, 1.0),
                white: white.clamp(0.0, 1.0),
            },
        );
        start
    }

    /// Whether [`Self::prune`] at `t` would forget anything.
    pub fn stale(&self, t: f64) -> bool {
        self.current(t).is_some_and(|i| i >= 2) || stale(&self.overlays, &self.trims, t)
    }

    /// Take `ask`, made at `now`, drawn on `lights`: when it begins, or why it
    /// was refused — a refused ask changes nothing.
    pub fn ask(&mut self, now: f64, ask: &Planned, lights: &[Light]) -> Result<f64, String> {
        let start = match ask.when {
            When::Now | When::Interrupt => now,
            When::Queue => self.queue_at(now),
            When::At { ms } => ms.max(now),
        };
        let mut next = self.clone();
        if ask.when == When::Interrupt {
            next.clear_from(now);
        }
        next.put(start, ask, lights)?;
        *self = next;
        Ok(start)
    }

    /// Put `ask`'s script on from `start`, gone or to come, whenever it asks
    /// for: one begun already is where it would be by now.
    pub fn put(&mut self, start: f64, ask: &Planned, lights: &[Light]) -> Result<(), String> {
        let piece = Piece::of(&ask.name, &ask.score, lights)?;
        self.insert(Cue {
            piece: Some(piece),
            start,
            repeat: ask.repeat,
            transition: ask.transition,
            yields: false,
        });
        Ok(())
    }

    /// The cue playing at `t` leaves a light set by hand as it was set.
    pub fn yield_to_hands(&mut self, t: f64) {
        if let Some(i) = self.current(t) {
            self.cues[i].yields = true;
        }
    }

    /// Whether the cue playing at `t` leaves a light set by hand as it was.
    pub fn yields(&self, t: f64) -> bool {
        self.current(t).is_some_and(|i| self.cues[i].yields)
    }

    /// Whether the cue playing at `t` is still being handed to.
    pub fn handing_over(&self, t: f64) -> bool {
        self.current(t).is_some_and(|i| {
            let cue = &self.cues[i];
            let before = i.checked_sub(1).map(|b| &self.cues[b]);
            (t - cue.start) / cue.ms_a_beat(before) < cue.transition.beats()
        })
    }

    /// Take the cue playing at `t` off.
    pub fn let_go(&mut self, t: f64) {
        if let Some(i) = self.current(t) {
            self.cues.remove(i);
        }
    }

    /// Hand the room back at `now`, by `transition`; everything after is let
    /// go, and the overlays and the trim with it.
    pub fn stop(&mut self, now: f64, transition: Transition) {
        self.clear_from(now);
        self.clear_hands(now);
        self.insert(Cue {
            piece: None,
            start: now,
            repeat: false,
            transition,
            yields: false,
        });
    }

    /// Let go at `now` of all that rides on the cues: the overlays, the trim
    /// and a rise out of the dark. They show over whatever cue plays, so a
    /// room handed to a look keeps the show's colours until they are.
    pub fn clear_hands(&mut self, now: f64) {
        let slots: Vec<String> = showing(&self.overlays, now)
            .into_iter()
            .map(|o| o.slot.clone())
            .collect();
        self.overlays.retain(|o| o.start < now);
        for slot in slots {
            self.overlay(now, now, &slot, None, false);
        }
        self.trims.retain(|t| t.start < now);
        if !trim_at(&self.trims, now).is_none() {
            self.trim(now, now, 1.0, 0.0);
        }
        self.rise = None;
    }

    /// Whether anything of a show's rides on the cues at `now`, or is to:
    /// what [`Self::clear_hands`] would let go.
    pub fn ridden(&self, now: f64) -> bool {
        !showing(&self.overlays, now).is_empty()
            || self
                .overlays
                .iter()
                .any(|o| o.start > now && o.piece.is_some())
            || !trim_at(&self.trims, now).is_none()
            || self.trims.iter().any(|t| t.start > now && !t.is_none())
            || self.rise.is_some()
    }

    /// Let go every cue that begins at or after `ms`.
    pub fn clear_from(&mut self, ms: f64) {
        self.cues.retain(|c| c.start < ms);
    }

    /// Where a queued script begins: when the last one ends, or, the last
    /// repeating, at its first bar boundary after `now`.
    fn queue_at(&self, now: f64) -> f64 {
        let Some(last) = self.cues.last() else {
            return now;
        };
        match (&last.piece, last.end()) {
            (None, _) => now,
            (Some(_), Some(end)) => end.max(now),
            (Some(p), None) => {
                let bar = 4.0 * p.ms_a_beat();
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
    pub fn current(&self, t: f64) -> Option<usize> {
        self.cues.partition_point(|c| c.start <= t).checked_sub(1)
    }

    /// Whether the room is handed back at `t` with nothing to follow: a stop
    /// whose transition has run, the last script played out, or nothing ever
    /// asked.
    pub fn done(&self, t: f64) -> bool {
        let Some(i) = self.current(t) else {
            return self.cues.is_empty();
        };
        if i + 1 < self.cues.len() {
            return false;
        }
        let cue = &self.cues[i];
        let before = i.checked_sub(1).map(|b| &self.cues[b]);
        match (&cue.piece, cue.end()) {
            (None, _) => (t - cue.start) / cue.ms_a_beat(before) >= cue.transition.beats(),
            (Some(_), Some(end)) => t >= end,
            (Some(_), None) => false,
        }
    }

    /// Forget what can no longer be seen at or after `t`: every cue before
    /// the one the playing one hands over from.
    pub fn prune(&mut self, t: f64) {
        if let Some(i) = self.current(t) {
            self.cues.drain(..i.saturating_sub(1));
        }
        prune_overlays(&mut self.overlays, t);
        prune_trims(&mut self.trims, t);
        self.rise = self.rise.filter(|r| !r.done(t));
    }

    /// The script playing at `t`, by name; `None` before the first and once
    /// the room is handed back.
    pub fn playing(&self, t: f64) -> Option<&str> {
        let cue = &self.cues[self.current(t)?];
        match cue.end() {
            Some(e) if t >= e => None,
            _ => cue.piece.as_ref().map(|p| p.name.as_str()),
        }
    }

    /// The scripts waiting to begin after `t`, by name, with their start.
    pub fn queued(&self, t: f64) -> Vec<(String, f64)> {
        self.cues
            .iter()
            .filter(|c| c.start > t)
            .map(|c| {
                let name = c.piece.as_ref().map_or("the room handed back", |p| &p.name);
                (name.to_string(), c.start)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// An ask of `text` at 120 BPM — a beat 500 ms — called `name`.
    fn ask(name: &str, text: &str, when: When, repeat: bool) -> Planned {
        Planned {
            name: name.into(),
            score: format!("tempo 120\n{text}"),
            when,
            repeat,
            transition: Transition::Cut,
        }
    }

    fn red(when: When, repeat: bool) -> Planned {
        ask("red", "1 bar: wash #ff0000", when, repeat)
    }

    fn blue(when: When, repeat: bool) -> Planned {
        ask("blue", "1 bar: wash #0000ff", when, repeat)
    }

    /// **What rides on the cues is let go whole**: a repeating overlay, the
    /// filter's trim and one yet to come leave nothing over the next cue.
    #[test]
    fn the_hands_are_let_go() {
        let mut t = Timeline::default();
        t.ask(0.0, &blue(When::Now, true), &square()).unwrap();
        let pink = Piece::of("pink", "tempo 120\n1 bar: wash #ff00bf", &square()).unwrap();
        t.overlay(0.0, 100.0, "blend", Some(pink.clone()), true);
        t.overlay(0.0, 9_000.0, "cue1", Some(pink), true);
        t.trim(0.0, 100.0, 0.4, 0.5);
        t.go_dark(0.0, 100.0, 60_000.0);
        assert!(t.ridden(1_000.0));
        t.clear_hands(1_000.0);
        assert!(!t.ridden(1_000.0));
        for at in [1_000.0, 10_000.0] {
            assert!(showing(t.overlays(), at).is_empty(), "{at}");
            assert!(trim_at(t.trims(), at).is_none(), "{at}");
        }
        assert_eq!(t.rise(), None);
        let mut plain = Timeline::default();
        plain.clear_hands(1_000.0);
        assert_eq!(plain, Timeline::default(), "nothing to let go");
    }

    /// **A cue yields to hands once it is told to, and the next does not**;
    /// it is handed to for its transition's beats.
    #[test]
    fn a_cue_yields_and_is_handed_to() {
        let mut t = Timeline::default();
        assert!(!t.yields(0.0) && !t.handing_over(0.0));
        let slow = Planned {
            transition: Transition::Fade(4.0),
            ..blue(When::Now, true)
        };
        t.ask(0.0, &slow, &square()).unwrap();
        assert!(!t.yields(0.0));
        t.yield_to_hands(0.0);
        assert!(t.yields(5_000.0));
        assert!(t.handing_over(1_999.0) && !t.handing_over(2_000.0));
        t.ask(6_000.0, &red(When::Now, true), &square()).unwrap();
        assert!(!t.yields(6_000.0) && !t.handing_over(6_000.0));
    }

    /// **A piece is its score, checked on the room, with its tempo and its
    /// length**; a score the room cannot play is refused whole.
    #[test]
    fn a_piece_is_its_score_checked_on_the_room() {
        let p = Piece::of("red", "tempo 120\n1 bar: wash red", &square()).unwrap();
        assert_eq!((p.tempo, p.len_ms), (120.0, 2_000.0));
        assert_eq!(
            Piece::of("x", "1 bar: sparkle", &square()).unwrap_err(),
            "x: line 1: `sparkle` is no layer: wash, beam, counter, tide, call, meet, orbit, half, wave, ripple, chase, alternate, twinkle, fill, breathe, spectrum, strobe, black, hit, handback or white"
        );
        assert!(Piece::of("x", "1 bar: wash red on the attic", &square())
            .unwrap_err()
            .starts_with("x: "));
    }

    /// **A script plays once and is done, or repeats until something follows
    /// it.**
    #[test]
    fn once_or_repeating() {
        let mut t = Timeline::default();
        assert!(t.done(0.0), "nothing asked");
        t.ask(0.0, &red(When::Now, false), &square()).unwrap();
        assert_eq!(t.playing(100.0), Some("red"));
        assert!(!t.done(1_999.0));
        assert!(t.done(2_000.0), "a bar at 120 is 2 s");
        assert_eq!(t.playing(2_000.0), None);
        let mut r = Timeline::default();
        r.ask(0.0, &red(When::Now, true), &square()).unwrap();
        assert!(!r.done(90_000.0));
    }

    /// **A queued script follows the one before**: when a once-only one ends,
    /// or at the next bar of a repeating one.
    #[test]
    fn a_queued_script_follows() {
        let mut t = Timeline::default();
        t.ask(0.0, &red(When::Now, false), &square()).unwrap();
        assert_eq!(
            t.ask(500.0, &blue(When::Queue, false), &square()),
            Ok(2_000.0)
        );
        let mut r = Timeline::default();
        r.ask(0.0, &red(When::Now, true), &square()).unwrap();
        assert_eq!(
            r.ask(4_500.0, &blue(When::Queue, true), &square()),
            Ok(6_000.0),
            "the bar after 4.5 s"
        );
        assert_eq!(r.queued(4_500.0), [("blue".to_string(), 6_000.0)]);
    }

    /// **`now` keeps the queue, `interrupt` lets it go, `at` waits for its
    /// instant — and an instant gone is now.**
    #[test]
    fn now_interrupt_and_at() {
        let mut t = Timeline::default();
        t.ask(0.0, &red(When::Now, true), &square()).unwrap();
        t.ask(0.0, &blue(When::At { ms: 10_000.0 }, true), &square())
            .unwrap();
        t.ask(1_000.0, &red(When::Now, true), &square()).unwrap();
        assert_eq!(
            t.playing(10_500.0),
            Some("blue"),
            "the scheduled one still comes"
        );
        t.ask(2_000.0, &red(When::Interrupt, true), &square())
            .unwrap();
        assert_eq!(t.playing(10_500.0), Some("red"), "nothing queued is left");
        assert_eq!(
            t.ask(5_000.0, &blue(When::At { ms: 1_000.0 }, true), &square()),
            Ok(5_000.0)
        );
    }

    /// **A refused ask changes nothing.**
    #[test]
    fn a_refused_ask_changes_nothing() {
        let mut t = Timeline::default();
        t.ask(0.0, &red(When::Now, true), &square()).unwrap();
        let before = t.clone();
        assert!(t
            .ask(
                1_000.0,
                &ask("bad", "1 bar: sparkle", When::Interrupt, true),
                &square()
            )
            .is_err());
        assert_eq!(t, before);
    }

    /// **A stop lets go what follows and is done once its transition has
    /// run**, counted in the beat of the script it hands back from.
    #[test]
    fn a_stop_is_done_when_its_transition_has_run() {
        let mut t = Timeline::default();
        t.ask(0.0, &red(When::Now, true), &square()).unwrap();
        t.ask(0.0, &blue(When::At { ms: 9_000.0 }, true), &square())
            .unwrap();
        t.stop(1_000.0, Transition::Fade(2.0));
        assert!(t.queued(1_000.0).is_empty(), "what was scheduled is let go");
        assert!(!t.done(1_999.0));
        assert!(t.done(2_000.0), "two beats at 120");
        assert_eq!(t.playing(2_000.0), None);
    }

    /// **What can no longer be seen is pruned**: the playing cue and the one
    /// it hands over from stay.
    #[test]
    fn pruning_keeps_what_is_seen() {
        let mut t = Timeline::default();
        for (i, s) in [0.0, 1_000.0, 2_000.0, 3_000.0].into_iter().enumerate() {
            let name = format!("s{i}");
            t.ask(
                s,
                &ask(&name, "1 bar: wash red", When::Now, true),
                &square(),
            )
            .unwrap();
        }
        t.ask(0.0, &blue(When::At { ms: 9_000.0 }, true), &square())
            .unwrap();
        t.prune(3_500.0);
        let names: Vec<&str> = t
            .cues()
            .iter()
            .map(|c| c.piece.as_ref().unwrap().name.as_str())
            .collect();
        assert_eq!(names, ["s2", "s3", "blue"]);
    }

    /// **The timeline is its JSON**: what the world keeps and the owner is
    /// sent.
    #[test]
    fn a_timeline_is_its_json() {
        let mut t = Timeline::default();
        t.ask(5.0, &red(When::Now, false), &square()).unwrap();
        t.stop(10.0, Transition::Fade(4.0));
        let json = serde_json::to_value(&t).unwrap();
        assert_eq!(json["cues"][0]["piece"]["name"], "red");
        assert_eq!(json["cues"][0]["start"], 5.0);
        assert_eq!(json["cues"][1]["piece"], serde_json::Value::Null);
        assert_eq!(json["cues"][1]["transition"]["kind"], "fade");
        assert_eq!(serde_json::from_value::<Timeline>(json).unwrap(), t);
    }
}
