//! Running one plan (§5.3) against the beat: each step when the playing
//! deck's beat reaches it, each ramp moved a little every tick, and nothing
//! moved unless ZenJ has the decks. Pure: beats and a snapshot in, sends out,
//! so a plan replays in a test against a recorded trace with no rekordbox.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use super::own::Own;
use super::ride::Ride;
use super::seek::Seek;
use super::told::line;
use crate::control::{Button, Knob};
use crate::deck::{Deck, Snapshot};
use crate::hands::{Hands, Holder};
use crate::plan::{Move, Plan};

/// What the conductor sends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Send {
    Set(Knob, f32),
    Press(Button),
}

/// The least change a ramp sends: one 7-bit step.
const STEP: f32 = 1.0 / 127.0;

#[derive(Debug, Clone, Copy)]
struct Ramp {
    knob: Knob,
    from: f32,
    to: f32,
    start: f64,
    beats: f64,
}

/// One plan, part way through.
#[derive(Debug)]
pub struct Runner {
    pub plan: Plan,
    /// Steps at or before this beat have run.
    ran_to: f64,
    ramps: Vec<Ramp>,
    /// The tempo rides under way.
    rides: Vec<Ride>,
    /// The decks being put at their own tempo.
    owns: Vec<Own>,
    /// The seeks under way.
    seeks: Vec<Seek>,
    /// The beat each deck was sought to: where it enters.
    entries: BTreeMap<u8, f64>,
    /// The start due next: its beat and its deck.
    start: Option<(f64, u8)>,
    /// What each knob was last sent.
    sent: BTreeMap<Knob, f32>,
    /// The playing deck's loop, once the plan has set one.
    round: Option<Round>,
    under: Under,
}

/// A loop on the deck a plan runs by, counted straight through: each time
/// round takes that deck's beat back, and the plan's goes on.
#[derive(Debug, Clone, Copy)]
struct Round {
    /// The loop's length, in beats.
    len: f64,
    /// The deck's beat as last read.
    last: f64,
    /// The beats it has gone back, in all.
    back: f64,
}

/// The next deck as the plan last saw it.
#[derive(Debug, Clone, Copy)]
enum Under {
    /// Not started, or started again and not seen to play yet.
    Waiting,
    Playing,
    /// Still, since then, having played.
    Still(Instant),
}

/// How long the next stands still before it has stopped: longer than a look
/// that missed it.
const FALLEN: Duration = Duration::from_millis(250);

/// The least a deck's beat goes back that is its loop come round, in beats:
/// under it, the reader's own unsteadiness.
const CAME_ROUND: f64 = 0.25;

impl Round {
    /// The plan's beat with the deck on `beat`, however late in the pass it
    /// is read: a loop goes back by its whole length.
    fn on(&mut self, beat: f64) -> f64 {
        let gone = self.last - beat;
        if gone > CAME_ROUND {
            self.back += (gone / self.len).ceil() * self.len;
        }
        self.last = beat;
        beat + self.back
    }
}

impl Runner {
    /// Arm `plan`; nothing before `now` (the playing deck's beat) runs.
    pub fn new(plan: Plan, now: f64) -> Runner {
        let start = plan.steps.iter().find_map(|s| match s.act {
            Move::Start { deck } if s.at > now => Some((s.at, deck)),
            _ => None,
        });
        Runner {
            plan,
            ran_to: now,
            ramps: Vec::new(),
            rides: Vec::new(),
            owns: Vec::new(),
            seeks: Vec::new(),
            entries: BTreeMap::new(),
            start,
            sent: BTreeMap::new(),
            round: None,
            under: Under::Waiting,
        }
    }

    /// `deck`'s EQ and filter put back at rest where this plan left them off
    /// it, for a plan let go of part way for another that `deck` plays under:
    /// the other sets only its next deck's.
    pub fn rest(&mut self, deck: u8, hands: &mut Hands) -> Vec<Send> {
        let off: Vec<Knob> = self
            .sent
            .iter()
            .filter(|(k, at)| {
                matches!(k, Knob::Eq(d, _) | Knob::Filter(d) if *d == deck) && **at != k.rest()
            })
            .map(|(k, _)| *k)
            .collect();
        let mut out = Vec::new();
        for k in off {
            self.set(k, k.rest(), hands, &mut out);
        }
        out
    }

    /// `knob` left where it is from now on, whatever this plan has for it.
    pub fn leave(&mut self, knob: Knob) {
        self.ramps.retain(|r| r.knob != knob);
        let moves = |m: &Move| match m {
            Move::Set { knob, .. } | Move::Ramp { knob, .. } => Some(*knob),
            _ => None,
        };
        self.plan.steps.retain(|s| moves(&s.act) != Some(knob));
    }

    /// `knob` turned to `at` by a hand while this plan goes on: a ramp under
    /// way on it goes from there to where it was going, in the time it had
    /// left.
    pub fn turned(&mut self, knob: Knob, at: f32) {
        self.sent.insert(knob, at);
        for r in self.ramps.iter_mut().filter(|r| r.knob == knob) {
            let end = r.start + r.beats;
            r.from = at;
            r.start = self.ran_to;
            r.beats = (end - self.ran_to).max(f64::EPSILON);
        }
    }

    /// The beat the plan runs by, as `snap` has it: its playing deck's, which
    /// rekordbox may make another's follower part way through a blend, counted
    /// straight through a loop the plan set on it; the plan's end once that
    /// deck has stopped under it with the next one playing, so what was left
    /// of the plan is done at once; and the deck on air's after its end.
    pub fn beat(&mut self, snap: &Snapshot) -> Option<f64> {
        let plays = |n| snap.deck(n).filter(|d| d.playing);
        if self.ran_to < self.plan.end {
            if let Some(d) = plays(self.plan.from_deck) {
                let beat = d.beat?;
                return Some(self.round.as_mut().map_or(beat, |r| r.on(beat)));
            }
            if plays(self.plan.to_deck).is_some() {
                return Some(self.plan.end);
            }
        }
        snap.on_air().and_then(|d| d.beat)
    }

    /// Whether the plan has moved nothing on the mixer yet at `beat`: a deck
    /// silent then is silent by no doing of the plan's.
    pub fn waiting(&self, beat: f64) -> bool {
        beat < self.plan.start - 16.0
    }

    /// Whether the playing deck is still to be heard whole at `beat`: the plan
    /// has begun to turn neither its fader nor its filter, and has not cut it.
    pub fn leads(&self, beat: f64) -> bool {
        let deck = self.plan.from_deck;
        let its = |k: &Knob| *k == Knob::Fader(deck) || *k == Knob::Filter(deck);
        let turns = |m: &Move| match m {
            Move::Ramp { knob, .. } => its(knob),
            Move::Set { knob, to } => *knob == Knob::Fader(deck) && *to <= 0.0,
            _ => false,
        };
        !self
            .plan
            .steps
            .iter()
            .any(|s| s.at <= beat && turns(&s.act))
    }

    /// The next, when it has played under this plan and has now stood still
    /// for [`FALLEN`] with the playing deck going on: nobody hears a song that
    /// is stopped, and the other is on its way out. Told once each time.
    pub fn fallen(&mut self, snap: &Snapshot, now: Instant) -> Option<u8> {
        let to = self.plan.to_deck;
        // Playing before the plan starts it, it is still being stopped from
        // whatever it was put to before.
        if self.start.is_some() || self.ran_to < self.plan.start {
            return None;
        }
        let plays = |n| snap.deck(n).is_some_and(|d| d.playing);
        if plays(to) {
            self.under = Under::Playing;
            return None;
        }
        if !plays(self.plan.from_deck) || self.ran_to >= self.plan.end {
            return None;
        }
        match self.under {
            Under::Playing => self.under = Under::Still(now),
            Under::Still(since) if now.duration_since(since) >= FALLEN => {
                self.under = Under::Waiting;
                return Some(to);
            }
            _ => {}
        }
        None
    }

    /// Whether every step has run, and every ramp, ride and seek arrived.
    pub fn done(&self) -> bool {
        self.ran_to >= self.plan.end
            && self.ramps.is_empty()
            && self.rides.is_empty()
            && self.owns.is_empty()
            && self.seeks.is_empty()
            && self.start.is_none()
    }

    /// Where `knob` is: where this plan last sent it, else where ZenJ last
    /// left it, else where the hardware sits, else — the playing deck's
    /// fader, which is heard — up, else at rest.
    fn value_of(&self, knob: Knob, hands: &Hands) -> f32 {
        self.sent
            .get(&knob)
            .copied()
            .or_else(|| hands.held(knob))
            .or_else(|| hands.physical(knob))
            .unwrap_or(if knob == Knob::Fader(self.plan.from_deck) {
                1.0
            } else {
                knob.rest()
            })
    }

    fn set(&mut self, knob: Knob, to: f32, hands: &mut Hands, out: &mut Vec<Send>) {
        if !hands.may_move() {
            return;
        }
        self.sent.insert(knob, to);
        hands.moved(knob, to);
        out.push(Send::Set(knob, to));
    }

    /// How long after its step `d` starts, in beats of the playing track, and
    /// how long before when negative: the part of a beat it stands past, or
    /// short of, the beat it enters on. A seek goes by whole beats, and a
    /// track's file starts part way through one; started so, it is in phase
    /// already, and beat sync has no nearest beat to choose. A beat of `d` is
    /// half one of a playing track in half its tempo.
    fn off(&self, d: u8, deck: &Snapshot) -> f64 {
        let entry = self.entries.get(&d);
        let own = deck.deck(d);
        let (Some(entry), Some(beat)) = (entry, own.and_then(|x| x.beat)) else {
            return 0.0;
        };
        let off = beat - entry;
        if off.abs() >= 1.0 {
            return 0.0;
        }
        let bpm = |x: Option<&Deck>| x.map(|x| f64::from(x.bpm)).filter(|b| *b > 0.0);
        match (bpm(deck.deck(self.plan.from_deck)), bpm(own)) {
            (Some(playing), Some(own)) => off * playing / own,
            _ => off,
        }
    }

    /// The sends due as the playing deck reaches `beat`, `lead` beats early
    /// to meet the MIDI path's latency.
    pub fn tick(&mut self, beat: f64, lead: f64, deck: &Snapshot, hands: &mut Hands) -> Vec<Send> {
        self.tick_at(beat, lead, deck, hands, Instant::now())
    }

    /// [`Runner::tick`] at the clock's `now`, which tempo rides are timed by.
    pub fn tick_at(
        &mut self,
        beat: f64,
        lead: f64,
        deck: &Snapshot,
        hands: &mut Hands,
        now: Instant,
    ) -> Vec<Send> {
        let mut out = Vec::new();
        let to = beat + lead;
        let due: Vec<(f64, Move)> = self
            .plan
            .due(self.ran_to, to)
            .map(|s| (s.at, s.act))
            .collect();
        if to > self.ran_to {
            self.ran_to = to;
        }
        let zenj = hands.holder() == Holder::Zenj;
        // A loop left in the moment it is set, as when the playing deck stops
        // under the plan, is never set: its lamp is not lit yet to leave it by.
        let left = |n: usize, d: u8| {
            due[n..]
                .iter()
                .any(|(_, m)| matches!(m, Move::ExitLoop { deck } if *deck == d))
        };
        for (n, (at, act)) in due.iter().cloned().enumerate() {
            // A start is told when the deck is started, which may be part of a
            // beat after its step.
            if zenj && !matches!(act, Move::Start { .. }) {
                tracing::info!("mix: {}", line(at, beat, &act, deck));
            }
            match act {
                // A knob put somewhere is no longer on its way elsewhere.
                Move::Set { knob, to } => {
                    self.ramps.retain(|r| r.knob != knob);
                    self.set(knob, to, hands, &mut out);
                }
                Move::Ramp {
                    knob,
                    to: target,
                    beats,
                } => {
                    let from = self.value_of(knob, hands);
                    self.ramps.retain(|r| r.knob != knob);
                    self.ramps.push(Ramp {
                        knob,
                        from,
                        to: target,
                        start: at,
                        beats: beats.max(f64::EPSILON),
                    });
                }
                Move::Press { button } if zenj => {
                    if button == Button::LoopHalf(self.plan.from_deck) {
                        if let Some(r) = self.round.as_mut() {
                            r.len /= 2.0;
                        }
                    }
                    out.push(Send::Press(button));
                }
                Move::Stop { deck: d } if zenj => {
                    if deck.deck(d).is_some_and(|x| x.playing) {
                        out.push(Send::Press(Button::Play(d)));
                    }
                }
                Move::Ride {
                    deck: d,
                    bpm,
                    seconds,
                } if zenj => {
                    // A synced deck follows the master's tempo, so the one
                    // ridden leads.
                    if deck
                        .deck(d)
                        .is_some_and(|x| x.lamps.sync && !x.lamps.master)
                    {
                        out.push(Send::Press(Button::Master(d)));
                    }
                    self.rides.retain(|r| r.deck != d);
                    self.rides.push(Ride::new(d, bpm, seconds, now));
                }
                Move::Seek { deck: d, beat } if zenj => {
                    self.seeks.retain(|s| s.deck != d);
                    self.entries.insert(d, f64::from(beat));
                    self.seeks.push(Seek::new(d, beat as f64, now));
                }
                Move::Loop { deck: d, beats } if zenj && !left(n, d) => {
                    if d == self.plan.from_deck {
                        self.round = Some(Round {
                            len: f64::from(beats),
                            last: beat,
                            back: 0.0,
                        });
                    }
                    if deck.deck(d).is_some_and(|x| !x.lamps.loop_active) {
                        out.push(Send::Press(Button::AutoLoop(d)));
                        let mut n = 4;
                        while n < beats {
                            out.push(Send::Press(Button::LoopDouble(d)));
                            n *= 2;
                        }
                    }
                }
                Move::ExitLoop { deck: d } if zenj => {
                    if deck.deck(d).is_some_and(|x| x.lamps.loop_active) {
                        out.push(Send::Press(Button::Reloop(d)));
                    }
                }
                Move::KeyLock { deck: d } if zenj => {
                    if deck.deck(d).is_some_and(|x| !x.lamps.key_lock) {
                        out.push(Send::Press(Button::KeyLock(d)));
                    }
                }
                Move::Nudge { deck: d, semitones } if zenj => {
                    // Off a deck in a blend already: its key jumping is heard.
                    if deck.deck(d).is_some_and(|x| !x.playing) {
                        let step = match semitones > 0 {
                            true => Button::SemitoneUp(d),
                            false => Button::SemitoneDown(d),
                        };
                        // From its own key, wherever a plan let go of left it.
                        out.push(Send::Press(Button::KeyReset(d)));
                        out.extend((0..semitones.abs()).map(|_| Send::Press(step)));
                    }
                }
                Move::Own { deck: d, bpm } if zenj => {
                    self.owns.retain(|o| o.deck != d);
                    self.owns.push(Own::new(d, bpm, now));
                }
                Move::Match { deck: d } if zenj => {
                    // The deck on air leads: beat sync starts a deck on the
                    // master's beat, which no press of play is close enough
                    // to, equal as the two tempos may be.
                    let from = self.plan.from_deck;
                    if deck.deck(from).is_some_and(|x| !x.lamps.master) {
                        out.push(Send::Press(Button::Master(from)));
                    }
                    if deck.deck(d).is_some_and(|x| !x.lamps.sync) {
                        out.push(Send::Press(Button::Sync(d)));
                    }
                }
                _ => {}
            }
        }
        if let Some((at, d)) = self.start {
            if to >= at + self.off(d, deck) {
                self.start = None;
                if zenj && !deck.deck(d).is_some_and(|x| x.playing) {
                    tracing::info!("mix: {}", line(at, beat, &Move::Start { deck: d }, deck));
                    out.push(Send::Press(Button::Play(d)));
                }
            }
        }
        let ramps = std::mem::take(&mut self.ramps);
        for r in ramps {
            let f = ((to - r.start) / r.beats).clamp(0.0, 1.0) as f32;
            let v = r.from + (r.to - r.from) * f;
            let last = self.sent.get(&r.knob).copied();
            if f >= 1.0 || last.is_none_or(|l| (l - v).abs() >= STEP) {
                self.set(r.knob, v, hands, &mut out);
            }
            if f < 1.0 && zenj {
                self.ramps.push(r);
            }
        }
        // A ride goes on while ZenJ has the decks.
        let rides = std::mem::take(&mut self.rides);
        for mut r in rides {
            let Some(d) = deck.deck(r.deck) else { continue };
            if !zenj {
                continue;
            }
            let (press, over) = r.look(d.bpm, now);
            out.extend(press.map(Send::Press));
            if !over {
                self.rides.push(r);
            }
        }
        let owns = std::mem::take(&mut self.owns);
        for mut o in owns.into_iter().filter(|_| zenj) {
            let Some(d) = deck.deck(o.deck) else { continue };
            let (press, over) = o.look(d, now);
            out.extend(press.map(Send::Press));
            if !over {
                self.owns.push(o);
            }
        }
        // A seek goes on while ZenJ has the decks and the deck's beat is read.
        let seeks = std::mem::take(&mut self.seeks);
        for mut s in seeks {
            let Some(at) = deck.deck(s.deck).and_then(|d| d.beat) else {
                continue;
            };
            if !zenj {
                continue;
            }
            // Still playing out a blend a person left, it is heard: it is
            // moved once it has stopped.
            if deck.deck(s.deck).is_some_and(|d| d.playing) {
                self.seeks.push(Seek::new(s.deck, s.to, now));
                continue;
            }
            let (press, over) = s.look(at, now);
            out.extend(press.map(Send::Press));
            if !over {
                self.seeks.push(s);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::brain::method::fixture::{dropper, pair};
    use crate::brain::method::offer;
    use crate::brain::transition::{build, plan, Pair};
    use crate::control::Band;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::hands::Combos;
    use crate::music::track::fixture::club;
    use crate::plan::{Step, Style};

    fn snapshot(a_playing: bool, b_playing: bool, b_bpm: f32) -> Snapshot {
        let deck = |n, playing, bpm| Deck {
            number: n,
            loaded: true,
            song: None,
            track: None,
            bpm,
            position_ms: 0.0,
            beat: None,
            playing,
            looping: None,
            lamps: Lamps::default(),
        };
        let mut a = deck(1, a_playing, 128.0);
        a.lamps.master = true;
        Snapshot {
            decks: vec![a, deck(2, b_playing, b_bpm)],
            master: Some(1),
            blind: None,
        }
    }

    fn mixing() -> Hands {
        let mut h = Hands::new(Combos::default());
        h.set_holder(Holder::Zenj);
        h
    }

    /// **A blend replays against the beat**: the sync and silencing before,
    /// the start on the phrase, the fader ramp in steps, the bass swap, and
    /// the playing deck stopped at the end.
    #[test]
    fn a_blend_replays_beat_by_beat() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 126.0, "9A", 0.65);
        let p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &b,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let s = snapshot(true, false, 126.0);
        assert!(
            r.tick(135.0, 0.0, &s, &mut h).is_empty(),
            "before the first step"
        );
        let prep = r.tick(144.0, 0.0, &s, &mut h);
        assert_eq!(
            prep,
            vec![
                Send::Press(Button::KeyLock(2)),
                Send::Press(Button::AutoLoop(2)),
                Send::Press(Button::LoopDouble(2)),
                Send::Press(Button::LoopDouble(2)),
                Send::Press(Button::Sync(2)),
                Send::Set(Knob::Fader(2), 0.0),
                Send::Set(Knob::Filter(2), 0.5),
                Send::Set(Knob::Eq(2, Band::High), 0.2),
                Send::Set(Knob::Eq(2, Band::Mid), 0.3),
                Send::Set(Knob::Crossfader, 0.5),
                Send::Set(Knob::Eq(2, Band::Low), 0.0),
            ]
        );
        let start = r.tick(160.0, 0.0, &s, &mut h);
        assert_eq!(
            start,
            vec![Send::Press(Button::Play(2))],
            "the ramp starts where it is; the lights' cue was theirs when armed"
        );
        let s = snapshot(true, true, 128.0);
        let mid = r.tick(192.0, 0.0, &s, &mut h);
        assert_eq!(
            mid,
            vec![
                Send::Set(Knob::Fader(2), 0.5),
                Send::Set(Knob::Eq(1, Band::High), 0.5),
            ],
            "half up, and the treble begins to change hands"
        );
        let swap = r.tick(224.0, 0.0, &s, &mut h);
        assert!(swap.contains(&Send::Set(Knob::Fader(2), 1.0)));
        assert!(swap.contains(&Send::Set(Knob::Eq(1, Band::Low), 0.0)));
        assert!(
            swap.contains(&Send::Set(Knob::Fader(1), 1.0)),
            "the heard deck's fader is up"
        );
        let end = r.tick(256.0, 0.0, &s, &mut h);
        assert!(end.contains(&Send::Set(Knob::Fader(1), 0.0)));
        let mids: Vec<&Send> = end
            .iter()
            .filter(|s| matches!(s, Send::Set(Knob::Eq(1, Band::Mid), _)))
            .collect();
        assert_eq!(
            mids,
            [&Send::Set(Knob::Eq(1, Band::Mid), 0.5)],
            "at rest for the track after, its ramp over"
        );
        assert!(
            end.contains(&Send::Press(Button::Play(1))),
            "stopped: it was playing"
        );
        assert!(!r.done(), "the next rides back to its own tempo");
        let later = Instant::now() + Duration::from_secs(20);
        let s = snapshot(false, true, 126.0);
        assert!(r.tick_at(256.0, 0.0, &s, &mut h, later).is_empty());
        assert!(r.done());
    }

    /// **A loop on the playing deck does not hold the plan back**: its beat
    /// goes back each time round, by less as the loop is halved, and the
    /// plan's goes straight on.
    #[test]
    fn a_loop_on_the_playing_deck_is_counted_through() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        let pair = pair(&a, &b);
        let o = offer(Style::LoopRoll, &pair).unwrap();
        let p = build(&pair, o.style, o.why, o.lay, &o.enter);
        assert_eq!(p.start, 384.0);
        let mut r = Runner::new(p, 300.0);
        let mut h = mixing();
        let mut on = |deck: f64| {
            let mut s = snapshot(true, false, 128.0);
            s.decks[0].beat = Some(deck);
            let beat = r.beat(&s).unwrap();
            (beat, r.tick(beat, 0.0, &s, &mut h))
        };
        let (_, set) = on(368.1);
        assert!(set.contains(&Send::Press(Button::AutoLoop(1))));
        assert_eq!(on(371.9).0, 371.9);
        assert!((on(368.2).0 - 372.2).abs() < 1e-9);
        assert!((on(371.9).0 - 375.9).abs() < 1e-9);
        let (beat, halved) = on(368.6);
        assert!((beat - 376.6).abs() < 1e-9);
        assert!(halved.contains(&Send::Press(Button::LoopHalf(1))));
        assert!((on(369.9).0 - 377.9).abs() < 1e-9);
        assert!((on(368.1).0 - 378.1).abs() < 1e-9);
    }

    /// **A plan runs by its playing deck's beat**, whichever deck rekordbox
    /// has made the master; to its end at once when that deck runs out under
    /// it; and by the deck on air after its end.
    #[test]
    fn a_plan_runs_by_its_playing_decks_beat() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 128.0, "8A", 0.6);
        let p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &b,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let end = p.end;
        let mut r = Runner::new(p, 100.0);
        let mut s = snapshot(true, true, 128.0);
        s.decks[0].beat = Some(230.0);
        s.decks[1].beat = Some(6.0);
        s.master = Some(2);
        assert_eq!(r.beat(&s), Some(230.0));
        s.decks[0].playing = false;
        assert_eq!(r.beat(&s), Some(end), "run out");
        s.decks[1].playing = false;
        assert_eq!(r.beat(&s), None, "nothing on air");
        s.decks[1].playing = true;
        r.tick(end, 0.0, &s, &mut mixing());
        assert_eq!(r.beat(&s), Some(6.0), "over: the deck on air's");
    }

    /// **A next is synced whatever its tempo, once**: the deck on air made
    /// the master when it is not, the next's sync pressed at an equal tempo
    /// too, and neither pressed when rekordbox lights it already.
    #[test]
    fn a_next_is_synced_at_an_equal_tempo() {
        let a = club("a", 128.0, "8A", 0.6);
        let mut p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &a,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let step = |at| Step {
            at,
            act: Move::Match { deck: 2 },
        };
        p.steps = vec![step(104.0), step(108.0)];
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let mut s = snapshot(true, false, 128.0);
        s.decks[0].lamps.master = false;
        assert_eq!(
            r.tick(104.0, 0.0, &s, &mut h),
            [Send::Press(Button::Master(1)), Send::Press(Button::Sync(2))]
        );
        s.decks[0].lamps.master = true;
        s.decks[1].lamps.sync = true;
        assert_eq!(r.tick(108.0, 0.0, &s, &mut h), []);
    }

    /// **The cued next's key is moved from its own**: reset, then a press a
    /// semitone, after its key lock; a deck already playing is left alone.
    #[test]
    fn a_cued_next_is_nudged_from_its_own_key() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 128.0, "3B", 0.6);
        let sent = |playing| {
            let p = plan(&Pair {
                from: &a,
                from_deck: 1,
                to: &b,
                to_deck: 2,
                now: 100.0,
                night: 0.5,
                level: 1.0,
                early: false,
                entered: 0,
                urban: false,
            });
            let s = snapshot(true, playing, 128.0);
            let sends = Runner::new(p, 100.0).tick(208.0, 0.0, &s, &mut mixing());
            let key = [
                Button::KeyLock(2),
                Button::KeyReset(2),
                Button::SemitoneUp(2),
                Button::SemitoneDown(2),
            ];
            let pressed = |s: &Send| match s {
                Send::Press(b) if key.contains(b) => Some(*b),
                _ => None,
            };
            sends.iter().filter_map(pressed).collect::<Vec<Button>>()
        };
        assert_eq!(
            sent(false),
            [
                Button::KeyLock(2),
                Button::KeyReset(2),
                Button::SemitoneDown(2),
            ]
        );
        assert_eq!(sent(true), [Button::KeyLock(2)]);
    }

    /// **A plan let go of part way rests the EQ of the deck that plays on**:
    /// what it left off rest on that deck, once, and nothing of the other's.
    #[test]
    fn a_plan_let_go_rests_the_deck_that_plays_on() {
        let a = club("a", 128.0, "8A", 0.6);
        let clash = club("c", 128.0, "2B", 0.6);
        let mut r = Runner::new(
            plan(&Pair {
                from: &a,
                from_deck: 1,
                to: &clash,
                to_deck: 2,
                now: 100.0,
                night: 0.5,
                level: 1.0,
                early: false,
                entered: 0,
                urban: false,
            }),
            100.0,
        );
        let mut h = mixing();
        r.tick(144.0, 0.0, &snapshot(true, false, 128.0), &mut h);
        assert_eq!(r.rest(1, &mut h), []);
        assert_eq!(
            r.rest(2, &mut h),
            [
                Send::Set(Knob::Eq(2, Band::Mid), 0.5),
                Send::Set(Knob::Eq(2, Band::Low), 0.5),
            ]
        );
        assert_eq!(r.rest(2, &mut h), []);
        assert!(r.waiting(143.0) && !r.waiting(144.0));
    }

    /// **A deck cued part of a beat off starts so much off its step**: 0.4
    /// of a beat past its entry, 0.4 late; 0.4 short of it, early; a deck far
    /// from its entry, on the step; at twice the playing tempo, half as much.
    #[test]
    fn a_deck_cued_off_the_beat_starts_as_much_off() {
        let a = club("a", 128.0, "8A", 0.6);
        let starts = |cued: f64, bpm: f32| -> f64 {
            let mut p = plan(&Pair {
                from: &a,
                from_deck: 1,
                to: &a,
                to_deck: 2,
                now: 100.0,
                night: 0.5,
                level: 1.0,
                early: false,
                entered: 0,
                urban: false,
            });
            p.steps = vec![
                Step {
                    at: 104.0,
                    act: Move::Seek { deck: 2, beat: 32 },
                },
                Step {
                    at: 120.0,
                    act: Move::Start { deck: 2 },
                },
            ];
            let mut s = snapshot(true, false, 128.0);
            s.decks[1].beat = Some(cued);
            s.decks[1].bpm = bpm;
            let (mut r, mut h) = (Runner::new(p, 100.0), mixing());
            (1000..1300)
                .map(|n| f64::from(n) / 10.0)
                .find(|&beat| {
                    r.tick(beat, 0.0, &s, &mut h)
                        .contains(&Send::Press(Button::Play(2)))
                })
                .expect("started")
        };
        assert_eq!(starts(32.0, 128.0), 120.0);
        assert_eq!(starts(32.375, 128.0), 120.4);
        assert_eq!(starts(31.625, 128.0), 119.7);
        assert_eq!(starts(-2.0, 128.0), 120.0);
        assert_eq!(starts(32.375, 256.0), 120.2);
        assert_eq!(starts(31.5, 256.0), 119.8);
    }

    /// **A deck still playing is not sought**: a blend a person left is faded
    /// out first, and the deck moved once it has stopped.
    #[test]
    fn a_deck_that_plays_is_not_sought() {
        let a = club("a", 128.0, "8A", 0.6);
        let mut p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &a,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        p.steps = vec![Step {
            at: 104.0,
            act: Move::Seek { deck: 2, beat: 32 },
        }];
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let at = |playing| {
            let mut s = snapshot(true, playing, 128.0);
            s.decks[1].beat = Some(16.0);
            s
        };
        assert_eq!(r.tick(104.0, 0.0, &at(true), &mut h), vec![]);
        assert_eq!(r.tick(110.0, 0.0, &at(true), &mut h), vec![]);
        assert_eq!(
            r.tick(111.0, 0.0, &at(false), &mut h),
            vec![Send::Press(Button::JumpForward(2, 16))]
        );
    }

    /// **A next that stops under the plan is told, once it is sure**, and not
    /// before it has played, nor twice for one stop; and the playing deck leads
    /// until its fader begins to go.
    #[test]
    fn a_next_that_stops_is_told() {
        let a = club("a", 128.0, "8A", 0.6);
        let p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &a,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let fades = p.steps.iter().find_map(|s| match s.act {
            Move::Ramp {
                knob: Knob::Fader(1),
                ..
            } => Some(s.at),
            _ => None,
        });
        let starts = p.start;
        let mut r = Runner::new(p, 100.0);
        let fades = fades.unwrap();
        assert!(r.leads(fades - 1.0) && !r.leads(fades));
        let mut cut = r.plan.clone();
        cut.steps = vec![Step {
            at: 200.0,
            act: Move::Set {
                knob: Knob::Fader(1),
                to: 0.0,
            },
        }];
        let cut = Runner::new(cut, 100.0);
        assert!(cut.leads(199.0) && !cut.leads(200.0), "cut, not faded");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let (on, off) = (snapshot(true, true, 128.0), snapshot(true, false, 128.0));
        assert_eq!(r.fallen(&on, at(0)), None);
        assert_eq!(r.fallen(&off, at(0)), None);
        r.tick(starts + 1.0, 0.0, &off, &mut mixing());
        assert_eq!(r.fallen(&off, at(1_000)), None);
        assert_eq!(r.fallen(&on, at(1_100)), None);
        assert_eq!(r.fallen(&off, at(1_200)), None);
        assert_eq!(r.fallen(&off, at(1_400)), None);
        assert_eq!(r.fallen(&off, at(1_450)), Some(2));
        assert_eq!(r.fallen(&off, at(5_000)), None);
        // Both stopped is nothing the plan can go on with.
        assert_eq!(r.fallen(&on, at(5_100)), None);
        assert_eq!(r.fallen(&snapshot(false, false, 128.0), at(6_000)), None);
    }

    /// **A loop set and left in one moment is not set**: the playing deck
    /// stopped before it, and the plan done at once with the next playing on,
    /// its lamp would not be lit yet to leave it by.
    #[test]
    fn a_loop_left_as_it_is_set_is_not_set() {
        let a = club("a", 128.0, "8A", 0.6);
        let mut p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &a,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let step = |at, act| Step { at, act };
        p.steps = vec![
            step(104.0, Move::Loop { deck: 2, beats: 16 }),
            step(112.0, Move::ExitLoop { deck: 2 }),
        ];
        p.end = 112.0;
        let mut r = Runner::new(p, 100.0);
        let s = snapshot(false, true, 128.0);
        let end = r.beat(&s).unwrap();
        assert_eq!(end, 112.0);
        assert_eq!(r.tick(end, 0.0, &s, &mut mixing()), vec![]);
    }

    /// **An entry loop is the auto loop doubled to length**, set only when
    /// no loop is lit, and left only when one is.
    #[test]
    fn an_entry_loop_is_set_and_left() {
        let a = club("a", 128.0, "8A", 0.6);
        let mut p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &a,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let step = |at, act| Step { at, act };
        p.steps = vec![
            step(104.0, Move::Loop { deck: 2, beats: 32 }),
            step(108.0, Move::ExitLoop { deck: 2 }),
            step(112.0, Move::ExitLoop { deck: 2 }),
        ];
        p.end = 112.0;
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let mut s = snapshot(true, false, 128.0);
        assert_eq!(
            r.tick(104.0, 0.0, &s, &mut h),
            vec![
                Send::Press(Button::AutoLoop(2)),
                Send::Press(Button::LoopDouble(2)),
                Send::Press(Button::LoopDouble(2)),
                Send::Press(Button::LoopDouble(2)),
            ],
            "4 beats doubled to 32"
        );
        s.decks[1].lamps.loop_active = true;
        assert_eq!(
            r.tick(108.0, 0.0, &s, &mut h),
            vec![Send::Press(Button::Reloop(2))]
        );
        s.decks[1].lamps.loop_active = false;
        assert!(
            r.tick(112.0, 0.0, &s, &mut h).is_empty(),
            "no loop: a press would reloop"
        );
    }

    /// **A ride steps the tempo to its line**, making a synced deck the
    /// master first so its tempo is its own.
    #[test]
    fn a_ride_presses_toward_its_line() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 128.0, "8A", 0.6);
        let mut p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &b,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        p.steps = vec![Step {
            at: 104.0,
            act: Move::Ride {
                deck: 2,
                bpm: 120.0,
                seconds: 10.0,
            },
        }];
        p.end = 104.0;
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let mut s = snapshot(true, true, 128.0);
        s.decks[1].lamps.sync = true;
        let t0 = Instant::now();
        assert_eq!(
            r.tick_at(104.0, 0.0, &s, &mut h, t0),
            vec![Send::Press(Button::Master(2))]
        );
        let half = t0 + Duration::from_secs(5);
        assert_eq!(
            r.tick_at(105.0, 0.0, &s, &mut h, half),
            vec![Send::Press(Button::TempoDown(2))],
            "behind its line half way"
        );
        assert!(!r.done());
    }

    /// **A fade a hand moves goes on from the hand**, to where it was going
    /// and by when; a knob with no ramp on it stays where it was put.
    #[test]
    fn a_fade_goes_on_from_the_hand() {
        let knob = Knob::Fader(2);
        let mut r = Runner::new(
            Plan {
                steps: vec![crate::plan::Step {
                    at: 104.0,
                    act: Move::Ramp {
                        knob,
                        to: 1.0,
                        beats: 16.0,
                    },
                }],
                start: 104.0,
                end: 124.0,
                ..plan(&Pair {
                    from: &club("a", 128.0, "8A", 0.6),
                    from_deck: 1,
                    to: &club("b", 128.0, "8A", 0.6),
                    to_deck: 2,
                    now: 100.0,
                    night: 0.5,
                    level: 1.0,
                    early: false,
                    entered: 0,
                    urban: false,
                })
            },
            100.0,
        );
        let mut h = mixing();
        h.moved(knob, 0.0);
        let s = snapshot(true, true, 128.0);
        assert_eq!(r.tick(112.0, 0.0, &s, &mut h), [Send::Set(knob, 0.5)]);
        r.turned(knob, 0.25);
        assert_eq!(r.tick(112.0, 0.0, &s, &mut h), []);
        assert_eq!(r.tick(116.0, 0.0, &s, &mut h), [Send::Set(knob, 0.625)]);
        assert_eq!(r.tick(120.0, 0.0, &s, &mut h), [Send::Set(knob, 1.0)]);
        r.turned(knob, 0.5);
        assert_eq!(r.tick(123.0, 0.0, &s, &mut h), []);
    }

    /// **A control left to a person is left alone**, ramps and all; and with
    /// the mixer theirs, nothing is moved or pressed.
    #[test]
    fn a_control_left_is_left_alone() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 128.0, "8A", 0.6);
        let p = plan(&Pair {
            from: &a,
            from_deck: 1,
            to: &b,
            to_deck: 2,
            now: 100.0,
            night: 0.5,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        });
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let s = snapshot(true, false, 128.0);
        r.tick(224.0, 0.0, &s, &mut h);
        r.leave(Knob::Fader(2));
        let after = r.tick(232.0, 0.0, &s, &mut h);
        assert!(!after
            .iter()
            .any(|x| matches!(x, Send::Set(Knob::Fader(2), _))));
        h.set_holder(Holder::Human);
        assert!(r.tick(256.0, 0.0, &s, &mut h).is_empty());
    }
}
