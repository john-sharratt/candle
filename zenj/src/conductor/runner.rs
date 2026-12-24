//! Running one plan (§5.3) against the beat: each step when the playing
//! deck's beat reaches it, each ramp moved a little every tick, and every
//! knob move checked against the hands — a control the person took back is
//! left alone. Pure: beats and a snapshot in, sends out, so a plan replays in
//! a test against a recorded trace with no rekordbox.

use std::collections::BTreeMap;
use std::mem::take;
use std::time::Instant;

use super::ride::Ride;
use super::seek::Seek;
use crate::control::{Button, Knob};
use crate::deck::Snapshot;
use crate::hands::{Hands, Holder};
use crate::plan::{Move, Plan};

/// What the conductor sends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Send {
    Set(Knob, f32),
    Press(Button),
}

/// Two tempos closer than this are one.
const SAME_BPM: f32 = 0.05;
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
    /// The seeks under way.
    seeks: Vec<Seek>,
    /// What each knob was last sent.
    sent: BTreeMap<Knob, f32>,
    /// The stems it has muted and not yet brought back.
    muted: Vec<Button>,
}

impl Runner {
    /// Arm `plan`; nothing before `now` (the playing deck's beat) runs.
    pub fn new(plan: Plan, now: f64) -> Runner {
        Runner {
            plan,
            ran_to: now,
            ramps: Vec::new(),
            rides: Vec::new(),
            seeks: Vec::new(),
            sent: BTreeMap::new(),
            muted: Vec::new(),
        }
    }

    /// The presses that bring back every stem it muted, for a plan let go of
    /// part way: a stem's button mutes it and brings it back alike, and
    /// nothing else would press it again.
    pub fn unmute(&mut self) -> Vec<Send> {
        take(&mut self.muted).into_iter().map(Send::Press).collect()
    }

    /// Whether every step has run, and every ramp, ride and seek arrived.
    pub fn done(&self) -> bool {
        self.ran_to >= self.plan.end
            && self.ramps.is_empty()
            && self.rides.is_empty()
            && self.seeks.is_empty()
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
        if !hands.may_move(knob) {
            return;
        }
        self.sent.insert(knob, to);
        hands.moved(knob, to);
        out.push(Send::Set(knob, to));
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
        for (at, act) in due {
            match act {
                Move::Set { knob, to } => self.set(knob, to, hands, &mut out),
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
                    if matches!(button, Button::StemVocal(_) | Button::StemInst(_)) {
                        match self.muted.iter().position(|b| *b == button) {
                            Some(i) => drop(self.muted.remove(i)),
                            None => self.muted.push(button),
                        }
                    }
                    out.push(Send::Press(button));
                }
                Move::Start { deck: d } if zenj => {
                    if !deck.deck(d).is_some_and(|x| x.playing) {
                        out.push(Send::Press(Button::Play(d)));
                    }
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
                    self.seeks.push(Seek::new(d, beat as f64, now));
                }
                Move::Loop { deck: d, beats } if zenj => {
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
                Move::Own { deck: d } if zenj => {
                    if deck.deck(d).is_some_and(|x| x.lamps.sync) {
                        out.push(Send::Press(Button::Sync(d)));
                    }
                    out.push(Send::Press(Button::TempoReset(d)));
                }
                Move::Match { deck: d } if zenj => {
                    let master = deck.deck(self.plan.from_deck).map(|x| x.bpm);
                    let this = deck.deck(d).map(|x| x.bpm);
                    if let (Some(m), Some(t)) = (master, this) {
                        if (m - t).abs() > SAME_BPM {
                            out.push(Send::Press(Button::Sync(d)));
                        }
                    }
                }
                _ => {}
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
            if f < 1.0 && hands.may_move(r.knob) {
                self.ramps.push(r);
            }
        }
        // A ride goes on while ZenJ has the decks and the person has not
        // taken that deck's tempo back.
        let rides = std::mem::take(&mut self.rides);
        for mut r in rides {
            let Some(d) = deck.deck(r.deck) else { continue };
            if !zenj || !hands.may_move(Knob::Tempo(r.deck)) {
                continue;
            }
            let (press, over) = r.look(d.bpm, now);
            out.extend(press.map(Send::Press));
            if !over {
                self.rides.push(r);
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
    use crate::brain::transition::{plan, Pair};
    use crate::control::Band;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::hands::Combos;
    use crate::midi::{Reading, Touch};
    use crate::music::track::fixture::club;
    use crate::plan::Step;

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
        Snapshot {
            decks: vec![deck(1, a_playing, 128.0), deck(2, b_playing, b_bpm)],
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
        });
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let s = snapshot(true, false, 126.0);
        assert!(
            r.tick(200.0, 0.0, &s, &mut h).is_empty(),
            "before the first step"
        );
        let prep = r.tick(208.0, 0.0, &s, &mut h);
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
                Send::Set(Knob::Eq(2, Band::Low), 0.0),
            ]
        );
        let start = r.tick(224.0, 0.0, &s, &mut h);
        assert_eq!(
            start,
            vec![Send::Press(Button::Play(2))],
            "the ramp starts where it is; the lights' cue was theirs when armed"
        );
        let s = snapshot(true, true, 128.0);
        let mid = r.tick(232.0, 0.0, &s, &mut h);
        assert_eq!(mid, vec![Send::Set(Knob::Fader(2), 0.5)]);
        let swap = r.tick(240.0, 0.0, &s, &mut h);
        assert!(swap.contains(&Send::Set(Knob::Fader(2), 1.0)));
        assert!(swap.contains(&Send::Set(Knob::Eq(1, Band::Low), 0.0)));
        assert!(
            swap.contains(&Send::Set(Knob::Fader(1), 1.0)),
            "the heard deck's fader is up"
        );
        let end = r.tick(256.0, 0.0, &s, &mut h);
        assert!(end.contains(&Send::Set(Knob::Fader(1), 0.0)));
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

    /// **A plan let go of part way brings back the stems it muted**: those
    /// still muted, once, and none it had brought back itself.
    #[test]
    fn a_plan_let_go_brings_its_stems_back() {
        let a = club("a", 128.0, "8A", 0.6);
        let clash = club("c", 128.0, "3B", 0.6);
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
            }),
            100.0,
        );
        let mut h = mixing();
        r.tick(208.0, 0.0, &snapshot(true, false, 128.0), &mut h);
        assert_eq!(
            r.unmute(),
            [
                Send::Press(Button::StemVocal(2)),
                Send::Press(Button::StemInst(2))
            ]
        );
        assert_eq!(r.unmute(), []);
        r.tick(230.0, 0.0, &snapshot(true, true, 128.0), &mut h);
        assert_eq!(r.unmute(), []);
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

    /// **A control the person took back is left alone**, ramps and all;
    /// and with the mixer handed back, nothing is pressed.
    #[test]
    fn a_taken_control_is_left_alone() {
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
        });
        let mut r = Runner::new(p, 100.0);
        let mut h = mixing();
        let s = snapshot(true, false, 128.0);
        r.tick(224.0, 0.0, &s, &mut h);
        h.touch(&Touch {
            control: Knob::Fader(2).into(),
            reading: Reading::At(0.3),
            at: Instant::now(),
        });
        let after = r.tick(232.0, 0.0, &s, &mut h);
        assert!(!after
            .iter()
            .any(|x| matches!(x, Send::Set(Knob::Fader(2), _))));
        h.set_holder(Holder::Human);
        assert!(r.tick(256.0, 0.0, &s, &mut h).is_empty());
    }
}
