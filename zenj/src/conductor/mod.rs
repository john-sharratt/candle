//! The conductor (§2, §6): the per-beat loop. It runs the armed plan through
//! the virtual controller, loads tracks and confirms them through the deck
//! reader, fires samples on the beat, hands the mixer back without a jump,
//! and every bar asks the watchdog whether the next is late, for the brain to
//! recover (§7.3). It never
//! calls a model and never waits on the network: it reads the reader's latest
//! snapshot, the hands' touches and the brain's commands, each from a queue.
//!
//! | Module | |
//! |---|---|
//! | [`runner`] | one plan against the beat |
//! | [`ride`] | one deck's tempo ridden to a target, unheard |
//! | [`seek`] | a cued deck moved to the beat its track enters from |
//! | [`loader`] | a load, confirmed |
//! | [`watchdog`] | when the next is late |
//! | [`hold`] | the deck on air looped while no next is ready |
//! | [`channel`] | when the deck on air is not heard |

pub mod channel;
pub mod hold;
pub mod loader;
pub mod own;
#[cfg(test)]
mod press_tests;
pub mod ride;
pub mod runner;
pub mod seek;
pub mod watchdog;

use std::mem::take;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use rtrb::Consumer;
use serde::{Deserialize, Serialize};

use self::channel::{open, Channel};
use self::hold::Hold;
use self::loader::{Load, Meant, Step};
use self::own::Own;
use self::runner::{Runner, Send};
use self::watchdog::{fault, Watched};
use crate::control::{Band, Button, Control, Knob};
use crate::deck::browser::Browser;
use crate::deck::{Deck, Snapshot};
use crate::events::{Events, Kind};
use crate::hands::{Change, Hands, Holder};
use crate::midi::{Map, Message, Sink, Touch};
use crate::mixer::Mixer;
use crate::music::{Grid, TrackId};
use crate::plan::{Move, Plan, Step as PlanStep, Style};
use crate::rekordbox::spotify_log::Refusals;

/// How often the conductor looks.
pub const TICK: Duration = Duration::from_millis(2);
/// How long the hand-back walk takes, in beats.
pub const WALK_BEATS: f64 = 4.0;

/// When a sample fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quant {
    Now,
    Beat,
    Bar,
}

/// What the brain asks of the conductor.
#[derive(Debug, Clone)]
pub enum Command {
    /// Run `plan` from the playing deck's next steps.
    Arm(Plan),
    /// Load the row selected in the browser, `track` — the song `meant` — to
    /// `deck`, and confirm it.
    Load {
        deck: u8,
        track: TrackId,
        meant: Meant,
    },
    /// The grid and length of the track on each deck, for the beat and the
    /// watchdog.
    Tracks(Vec<(u8, Grid, u64)>),
    /// Give the decks to a person, to ZenJ beside them, or to ZenJ.
    Hand(Holder),
    /// `deck` holds a track to be heard with nothing on air before it: put at
    /// that track's own tempo, `bpm`, whatever the last one left it at.
    Open { deck: u8, bpm: f32 },
    /// Fire sampler slot `slot`.
    Sample { slot: u8, when: Quant },
    /// `deck` started with nothing on air: any plan let go, its EQ at rest
    /// and its way to the master open.
    Start(u8),
    /// `track` is the set's last: it rings out to its end, and the
    /// watchdog lets it.
    Last(TrackId),
    /// `button` pressed on the virtual controller: the browse keys of the
    /// scenario's MIDI hands (`rekordbox::scenario::midi_hands`).
    Press(Button),
}

/// What the conductor says of itself, for the brain, the tools and the
/// screens.
#[derive(Debug, Clone, Default, Serialize)]
pub struct State {
    pub holder: Holder,
    /// The armed plan's pair and style, while one runs.
    pub armed: Option<String>,
    pub loading: Option<String>,
    /// The deck each confirmed load put its track on.
    pub loaded: Vec<(u8, TrackId)>,
    /// Why the next is late, while the watchdog finds it so: the brain
    /// recovers from it (§7.3).
    pub late: Option<String>,
    /// The track the last load failed for, after the loader's tries, until
    /// another load is asked for: the brain gives it up (§7.2).
    pub failed: Option<TrackId>,
    /// Whether it failed because Spotify did not give the song.
    pub withheld: bool,
    pub fault: Option<String>,
    /// Whether the virtual controller's port is open.
    pub hands_open: bool,
}

/// Everything the conductor's thread holds.
pub struct Conductor {
    pub map: Map,
    /// Where the virtual controller's messages go: the port, or a simulated
    /// rekordbox.
    pub out: Option<Box<dyn Sink>>,
    pub touches: Consumer<Touch>,
    pub commands: Receiver<Command>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    /// rekordbox's browser as its memory shows it (`deck::browser`).
    pub browser: Arc<ArcSwap<Option<Browser>>>,
    /// The tracks Spotify refused, as rekordbox logs them.
    pub refusals: Refusals,
    pub state: Arc<ArcSwap<State>>,
    pub events: Arc<Events>,
    pub hands: Hands,
    /// Beats sends lead the beat by, for the MIDI path's latency.
    pub lead_beats: f64,
    /// The mixer as the FLX4's hands and ZenJ leave it, published as they
    /// move it.
    pub mixer: Arc<ArcSwap<Mixer>>,
}

struct Pending {
    slot: u8,
    when: Quant,
    from: f64,
}

/// What the conductor is doing between looks: the plan it runs, the load it
/// confirms, the decks' tracks, the samples waiting for their beat, the walk
/// back, the last bar the watchdog looked at.
#[derive(Default)]
pub struct Doing {
    runner: Option<Runner>,
    load: Option<Load>,
    tracks: Vec<(u8, Grid, u64)>,
    pending: Vec<Pending>,
    walk: Option<Runner>,
    last_bar: Option<i64>,
    /// Whether the deck on air is heard.
    channel: Channel,
    /// The set's last track, once the brain has said which.
    last: Option<TrackId>,
    /// The deck on air looped while no next is ready.
    hold: Hold,
    /// The decks being put at their own tempo to open on, and whether each is
    /// to be started once it is there.
    opening: Vec<(Own, bool)>,
}

impl Conductor {
    fn send(&mut self, sends: &[Send]) {
        let mut mixed: Option<Mixer> = None;
        let mut msgs: Vec<Message> = Vec::new();
        for s in sends {
            match *s {
                Send::Set(k, v) => {
                    msgs.extend(self.map.set(k, v).unwrap_or_default());
                    mixed
                        .get_or_insert_with(|| (**self.mixer.load()).clone())
                        .moved(k, v);
                }
                Send::Press(b) => match self.map.press(Control::Button(b)) {
                    Some(m) => msgs.extend(m),
                    None => {
                        let said = format!("{} is not in the map: not pressed", Control::Button(b));
                        self.events.push(Kind::Fault, said);
                    }
                },
            }
        }
        if let Some(m) = mixed {
            self.mixer.store(Arc::new(m));
        }
        if msgs.is_empty() {
            return;
        }
        if let Some(out) = &mut self.out {
            if let Err(e) = out.send(&msgs) {
                self.events
                    .push(Kind::Fault, format!("the virtual controller: {e}"));
                self.out = None;
            }
        }
    }

    fn press(&mut self, buttons: Vec<Button>) {
        let sends: Vec<Send> = buttons.into_iter().map(Send::Press).collect();
        self.send(&sends);
    }

    /// `deck` started, unless it plays.
    fn play(&mut self, snap: &Snapshot, deck: u8) {
        if !snap.deck(deck).is_some_and(|x| x.playing) {
            self.send(&[Send::Press(Button::Play(deck))]);
        }
    }

    /// `air` looped near its end while ZenJ mixes and no plan is armed for
    /// it (`hold`).
    fn keep_going(&mut self, d: &mut Doing, air: &Deck) {
        if self.hands.holder() != Holder::Zenj || d.runner.is_some() || d.walk.is_some() {
            d.hold.planned();
            return;
        }
        let Some((n, grid, ms)) = d.tracks.iter().find(|t| t.0 == air.number) else {
            return;
        };
        let held = d.hold.hold(air, grid, *ms);
        if !held.is_empty() {
            self.events.push(
                Kind::Fault,
                format!("no next is ready: deck {n} is held in a loop until one is"),
            );
            self.press(held);
        }
    }

    /// ZenJ given the decks: the crossfader in the middle, wherever a hand
    /// left it, unless two decks play across it — a mix under way, whose
    /// plan moves it.
    fn take_mixer(&mut self, snap: &Snapshot) {
        if snap.decks.iter().filter(|d| d.playing).count() < 2 {
            self.put(&[(Knob::Crossfader, 0.5)]);
        }
    }

    /// Each knob put where it says, those a person holds left alone.
    fn put(&mut self, knobs: &[(Knob, f32)]) {
        let mut sends = Vec::new();
        for &(k, to) in knobs {
            if self.hands.may_move(k) {
                self.hands.moved(k, to);
                sends.push(Send::Set(k, to));
            }
        }
        self.send(&sends);
    }

    /// A bar's look at whether the deck on air is heard, while ZenJ mixes and
    /// no plan is moving the mixer: one that is not has its way to the master
    /// opened.
    fn hear(&mut self, d: &mut Doing, snap: &Snapshot, beat: f64) {
        let mixing = d.runner.as_ref().is_some_and(|r| !r.waiting(beat));
        if mixing || self.hands.holder() != Holder::Zenj {
            return d.channel.clear();
        }
        if let Some(n) = d.channel.bar(snap) {
            self.events.push(
                Kind::Fault,
                format!("deck {n} plays unheard: its way to the master opened"),
            );
            let held = self.hands.held(Knob::Fader(n));
            self.put(&open(n, held));
        }
    }

    fn publish(&self, f: impl FnOnce(&mut State)) {
        let mut s = (**self.state.load()).clone();
        f(&mut s);
        self.state.store(Arc::new(s));
    }

    /// What it starts from: the hands a person's, whether the port opened.
    pub fn start(&self) {
        let open = self.out.is_some();
        self.publish(|s| {
            s.hands_open = open;
            s.holder = Holder::Human;
        });
    }

    /// Run until `stop`, a look every [`TICK`] on the wall clock.
    pub fn run(mut self, stop: Arc<AtomicBool>) {
        self.start();
        let mut doing = Doing::default();
        let mut next = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            if !self.tick(&mut doing, Instant::now()) {
                return;
            }
            next += TICK;
            let now = Instant::now();
            if next > now {
                thread::sleep(next - now);
            } else {
                next = now;
            }
        }
    }

    /// One look at `now`: the hands' touches, the brain's commands, the walk
    /// back, the plan, the load, the samples and the bar's watchdog. False
    /// once the brain is gone.
    pub fn tick(&mut self, d: &mut Doing, now: Instant) -> bool {
        let snap = self.snapshot.load_full();
        let on_air = snap.on_air().cloned();
        let beat = on_air.as_ref().and_then(|d| d.beat);

        // The hands first: a touch outranks every plan.
        let mut mixed: Option<Mixer> = None;
        while let Ok(t) = self.touches.pop() {
            mixed
                .get_or_insert_with(|| (**self.mixer.load()).clone())
                .touch(&t);
            match self.hands.touch(&t) {
                Some(Change::TookBack(k)) => {
                    self.events.push(
                        Kind::Hands,
                        format!("{} taken back by hand", Control::Knob(k)),
                    );
                }
                Some(Change::HandedBack) => {
                    d.runner = None;
                    d.walk = self.walk_back(beat);
                    self.events
                        .push(Kind::Hands, "the decks are a person's again");
                    self.publish(|s| {
                        s.holder = Holder::Human;
                        s.armed = None;
                    });
                }
                Some(Change::Asked(m)) => {
                    self.hands.set_holder(m);
                    self.take_mixer(&snap);
                    self.events
                        .push(Kind::Hands, format!("{} asked for on the pads", m.name()));
                    self.publish(|s| s.holder = m);
                }
                None => {}
            }
        }
        if let Some(m) = mixed {
            self.mixer.store(Arc::new(m));
        }

        loop {
            match self.commands.try_recv() {
                Ok(Command::Arm(plan)) => {
                    let at = on_air.as_ref().and_then(|d| d.beat).unwrap_or(0.0);
                    let line = format!("{} → {} ({})", plan.from, plan.to, plan.style.name());
                    // One let go of part way leaves the deck that plays on
                    // with its EQ at rest.
                    if let Some(mut r) = d.runner.take() {
                        let rested = r.rest(plan.from_deck, &mut self.hands);
                        self.send(&rested);
                    }
                    let freed = d.hold.release(|n| snap.deck(n).cloned());
                    self.press(freed);
                    d.runner = Some(Runner::new(plan, at));
                    self.publish(|s| s.armed = Some(line));
                }
                Ok(Command::Load { deck, track, meant }) => {
                    let line = format!("{track} to deck {deck}");
                    d.load = Some(Load::new(deck, track, meant));
                    self.publish(|s| {
                        s.loading = Some(line);
                        s.failed = None;
                    });
                }
                Ok(Command::Tracks(t)) => d.tracks = t,
                Ok(Command::Hand(m)) => {
                    if m == Holder::Human && self.hands.holder() != Holder::Human {
                        d.runner = None;
                        d.walk = self.walk_back(beat);
                    } else {
                        self.hands.set_holder(m);
                        self.take_mixer(&snap);
                    }
                    self.publish(|s| {
                        s.holder = m;
                        if m == Holder::Human {
                            s.armed = None;
                        }
                    });
                }
                Ok(Command::Sample { slot, when }) => d.pending.push(Pending {
                    slot,
                    when,
                    from: beat.unwrap_or(0.0),
                }),
                Ok(Command::Start(deck)) => {
                    d.runner = None;
                    let rest = [Band::High, Band::Mid, Band::Low].map(|b| (Knob::Eq(deck, b), 0.5));
                    self.put(&rest);
                    self.put(&open(deck, None));
                    match d.opening.iter_mut().find(|(o, _)| o.deck == deck) {
                        Some((_, play)) => *play = true,
                        None => self.play(&snap, deck),
                    }
                    self.publish(|s| s.armed = None);
                }
                Ok(Command::Open { deck, bpm }) => {
                    d.opening.retain(|(o, _)| o.deck != deck);
                    d.opening.push((Own::new(deck, bpm, now), false));
                }
                Ok(Command::Last(track)) => d.last = Some(track),
                Ok(Command::Press(b)) => self.send(&[Send::Press(b)]),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return false,
            }
        }

        for (mut own, play) in take(&mut d.opening) {
            let zenj = self.hands.holder() == Holder::Zenj;
            if let Some(x) = snap.deck(own.deck).filter(|_| zenj) {
                let (press, over) = own.look(x, now);
                self.press(press.into_iter().collect());
                match over {
                    false => d.opening.push((own, play)),
                    true if play => self.play(&snap, own.deck),
                    true => {}
                }
            }
        }

        // The walk back runs as ZenJ still, then the person has it.
        if let (Some(w), Some(b)) = (d.walk.as_mut(), beat) {
            let sends = w.tick_at(b, self.lead_beats, &snap, &mut self.hands, now);
            self.send(&sends);
            if w.done() {
                d.walk = None;
                self.hands.set_holder(Holder::Human);
            }
        } else if d.walk.is_some() && beat.is_none() {
            d.walk = None;
            self.hands.set_holder(Holder::Human);
        }

        let planned = d.runner.as_mut().and_then(|r| r.beat(&snap));
        if let (Some(r), Some(b)) = (d.runner.as_mut(), planned) {
            let sends = r.tick_at(b, self.lead_beats, &snap, &mut self.hands, now);
            self.send(&sends);
            if r.done() {
                let line = format!("{} → {} done", r.plan.from, r.plan.to);
                self.events.push(Kind::Transition, line);
                d.runner = None;
                self.publish(|s| s.armed = None);
            }
        }

        if let Some(l) = d.load.as_mut() {
            let browser = self.browser.load();
            let refusal = || self.refusals.last();
            let step = l.step(now, &snap, browser.as_ref().as_ref(), &refusal);
            let withheld = matches!(step, Step::Withheld(_));
            match step {
                Step::Press(buttons) => self.press(buttons),
                Step::Waiting => {}
                Step::Loaded => {
                    let (deck, track) = (l.deck, l.track.clone());
                    self.events
                        .push(Kind::Next, format!("{track} loaded on deck {deck}"));
                    self.publish(|s| {
                        s.loading = None;
                        // A deck loaded since is what the last fault asked for.
                        s.fault = None;
                        s.loaded.retain(|(d, _)| *d != deck);
                        s.loaded.push((deck, track));
                    });
                    d.load = None;
                }
                Step::Failed(why) | Step::Withheld(why) => {
                    self.events
                        .push(Kind::Fault, format!("a load failed: {why}"));
                    let track = l.track.clone();
                    self.publish(|s| {
                        s.loading = None;
                        s.withheld = withheld;
                        s.fault = Some(why);
                        s.failed = Some(track);
                    });
                    d.load = None;
                }
            }
        }

        if let Some(b) = beat {
            let (due, waiting): (Vec<Pending>, Vec<Pending>) = take(&mut d.pending)
                .into_iter()
                .partition(|p| match p.when {
                    Quant::Now => true,
                    Quant::Beat => b.floor() > p.from.floor(),
                    Quant::Bar => (b / 4.0).floor() > (p.from / 4.0).floor(),
                });
            d.pending = waiting;
            for p in due {
                self.send(&[Send::Press(Button::Sampler(p.slot))]);
            }
            let last = on_air
                .as_ref()
                .is_some_and(|a| a.track.is_some() && a.track == d.last);
            if let (Some(air), false) = (&on_air, last) {
                self.keep_going(d, air);
            }
            let bar = (b / 4.0).floor() as i64;
            if d.last_bar != Some(bar) {
                d.last_bar = Some(bar);
                self.bar(&snap, &d.tracks, d.runner.is_some(), last);
                self.hear(d, &snap, b);
            }
        } else if !d.pending.is_empty() && self.hands.holder() != Holder::Human {
            for p in take(&mut d.pending) {
                self.send(&[Send::Press(Button::Sampler(p.slot))]);
            }
        }
        true
    }

    /// The walk of what ZenJ moved back to the hardware, from `beat`; the
    /// mixer stays ZenJ's until it is done (`run`). With nothing to walk, or
    /// no beat to walk on, the person has it at once.
    fn walk_back(&mut self, beat: Option<f64>) -> Option<Runner> {
        let walk = beat.and_then(|at| {
            let steps = self.hands.walk_back(at, WALK_BEATS);
            (!steps.is_empty()).then(|| Runner::new(walk_plan(steps, at), at - 0.001))
        });
        if walk.is_none() {
            self.hands.set_holder(Holder::Human);
        }
        walk
    }

    /// The watchdog, once a bar, while ZenJ mixes; `last` while the set's
    /// last track is on air. Whether the next is late is published as it
    /// changes, and said: the brain recovers from it.
    fn bar(&mut self, snap: &Snapshot, tracks: &[(u8, Grid, u64)], armed: bool, last: bool) {
        let state = self.state.load_full();
        if self.hands.holder() != Holder::Zenj {
            if state.late.is_some() {
                self.publish(|s| s.late = None);
            }
            return;
        }
        let on_air = snap
            .on_air()
            .and_then(|d| tracks.iter().find(|t| t.0 == d.number));
        let next_loaded = snap.decks.iter().filter(|d| !d.playing).any(|d| {
            d.track.is_some()
                && state
                    .loaded
                    .iter()
                    .any(|(n, t)| *n == d.number && d.track.as_ref() == Some(t))
        });
        let why = fault(&Watched {
            snapshot: snap,
            on_air: on_air.map(|t| (t.1, t.2)),
            next_loaded,
            armed,
            last,
        });
        if why == state.late {
            return;
        }
        match (&state.late, &why) {
            (None, Some(w)) => {
                self.events
                    .push(Kind::Fault, format!("the next is late: {w}; recovering"));
            }
            (Some(_), None) => {
                self.events.push(Kind::Next, "recovered: the next is ready");
            }
            _ => {}
        }
        self.publish(|s| s.late = why);
    }
}

/// A plan of only the walk back's moves.
fn walk_plan(steps: Vec<(f64, Move)>, at: f64) -> Plan {
    Plan {
        from: TrackId("walk".into()),
        to: TrackId("hand".into()),
        from_deck: 0,
        to_deck: 0,
        style: Style::Blend,
        start: at,
        end: at + WALK_BEATS,
        steps: steps
            .into_iter()
            .map(|(at, act)| PlanStep { at, act })
            .collect(),
        why: "the walk back to the hardware".into(),
    }
}
