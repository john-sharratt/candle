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
//! | [`fresh`] | a deck just loaded, kept still until it is started |
//! | [`watchdog`] | when the next is late |
//! | [`hold`] | the deck on air looped while no next is ready |
//! | [`channel`] | when the deck on air is not heard |
//! | [`lent`] | when the decks a person touched go back to ZenJ |
//! | [`settle`] | the mixer eased from a person's to ZenJ's, and back |
//! | [`told`] | what a plan did, a line to the log as each move is made |

pub mod channel;
pub mod fresh;
pub mod hold;
#[cfg(test)]
mod lend_tests;
pub mod lent;
pub mod loader;
pub mod own;
#[cfg(test)]
mod press_tests;
pub mod ride;
pub mod runner;
pub mod seek;
pub mod settle;
pub mod told;
pub mod watchdog;

use std::borrow::Cow;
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
use self::fresh::Fresh;
use self::hold::Hold;
use self::lent::{heard, Lent};
use self::loader::{Load, Meant, Step};
use self::own::Own;
use self::runner::{Runner, Send};
use self::settle::{giving, kept, taking, EASE};
use self::watchdog::{fault, Watched};
use crate::control::{Band, Button, Control, Knob};
use crate::deck::browser::Browser;
use crate::deck::{Deck, Snapshot};
use crate::events::{Events, Kind};
use crate::hands::{Change, Hands, Holder};
use crate::live::MixView;
use crate::midi::{Map, Message, Sink, Touch};
use crate::mixer::{Mixer, HEARD};
use crate::music::{Grid, TrackId};
use crate::plan::{Move, Plan, Step as PlanStep, Style};
use crate::rekordbox::spotify_log::Refusals;

/// How often the conductor looks.
pub const TICK: Duration = Duration::from_millis(2);

/// How long a deck told to stop is given to show it.
const STOPPING: Duration = Duration::from_secs(3);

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
    /// Lend the decks to a person, as a touch on them does: whoever had them
    /// has them back once they are let alone (`lent`).
    Lend,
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
    /// The hour's level: where a fader stands for the track on air.
    Level(f32),
    /// `button` pressed on the virtual controller: the browse keys of the
    /// scenario's MIDI hands (`rekordbox::scenario::midi_hands`).
    Press(Button),
    /// The music stopped where it is, as a person's play button does it:
    /// whoever has the decks has them again once it plays.
    Pause,
    /// The deck heard before a pause played on.
    Resume,
    /// The music stopped at once, whoever has the decks, and they are a
    /// person's until somebody gives them back.
    Stop,
}

/// What the conductor says of itself, for the brain, the tools and the
/// screens.
#[derive(Debug, Clone, Default, Serialize)]
pub struct State {
    pub holder: Holder,
    /// While the decks are lent to a person, the seconds until they go back
    /// if nobody touches them: none while a person's pause lasts.
    pub back_in_s: Option<u64>,
    /// Whether they are lent, and go back by themselves.
    pub lent: bool,
    /// The armed plan's pair and style, while one runs.
    pub armed: Option<String>,
    /// The same, as the page draws it.
    pub mix: Option<MixView>,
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
    /// How long after the last touch lent decks go back.
    pub cooldown: Duration,
    /// Beats sends lead the beat by, for the MIDI path's latency.
    pub lead_beats: f64,
    /// The mixer as the FLX4's hands and ZenJ leave it, published as they
    /// move it.
    pub mixer: Arc<ArcSwap<Mixer>>,
}

/// How long after rekordbox comes into sight with its decks empty what the FLX4
/// says is its answer to rekordbox's greeting, and no hand: opened, rekordbox
/// asks the controller where everything stands, and it says so all at once.
const GREETING: Duration = Duration::from_secs(20);
/// How long before rekordbox stopped running a first touch is the FLX4's
/// answer to its leaving, and no hand: it lets go of the controller first.
const PARTING: Duration = Duration::from_secs(20);

struct Pending {
    slot: u8,
    when: Quant,
    from: f64,
}

/// What the conductor is doing between looks: the plan it runs, the load it
/// confirms, the decks' tracks, the samples waiting for their beat, the mixer
/// eased one way or the other, the last bar the watchdog looked at.
#[derive(Default)]
pub struct Doing {
    runner: Option<Runner>,
    load: Option<Load>,
    tracks: Vec<(u8, Grid, u64)>,
    pending: Vec<Pending>,
    /// What ZenJ moved, walked back to the hardware for a person.
    walk: Option<Runner>,
    /// What a person left, eased to where ZenJ needs it.
    settling: Option<Runner>,
    /// The decks lent to a person.
    lent: Option<Lent>,
    /// How many decks played at the last look.
    playing: usize,
    /// What each deck held as a person took them.
    held: Vec<(u8, Option<TrackId>)>,
    /// Since when rekordbox has been in sight.
    seen: Option<Instant>,
    /// Whether rekordbox did not run at the last look.
    gone: bool,
    last_bar: Option<i64>,
    /// Whether the deck on air is heard.
    channel: Channel,
    /// The set's last track, once the brain has said which.
    last: Option<TrackId>,
    /// The hour's level, once the brain has said it.
    level: Option<f32>,
    /// The deck on air looped while no next is ready.
    hold: Hold,
    /// The decks being put at their own tempo to open on, and whether each is
    /// to be started once it is there.
    opening: Vec<(Own, bool)>,
    /// When the music was last stopped by asking, and played on.
    stopped: Option<Instant>,
    resumed: Option<Instant>,
    /// The deck last loaded, kept still until it is started.
    fresh: Option<Fresh>,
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

    /// The deck just loaded stopped when the load started it, while ZenJ mixes
    /// and no plan has come to where it starts that deck (`fresh`).
    fn keep_still(&mut self, d: &mut Doing, snap: &Snapshot, beat: Option<f64>, now: Instant) {
        let mixes = self.mixes(d);
        let Some(f) = d.fresh.as_mut() else { return };
        let begun = |r: &Runner| r.plan.to_deck == f.deck && beat.is_none_or(|b| !r.waiting(b));
        if !mixes || f.over(now) || d.runner.as_ref().is_some_and(begun) {
            d.fresh = None;
            return;
        }
        if let Some(stop) = f.look(snap, now) {
            let line = format!("deck {} ran as it was loaded: stopped", f.deck);
            self.events.push(Kind::Fault, line);
            self.press(vec![stop]);
        }
    }

    /// `air` looped near its end while ZenJ mixes and no plan is armed for
    /// it (`hold`).
    fn keep_going(&mut self, d: &mut Doing, air: &Deck) {
        if !self.mixes(d) || d.runner.is_some() {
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

    /// Whether ZenJ mixes: it has the decks, and neither hands them over nor
    /// waits on a person's play button.
    fn mixes(&self, d: &Doing) -> bool {
        self.hands.holder() == Holder::Zenj && d.walk.is_none() && d.lent.is_none()
    }

    /// The decks given to `holder`, ZenJ or it beside a person. ZenJ has the
    /// mixer from where it stands, whoever left it there, and eases it to
    /// where it needs it (`settle`); with nothing on air to hear that, the
    /// crossfader is put in the middle at once.
    fn give(&mut self, d: &mut Doing, holder: Holder, snap: &Snapshot) {
        let leaving = d.walk.take().is_some() | d.lent.take().is_some();
        let had = self.hands.holder();
        self.hands.set_holder(holder);
        if holder == Holder::Zenj && (leaving || had != Holder::Zenj) {
            let mixer = self.mixer.load_full();
            for (&k, &at) in &mixer.knobs {
                self.hands.moved(k, at);
            }
            // A fader nobody has moved is up, as the mixer takes it to be.
            for x in snap.decks.iter().filter(|x| x.playing) {
                let k = Knob::Fader(x.number);
                self.hands.moved(k, mixer.knob(k).unwrap_or(1.0));
            }
            let on = kept(snap, &mixer, &d.tracks).and_then(|n| Some((n, snap.deck(n)?.beat?)));
            match on {
                Some((n, at)) => {
                    let steps = taking(snap, &mixer, n, d.level, at);
                    d.settling = eased(steps, at, n);
                }
                None => self.put(&[(Knob::Crossfader, 0.5)]),
            }
        }
        // A deck a person put another track on holds nothing of ZenJ's.
        let held = take(&mut d.held);
        let theirs = |n: u8| {
            let was = held.iter().find(|(x, _)| *x == n);
            was.is_some_and(|(_, t)| snap.deck(n).is_some_and(|x| x.track != *t))
        };
        self.publish(|s| {
            s.holder = holder;
            s.back_in_s = None;
            s.lent = false;
            s.loaded.retain(|(n, _)| !theirs(*n));
        });
    }

    /// ZenJ's part stopped where it is: the plan, the load and the openers
    /// under way dropped, the mixer as they left it.
    fn stand_by(&mut self, d: &mut Doing, snap: &Snapshot) {
        d.runner = None;
        d.settling = None;
        d.load = None;
        d.opening.clear();
        if self.hands.holder() != Holder::Human && d.held.is_empty() {
            let on = |x: &Deck| (x.number, x.track.clone());
            d.held = snap.decks.iter().map(on).collect();
        }
        self.publish(|s| {
            s.holder = Holder::Human;
            s.armed = None;
            s.mix = None;
            s.loading = None;
        });
    }

    /// The decks let go to a person: ZenJ standing by, and what it moved
    /// walked to where the hardware sits, the mixer staying ZenJ's until that
    /// is done (`tick`). With nothing to walk, or no beat to walk on, the
    /// person has it at once.
    fn let_go(&mut self, d: &mut Doing, snap: &Snapshot, beat: Option<f64>) {
        self.stand_by(d, snap);
        if d.walk.is_none() {
            let air = snap.on_air().map(|x| x.number);
            d.walk = beat.and_then(|at| {
                let steps = self.hands.walk_back(at, EASE);
                eased(giving(steps, &self.mixer.load(), air), at, air?)
            });
        }
        if d.walk.is_none() {
            self.hands.set_holder(Holder::Human);
        }
    }

    /// Every deck that plays stopped at `now`, and the decks a person's. The
    /// button that stops a deck starts one that has stopped, so asked for
    /// again within [`STOPPING`], before the decks are sure to show it, it
    /// presses nothing.
    fn stop(&mut self, d: &mut Doing, snap: &Snapshot, now: Instant) {
        self.stand_by(d, snap);
        d.walk = None;
        d.lent = None;
        self.hands.set_holder(Holder::Human);
        if d.stopped.is_none_or(|t| now.duration_since(t) >= STOPPING) {
            d.stopped = Some(now);
            let on = snap.decks.iter().filter(|x| x.playing);
            self.press(on.map(|x| Button::Play(x.number)).collect());
        }
        self.publish(|s| {
            s.holder = Holder::Human;
            s.back_in_s = None;
            s.lent = false;
        });
    }

    /// The music paused at `now` by asking: play pressed on each deck that
    /// plays, and ZenJ waiting as it does when a person presses it.
    fn halt(&mut self, d: &mut Doing, snap: &Snapshot, now: Instant) {
        let on = snap.decks.iter().filter(|x| x.playing);
        let on: Vec<Button> = on.map(|x| Button::Play(x.number)).collect();
        if on.is_empty() || d.stopped.is_some_and(|t| now.duration_since(t) < STOPPING) {
            return;
        }
        d.stopped = Some(now);
        match d.lent.as_mut() {
            Some(l) => l.touched(now, false),
            None if self.hands.holder() == Holder::Human || d.walk.is_some() => return,
            None => self.pause(d, Control::Button(on[0]), snap, now),
        }
        self.press(on);
    }

    /// The music played on at `now` after a pause: the one deck the mixer has
    /// open, whichever was coming in left stopped, and ZenJ has them back once
    /// it is heard.
    fn resume(&mut self, d: &mut Doing, snap: &Snapshot, now: Instant) {
        let asked = d.resumed.is_some_and(|t| now.duration_since(t) < STOPPING);
        if d.lent.is_none() || asked || snap.decks.iter().any(|x| x.playing) {
            return;
        }
        let mixer = self.mixer.load();
        let open = snap.decks.iter().filter(|x| x.loaded);
        let open = open.map(|x| (x.number, mixer.air(x.number)));
        let open = open.filter(|(_, air)| *air > HEARD);
        let Some((deck, _)) = open.max_by(|a, b| a.1.total_cmp(&b.1)) else {
            let line = "nothing to play on: no deck with a track is open to the room";
            self.events.push(Kind::Fault, line);
            return;
        };
        d.resumed = Some(now);
        self.press(vec![Button::Play(deck)]);
    }

    /// Play pressed at `now` on `control`'s deck, to stop the music or to
    /// start it: ZenJ stands by until the decks show which (`look_after`), its
    /// hold on the mixer kept.
    fn pause(&mut self, d: &mut Doing, control: Control, snap: &Snapshot, now: Instant) {
        let had = self.hands.holder();
        let mut lent = Lent::new(had, now, false);
        // As before the press: a deck may have answered it already.
        lent.playing(d.playing);
        d.lent = Some(lent);
        self.stand_by(d, snap);
        self.publish(|s| s.lent = true);
        let line = format!(
            "the decks are a person's ({control} pressed): {} has them back as soon as music \
             plays, if nothing more is touched",
            had.name()
        );
        self.events.push(Kind::Hands, line);
    }

    /// The decks lent to a person at `now`, unless they are a person's; `by`
    /// says what lent them.
    fn lend(&mut self, d: &mut Doing, snap: &Snapshot, beat: Option<f64>, now: Instant, by: &str) {
        let had = self.hands.holder();
        if had == Holder::Human || d.walk.is_some() {
            return;
        }
        d.lent = Some(Lent::new(had, now, true));
        self.let_go(d, snap, beat);
        let cooldown = self.cooldown.as_secs();
        self.publish(|s| {
            s.lent = true;
            s.back_in_s = Some(cooldown);
        });
        self.events.push(
            Kind::Hands,
            format!(
                "the decks are a person's ({by}): {} has them back {} s after the last touch",
                had.name(),
                self.cooldown.as_secs()
            ),
        );
    }

    /// A hand on `control` at `now`: the decks are lent to it, or stay so
    /// longer, and a knob it is on is not walked from under it.
    fn touched(
        &mut self,
        d: &mut Doing,
        control: Control,
        snap: &Snapshot,
        beat: Option<f64>,
        now: Instant,
    ) {
        if let (Some(w), Control::Knob(k)) = (d.walk.as_mut(), control) {
            w.leave(k);
        }
        let play = matches!(control, Control::Button(Button::Play(_)));
        let had = self.hands.holder();
        match d.lent.as_mut() {
            Some(l) => l.touched(now, !play && !control.is_volume()),
            None if play && had != Holder::Human && d.walk.is_none() => {
                self.pause(d, control, snap, now)
            }
            None => self.lend(d, snap, beat, now, &format!("{control} touched")),
        }
    }

    /// A volume turned by hand while ZenJ has the decks: it keeps them, and
    /// goes on from where the hand left the knob, a fade under way on it too.
    fn turned(&mut self, d: &mut Doing, control: Control) {
        let Control::Knob(k) = control else { return };
        let Some(at) = self.hands.physical(k) else {
            return;
        };
        self.hands.moved(k, at);
        for r in d.runner.iter_mut().chain(d.settling.iter_mut()) {
            r.turned(k, at);
        }
    }

    /// Lent decks looked at: given back once they have been let alone, or
    /// music plays and only play was pressed; let go of wholly once the person
    /// does more.
    fn look_after(&mut self, d: &mut Doing, snap: &Snapshot, beat: Option<f64>, now: Instant) {
        d.playing = snap.decks.iter().filter(|x| x.playing).count();
        let Some(l) = d.lent.as_mut().filter(|_| d.walk.is_none()) else {
            return;
        };
        if snap.gone() {
            l.gone();
        }
        l.playing(d.playing);
        let heard = heard(snap, &self.mixer.load(), &d.tracks);
        let (to, left) = (l.to, l.back_in(heard, now, self.cooldown));
        let mixing = l.mixing;
        if left == Some(Duration::ZERO) {
            self.give(d, to, snap);
            let why = match mixing {
                true => "nobody is at the decks",
                false => "music plays and nobody mixes it",
            };
            let line = format!("{why}: they are {}'s again", to.name());
            self.events.push(Kind::Hands, line);
            return;
        }
        if mixing && self.hands.holder() != Holder::Human {
            self.let_go(d, snap, beat);
        }
        let secs = left.map(|x| x.as_secs_f64().ceil() as u64);
        if self.state.load().back_in_s != secs {
            self.publish(|s| s.back_in_s = secs);
        }
    }

    /// Each knob put where it says, while ZenJ has the decks.
    fn put(&mut self, knobs: &[(Knob, f32)]) {
        let mut sends = Vec::new();
        for &(k, to) in knobs {
            if self.hands.may_move() {
                self.hands.moved(k, to);
                sends.push(Send::Set(k, to));
            }
        }
        self.send(&sends);
    }

    /// A bar's look at whether the deck on air is heard, while ZenJ mixes and
    /// no plan is turning that deck down: one that is not has its way to the
    /// master opened.
    fn hear(&mut self, d: &mut Doing, snap: &Snapshot, beat: f64) {
        let turned = |r: &Runner| !r.waiting(beat) && !r.leads(beat);
        if d.runner.as_ref().is_some_and(turned) || !self.mixes(d) {
            return d.channel.clear();
        }
        let ours = |n: &u8| d.runner.as_ref().is_none_or(|r| r.plan.from_deck == *n);
        if let Some(n) = d.channel.bar(snap).filter(ours) {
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
        // On air is what the room hears, but in a plan, which names its decks.
        let read = self.snapshot.load_full();
        let snap = match d.runner {
            Some(_) => Cow::Borrowed(&*read),
            None => self.mixer.load().led(&read),
        };
        let on_air = snap.on_air().cloned();
        let beat = on_air.as_ref().and_then(|d| d.beat);

        // A deck seen empty holds nothing loaded on it before: rekordbox was
        // opened again.
        let emptied = |n: u8| snap.deck(n).is_some_and(|x| !x.loaded);
        if self.state.load().loaded.iter().any(|(n, _)| emptied(*n)) {
            self.publish(|s| s.loaded.retain(|(n, _)| !emptied(*n)));
        }

        // The hands first: a touch outranks every plan.
        let mut mixed: Option<Mixer> = None;
        let mut changes: Vec<Change> = Vec::new();
        while let Ok(t) = self.touches.pop() {
            mixed
                .get_or_insert_with(|| (**self.mixer.load()).clone())
                .touch(&t);
            changes.extend(self.hands.touch(&t));
        }
        // The mixer first: handing over begins from where it stands.
        if let Some(m) = mixed {
            self.mixer.store(Arc::new(m));
        }
        d.seen = match read.blind {
            Some(_) => None,
            None => d.seen.or(Some(now)),
        };
        let left = read.gone() && !d.gone;
        d.gone = read.gone();
        if let Some(l) = d.lent.as_ref().filter(|_| left) {
            if now.duration_since(l.since) < PARTING {
                let to = l.to;
                self.give(d, to, &snap);
                let line = format!(
                    "it was rekordbox closing, not a hand: the decks are {}'s again",
                    to.name()
                );
                self.events.push(Kind::Hands, line);
            }
        }
        let greeted = !read.decks.iter().any(|x| x.loaded)
            && d.seen.is_none_or(|t| now.duration_since(t) < GREETING);
        for c in changes {
            match c {
                Change::Touched(_) if greeted => {}
                Change::Touched(control)
                    if control.is_volume()
                        && d.walk.is_none()
                        && self.hands.holder() != Holder::Human =>
                {
                    self.turned(d, control)
                }
                Change::Touched(control) => self.touched(d, control, &snap, beat, now),
                Change::Asked(m) => {
                    self.give(d, m, &snap);
                    self.events
                        .push(Kind::Hands, format!("{} asked for on the pads", m.name()));
                }
            }
        }

        loop {
            match self.commands.try_recv() {
                // Asked for before the brain saw a person take the decks.
                Ok(Command::Arm(_) | Command::Start(_)) if !self.mixes(d) => {}
                Ok(Command::Load { .. })
                    if d.walk.is_some()
                        || d.lent.is_some()
                        || self.hands.holder() == Holder::Human => {}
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
                    let mix = MixView::of(&plan);
                    d.runner = Some(Runner::new(plan, at));
                    self.publish(|s| {
                        s.armed = Some(line);
                        s.mix = Some(mix);
                    });
                }
                Ok(Command::Load { deck, track, meant }) => {
                    let line = format!("{track} to deck {deck}");
                    // A mix armed into what this replaces has nothing left to
                    // mix in.
                    let replaced = |r: &mut Runner| r.plan.to_deck == deck && r.plan.to != track;
                    if let Some(mut r) = d.runner.take_if(replaced) {
                        let rested = r.rest(r.plan.from_deck, &mut self.hands);
                        self.send(&rested);
                        let freed = d.hold.release(|n| snap.deck(n).cloned());
                        self.press(freed);
                        self.publish(|s| {
                            s.armed = None;
                            s.mix = None;
                        });
                    }
                    // Heard by nobody, should the load start it: a mix opens its
                    // fader, and so does a start with nothing on air.
                    if self.mixes(d) {
                        self.put(&[(Knob::Fader(deck), 0.0)]);
                    }
                    d.load = Some(Load::new(deck, track, meant));
                    self.publish(|s| {
                        s.loading = Some(line);
                        s.failed = None;
                    });
                }
                Ok(Command::Tracks(t)) => d.tracks = t,
                Ok(Command::Hand(Holder::Human)) => {
                    // Theirs until somebody gives them back.
                    d.lent = None;
                    self.publish(|s| {
                        s.back_in_s = None;
                        s.lent = false;
                    });
                    self.let_go(d, &snap, beat);
                }
                Ok(Command::Hand(m)) => self.give(d, m, &snap),
                Ok(Command::Lend) => self.lend(d, &snap, beat, now, "asked for"),
                Ok(Command::Sample { slot, when }) => d.pending.push(Pending {
                    slot,
                    when,
                    from: beat.unwrap_or(0.0),
                }),
                Ok(Command::Start(deck)) => {
                    d.runner = None;
                    d.fresh = None;
                    // One the plan let go of had set, for its way in: it
                    // would play round and round.
                    if snap.deck(deck).is_some_and(|x| x.lamps.loop_active) {
                        self.press(vec![Button::Reloop(deck)]);
                    }
                    let rest = [Band::High, Band::Mid, Band::Low].map(|b| (Knob::Eq(deck, b), 0.5));
                    self.put(&rest);
                    self.put(&open(deck, None));
                    match d.opening.iter_mut().find(|(o, _)| o.deck == deck) {
                        Some((_, play)) => *play = true,
                        None => self.play(&snap, deck),
                    }
                    self.publish(|s| {
                        s.armed = None;
                        s.mix = None;
                    });
                }
                Ok(Command::Open { deck, bpm }) => {
                    d.opening.retain(|(o, _)| o.deck != deck);
                    d.opening.push((Own::new(deck, bpm, now), false));
                }
                Ok(Command::Last(track)) => d.last = Some(track),
                Ok(Command::Level(to)) => d.level = Some(to),
                Ok(Command::Press(b)) => self.send(&[Send::Press(b)]),
                Ok(Command::Pause) => self.halt(d, &snap, now),
                Ok(Command::Resume) => self.resume(d, &snap, now),
                Ok(Command::Stop) => self.stop(d, &snap, now),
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
        self.look_after(d, &snap, beat, now);

        // Before the plan: what both move is the plan's.
        let settled = d.settling.as_mut().and_then(|s| s.beat(&snap));
        if let (Some(s), Some(b)) = (d.settling.as_mut(), settled) {
            let sends = s.tick_at(b, self.lead_beats, &snap, &mut self.hands, now);
            if s.done() {
                d.settling = None;
            }
            self.send(&sends);
        } else {
            d.settling = None;
        }

        // A next that stops in its blend is started again: the song it takes
        // over from is on its way out.
        let zenj = self.hands.holder() == Holder::Zenj;
        let fallen = d.runner.as_mut().filter(|_| zenj);
        if let Some(n) = fallen.and_then(|r| r.fallen(&snap, now)) {
            let line = format!("deck {n} stopped in its blend: started again");
            self.events.push(Kind::Fault, line);
            self.press(vec![Button::Play(n)]);
        }
        let planned = d.runner.as_mut().and_then(|r| r.beat(&snap));
        if let (Some(r), Some(b)) = (d.runner.as_mut(), planned) {
            let sends = r.tick_at(b, self.lead_beats, &snap, &mut self.hands, now);
            self.send(&sends);
            if r.done() {
                let line = format!("{} → {} done", r.plan.from, r.plan.to);
                self.events.push(Kind::Transition, line);
                // What it mixed out of is spent: no next waits on its deck.
                let spent = r.plan.from_deck;
                d.runner = None;
                self.publish(|s| {
                    s.armed = None;
                    s.mix = None;
                    s.loaded.retain(|(n, _)| *n != spent);
                });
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
                    d.fresh = Some(Fresh::new(deck, now));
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

        self.keep_still(d, &snap, beat, now);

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

    /// The watchdog, once a bar, while ZenJ mixes; `last` while the set's
    /// last track is on air. Whether the next is late is published as it
    /// changes, and said: the brain recovers from it.
    fn bar(&mut self, snap: &Snapshot, tracks: &[(u8, Grid, u64)], armed: bool, last: bool) {
        let state = self.state.load_full();
        if state.holder != Holder::Zenj {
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

/// `steps`, the mixer eased from one's hands to the other's, run from beat
/// `at` of deck `air`; none when there is nothing to ease.
fn eased(steps: Vec<(f64, Move)>, at: f64, air: u8) -> Option<Runner> {
    let over = |(at, m): &(f64, Move)| match m {
        Move::Ramp { beats, .. } => at + beats,
        _ => *at,
    };
    let end = steps.iter().map(over).reduce(f64::max)?;
    let plan = Plan {
        from: TrackId("hand".into()),
        to: TrackId("hand".into()),
        from_deck: air,
        to_deck: 0,
        style: Style::Blend,
        start: at,
        end,
        steps: steps
            .into_iter()
            .map(|(at, act)| PlanStep { at, act })
            .collect(),
        why: "the mixer changing hands".into(),
    };
    Some(Runner::new(plan, at - 0.001))
}
