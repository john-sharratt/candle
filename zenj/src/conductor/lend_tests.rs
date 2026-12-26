//! The decks lent and given back through the conductor (§6.3): a touch in, and
//! who has them, what is walked and when they return out.

use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use rtrb::{Producer, RingBuffer};

use super::{Command, Conductor, Doing, State};
use crate::control::{Band, Button, Control, Knob};
use crate::deck::lamps::Lamps;
use crate::deck::memory::NOT_RUNNING;
use crate::deck::{Deck, Snapshot};
use crate::events::Events;
use crate::hands::{Combos, Hands, Holder};
use crate::midi::{Map, Message, Reading, Sink, Touch};
use crate::mixer::Mixer;
use crate::rekordbox::spotify_log::Refusals;

struct Dropped;

impl Sink for Dropped {
    fn send(&mut self, _: &[Message]) -> Result<(), String> {
        Ok(())
    }
}

/// A conductor with a deck playing, its clock and its beat moved by hand.
struct Desk {
    conductor: Conductor,
    doing: Doing,
    commands: Sender<Command>,
    touches: Producer<Touch>,
    snapshot: Arc<ArcSwap<Snapshot>>,
    now: Instant,
    beat: f64,
}

impl Desk {
    fn new() -> Desk {
        let (commands, received) = mpsc::channel();
        let (touches, heard) = RingBuffer::new(16);
        let snapshot = Arc::new(ArcSwap::from_pointee(Snapshot::blind("not read")));
        let combos = Combos {
            assist: Vec::new(),
            zenj: vec![Button::HotCue(2, 7).into(), Button::HotCue(2, 8).into()],
        };
        let conductor = Conductor {
            map: Map::hands(),
            out: Some(Box::new(Dropped)),
            touches: heard,
            commands: received,
            snapshot: snapshot.clone(),
            browser: Arc::new(ArcSwap::from_pointee(None)),
            refusals: Refusals::Said(Arc::new(Mutex::new(None))),
            state: Arc::new(ArcSwap::from_pointee(State::default())),
            events: Arc::new(Events::new()),
            hands: Hands::new(combos),
            cooldown: Duration::from_secs(60),
            lead_beats: 0.0,
            mixer: Arc::new(ArcSwap::from_pointee(Mixer::default())),
        };
        let mut desk = Desk {
            conductor,
            doing: Doing::default(),
            commands,
            touches,
            snapshot,
            now: Instant::now(),
            beat: 64.0,
        };
        desk.pass(0.0);
        desk
    }

    /// `seconds` with `snap` read, a tick every tenth.
    fn see(&mut self, snap: Snapshot, seconds: f64) {
        self.snapshot.store(Arc::new(snap));
        for _ in 0..=(seconds * 10.0).round() as u32 {
            self.now += Duration::from_millis(100);
            assert!(self.conductor.tick(&mut self.doing, self.now));
        }
    }

    /// `seconds` at 120 BPM, a tick every tenth.
    fn pass(&mut self, seconds: f64) {
        for _ in 0..=(seconds * 10.0).round() as u32 {
            self.now += Duration::from_millis(100);
            self.beat += 0.2;
            self.snapshot.store(Arc::new(Snapshot {
                decks: vec![Deck {
                    number: 1,
                    loaded: true,
                    song: None,
                    track: None,
                    bpm: 120.0,
                    position_ms: self.beat * 500.0,
                    beat: Some(self.beat),
                    playing: true,
                    looping: None,
                    lamps: Lamps::default(),
                }],
                master: Some(1),
                blind: None,
            }));
            assert!(self.conductor.tick(&mut self.doing, self.now));
        }
    }

    fn hand(&mut self, control: impl Into<Control>, reading: Reading) {
        let (control, at) = (control.into(), self.now);
        let touch = Touch {
            control,
            reading,
            at,
        };
        self.touches.push(touch).unwrap();
    }

    fn holder(&self) -> Holder {
        self.conductor.state.load().holder
    }

    fn back_in_s(&self) -> Option<u64> {
        self.conductor.state.load().back_in_s
    }

    fn at(&self, knob: Knob) -> Option<f32> {
        self.conductor.mixer.load().knob(knob)
    }
}

const BASS: Knob = Knob::Eq(1, Band::Low);

/// **A touch gives a person the decks, and a minute untouched gives them
/// back**, each touch beginning the minute again; the bass they left cut comes
/// back with ZenJ.
#[test]
fn a_touch_borrows_the_decks() {
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.hand(BASS, Reading::At(0.5));
    d.pass(5.0);
    assert_eq!(d.holder(), Holder::Zenj, "where a knob stands is no touch");
    d.hand(BASS, Reading::At(0.0));
    d.pass(0.0);
    assert_eq!(d.holder(), Holder::Human);
    d.pass(40.0);
    assert_eq!(d.at(BASS), Some(0.0), "left where they put it");
    d.hand(Button::Jog(1), Reading::Pressed);
    d.pass(55.0);
    assert_eq!(d.holder(), Holder::Human, "touched again since");
    assert!(d.back_in_s().is_some_and(|s| s <= 5));
    d.pass(6.0);
    assert_eq!((d.holder(), d.back_in_s()), (Holder::Zenj, None));
    d.pass(3.0);
    assert_eq!(d.at(BASS), Some(0.5));
}

/// **Decks asked for by name are kept**, and are ZenJ's again only when it is
/// asked for; the same word ends a loan.
#[test]
fn decks_asked_for_by_name_are_kept() {
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.commands.send(Command::Lend).unwrap();
    d.pass(5.0);
    assert!(d.back_in_s().is_some());
    d.commands.send(Command::Hand(Holder::Human)).unwrap();
    d.pass(200.0);
    assert_eq!((d.holder(), d.back_in_s()), (Holder::Human, None));
    d.hand(Button::Jog(1), Reading::Pressed);
    d.pass(200.0);
    assert_eq!(d.holder(), Holder::Human, "a touch lends what is theirs");
}

/// **A hand on a fader that sits down does not silence the room**, nor is it
/// fought: the fader it is on goes where the hand puts it.
#[test]
fn a_hand_is_neither_fought_nor_a_silence() {
    let mut d = Desk::new();
    d.hand(Knob::Fader(1), Reading::At(0.0));
    d.hand(Knob::Filter(1), Reading::At(0.5));
    d.pass(0.0);
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.pass(0.0);
    d.conductor
        .put(&[(Knob::Fader(1), 1.0), (Knob::Filter(1), 0.9)]);
    d.hand(Button::Jog(1), Reading::Pressed);
    d.pass(0.5);
    let walked = d.at(Knob::Filter(1)).unwrap();
    assert!(walked < 0.9 && walked > 0.5, "on its way: {walked}");
    d.hand(Knob::Filter(1), Reading::At(0.7));
    d.pass(5.0);
    assert_eq!(d.at(Knob::Filter(1)), Some(0.7));
    assert_eq!(d.at(Knob::Fader(1)), Some(1.0), "still heard");
}

/// rekordbox just opened, one deck and nothing on it.
fn opened() -> Snapshot {
    Snapshot {
        decks: vec![Deck {
            number: 1,
            loaded: false,
            song: None,
            track: None,
            bpm: 0.0,
            position_ms: 0.0,
            beat: None,
            playing: false,
            looping: None,
            lamps: Lamps::default(),
        }],
        master: None,
        blind: None,
    }
}

/// **The FLX4 answering rekordbox as it opens is no hand**; one on it later
/// is, and with every deck empty ZenJ has them back all the same.
#[test]
fn the_controllers_answer_to_rekordbox_is_no_touch() {
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.see(Snapshot::blind("not running"), 5.0);
    d.hand(Control::Unnamed, Reading::Pressed);
    d.see(Snapshot::blind("not running"), 1.0);
    d.see(opened(), 9.0);
    d.hand(Control::Unnamed, Reading::Pressed);
    d.see(opened(), 15.0);
    assert_eq!(d.holder(), Holder::Zenj);
    d.hand(Control::Unnamed, Reading::Pressed);
    d.see(opened(), 50.0);
    assert_eq!(d.holder(), Holder::Human);
    d.see(opened(), 11.0);
    assert_eq!(d.holder(), Holder::Zenj);
}

/// **Nor is what it says as rekordbox closes**: ZenJ has the decks again the
/// moment rekordbox is gone. A person who had them a while keeps them, and one
/// out of sight a moment is not gone.
#[test]
fn the_controllers_parting_word_is_no_touch() {
    let gone = || Snapshot::blind(NOT_RUNNING);
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.pass(1.0);
    d.hand(Control::Unnamed, Reading::Pressed);
    d.pass(3.0);
    assert_eq!(d.holder(), Holder::Human);
    d.see(Snapshot::blind("a tempo of 0"), 0.5);
    assert_eq!(d.holder(), Holder::Human);
    d.see(gone(), 0.1);
    assert_eq!(d.holder(), Holder::Zenj);

    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.pass(1.0);
    d.hand(Button::Jog(1), Reading::Pressed);
    d.pass(25.0);
    // It stops its decks before it goes: nobody's silence.
    let mut stopped = (**d.snapshot.load()).clone();
    stopped.decks[0].playing = false;
    d.see(stopped, 1.0);
    d.see(gone(), 1.0);
    assert_eq!(d.holder(), Holder::Human);
    assert!(d.conductor.state.load().lent);
    d.see(gone(), 40.0);
    assert_eq!(d.holder(), Holder::Zenj);
}

/// **The pads give the decks straight back**, though the first of them was a
/// touch.
#[test]
fn the_pads_give_them_straight_back() {
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.hand(Button::Jog(1), Reading::Pressed);
    d.pass(10.0);
    d.hand(Button::HotCue(2, 7), Reading::Pressed);
    d.hand(Button::HotCue(2, 8), Reading::Pressed);
    d.pass(0.0);
    assert_eq!((d.holder(), d.back_in_s()), (Holder::Zenj, None));
}
