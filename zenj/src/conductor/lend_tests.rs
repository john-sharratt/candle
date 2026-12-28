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

/// A port that keeps what it is sent.
struct Kept(Arc<Mutex<Vec<Message>>>);

impl Sink for Kept {
    fn send(&mut self, messages: &[Message]) -> Result<(), String> {
        self.0.lock().unwrap().extend_from_slice(messages);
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

/// **A volume turned borrows nothing**: ZenJ has the decks still, the knob
/// where the hand left it; turned while they are a person's, it is a hand at
/// work.
#[test]
fn a_volume_turned_borrows_nothing() {
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.pass(1.0);
    for k in [Knob::Fader(1), Knob::Trim(1)] {
        for at in [0.9, 0.7, 0.6] {
            d.hand(k, Reading::At(at));
        }
        d.pass(5.0);
        assert_eq!(d.holder(), Holder::Zenj, "{k:?}");
        assert_eq!(d.at(k), Some(0.6));
        assert_eq!(d.conductor.hands.held(k), Some(0.6));
    }
    d.hand(Control::Volume, Reading::Pressed);
    d.pass(5.0);
    assert_eq!(d.holder(), Holder::Zenj);

    d.hand(Button::Jog(1), Reading::Pressed);
    d.pass(50.0);
    d.hand(Knob::Fader(1), Reading::At(0.8));
    d.pass(50.0);
    assert_eq!(d.holder(), Holder::Human, "at work");
    d.pass(11.0);
    assert_eq!(d.holder(), Holder::Zenj);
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
    d.hand(Control::Unnamed(6, 0x41), Reading::Pressed);
    d.see(Snapshot::blind("not running"), 1.0);
    d.see(opened(), 9.0);
    d.hand(Control::Unnamed(6, 0x41), Reading::Pressed);
    d.see(opened(), 15.0);
    assert_eq!(d.holder(), Holder::Zenj);
    d.hand(Control::Unnamed(6, 0x41), Reading::Pressed);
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
    d.hand(Control::Unnamed(6, 0x41), Reading::Pressed);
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
    d.see(gone(), 1.0);
    assert_eq!(d.holder(), Holder::Human);
    assert!(d.conductor.state.load().lent);
    d.see(gone(), 40.0);
    assert_eq!(d.holder(), Holder::Zenj);
}

/// **A deck started with nothing on air leaves the loop it waited in**, set
/// for the way in of a blend that was let go of; one in no loop is only
/// started.
#[test]
fn a_deck_started_leaves_its_loop() {
    for (looped, presses) in [
        (true, [Button::Reloop(1), Button::Play(1)].as_slice()),
        (false, &[Button::Play(1)]),
    ] {
        let mut d = Desk::new();
        d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
        d.pass(1.0);
        let mut waiting = (**d.snapshot.load()).clone();
        waiting.decks[0].playing = false;
        waiting.decks[0].lamps.loop_active = looped;
        d.see(waiting.clone(), 0.5);
        let sent = Arc::new(Mutex::new(Vec::new()));
        d.conductor.out = Some(Box::new(Kept(sent.clone())));
        d.commands.send(Command::Start(1)).unwrap();
        d.see(waiting, 0.0);
        let map = Map::hands();
        let want: Vec<Message> = presses
            .iter()
            .flat_map(|&b| map.press(Control::Button(b)).unwrap())
            .collect();
        sent.lock()
            .unwrap()
            .retain(|m| !matches!(m, Message::Control { .. }));
        assert_eq!(*sent.lock().unwrap(), want);
    }
}

/// **Asked to stop, the deck that plays is stopped at once and the decks are
/// a person's for good**, lent before or not. Asked twice before the deck
/// shows it, play is pressed once: a second press would start it again.
#[test]
fn a_stop_asked_for_stops_the_music_once() {
    for lent in [false, true] {
        let mut d = Desk::new();
        d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
        d.pass(1.0);
        if lent {
            d.commands.send(Command::Lend).unwrap();
            d.pass(1.0);
        }
        let sent = Arc::new(Mutex::new(Vec::new()));
        d.conductor.out = Some(Box::new(Kept(sent.clone())));
        d.commands.send(Command::Stop).unwrap();
        d.pass(0.0);
        d.commands.send(Command::Stop).unwrap();
        d.pass(0.0);
        let play = Map::hands().press(Control::Button(Button::Play(1)));
        assert_eq!(*sent.lock().unwrap(), play.unwrap(), "{lent}");
        let mut stopped = (**d.snapshot.load()).clone();
        stopped.decks[0].playing = false;
        d.see(stopped, 90.0);
        assert_eq!((d.holder(), d.back_in_s()), (Holder::Human, None));
        d.commands.send(Command::Stop).unwrap();
        d.pass(90.0);
        assert_eq!(d.holder(), Holder::Human, "nobody gave them back");
    }
}

/// **Music stopped by hand pauses ZenJ until play is pressed**, its hold on
/// the mixer kept and nothing on it moved; a jog touched with it makes the
/// decks a person's for the minute.
#[test]
fn a_stop_pauses_until_play() {
    for jog in [false, true] {
        let mut d = Desk::new();
        d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
        d.pass(1.0);
        d.conductor.put(&[(BASS, 0.2)]);
        d.hand(Button::Play(1), Reading::Pressed);
        d.pass(0.1);
        let mut stopped = (**d.snapshot.load()).clone();
        stopped.decks[0].playing = false;
        d.see(stopped, 600.0);
        assert_eq!((d.holder(), d.back_in_s()), (Holder::Human, None));
        assert_eq!(d.at(BASS), Some(0.2), "not walked");
        d.hand(Button::Play(1), Reading::Pressed);
        d.pass(0.1);
        assert_eq!(d.holder(), Holder::Human, "until the deck answers");
        if jog {
            d.hand(Button::Jog(1), Reading::Pressed);
            d.pass(58.0);
            assert_eq!(d.holder(), Holder::Human);
            d.pass(2.0);
        }
        d.pass(1.0);
        assert_eq!(d.holder(), Holder::Zenj, "{jog}");
        d.pass(3.0);
        assert_eq!(d.at(BASS), Some(0.5), "and settles the mixer");
    }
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

/// **A pause asked for holds until it is asked to go on**, however long: each
/// is one press however often it is asked, and ZenJ has the decks back at once
/// after.
#[test]
fn a_pause_asked_for_goes_on_when_asked() {
    let mut d = Desk::new();
    d.commands.send(Command::Hand(Holder::Zenj)).unwrap();
    d.pass(1.0);
    let sent = Arc::new(Mutex::new(Vec::new()));
    d.conductor.out = Some(Box::new(Kept(sent.clone())));
    d.commands.send(Command::Pause).unwrap();
    d.commands.send(Command::Pause).unwrap();
    d.pass(0.0);
    let play = Map::hands()
        .press(Control::Button(Button::Play(1)))
        .unwrap();
    assert_eq!(*sent.lock().unwrap(), play);
    let mut stopped = (**d.snapshot.load()).clone();
    stopped.decks[0].playing = false;
    d.see(stopped, 600.0);
    assert_eq!((d.holder(), d.back_in_s()), (Holder::Human, None));
    sent.lock().unwrap().clear();
    d.commands.send(Command::Resume).unwrap();
    d.commands.send(Command::Resume).unwrap();
    let still = (**d.snapshot.load()).clone();
    d.see(still, 0.0);
    assert_eq!(*sent.lock().unwrap(), play);
    d.pass(2.0);
    assert_eq!(d.holder(), Holder::Zenj);
}
