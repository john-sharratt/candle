//! The brain's key presses through the conductor: what the scenario's MIDI
//! hands press goes out on the virtual controller's port as it is pressed.

use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arc_swap::ArcSwap;
use rtrb::RingBuffer;

use super::{Command, Conductor, Doing, State};
use crate::control::{Button, Control};
use crate::deck::Snapshot;
use crate::events::Events;
use crate::hands::{Combos, Hands};
use crate::midi::{Map, Message, Sink};
use crate::mixer::Mixer;
use crate::rekordbox::spotify_log::Refusals;

/// A port that keeps what it is sent.
struct Kept(Arc<Mutex<Vec<Message>>>);

impl Sink for Kept {
    fn send(&mut self, messages: &[Message]) -> Result<(), String> {
        self.0.lock().unwrap().extend_from_slice(messages);
        Ok(())
    }
}

/// **A key the brain presses goes out as rekordbox's map has it**: the
/// browse keys and a load, each down then up, in the order pressed.
#[test]
fn a_key_the_brain_presses_goes_out() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("maps");
    let map = Map::load(&dir.join("rekordbox-7.yaml")).unwrap();
    let sent = Arc::new(Mutex::new(Vec::new()));
    let (commands, received) = mpsc::channel();
    let (_touch, touches) = RingBuffer::new(4);
    let mut c = Conductor {
        map: map.clone(),
        out: Some(Box::new(Kept(sent.clone()))),
        touches,
        commands: received,
        snapshot: Arc::new(ArcSwap::from_pointee(Snapshot::blind("none"))),
        browser: Arc::new(ArcSwap::from_pointee(None)),
        refusals: Refusals::of(&dir),
        state: Arc::new(ArcSwap::from_pointee(State::default())),
        events: Arc::new(Events::new()),
        hands: Hands::new(Combos::default()),
        lead_beats: 0.0,
        mixer: Arc::new(ArcSwap::from_pointee(Mixer::default())),
    };
    let keys = [Button::BrowseBack, Button::BrowseDown, Button::Load(2)];
    for b in keys {
        commands.send(Command::Press(b)).unwrap();
    }
    assert!(c.tick(&mut Doing::default(), Instant::now()));
    let want: Vec<Message> = keys
        .iter()
        .flat_map(|&b| map.press(Control::Button(b)).unwrap())
        .collect();
    assert_eq!(want.len(), 6);
    assert_eq!(*sent.lock().unwrap(), want);
}
