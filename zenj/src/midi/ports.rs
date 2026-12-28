//! The two MIDI ports: the FLX4's, observed — Windows MIDI Services lets any
//! number of applications open it beside rekordbox (§6.3) — and the virtual
//! controller's, which rekordbox has learned and ZenJ drives.
//!
//! Each opens by a part of its name, so a port renumbered after a replug is
//! still found.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use midir::{MidiInput, MidiInputConnection, MidiOutput, MidiOutputConnection};
use rtrb::Producer;

use super::map::{Map, Reading};
use super::wire::{Decoder, Message};
use crate::control::Control;
use crate::deck::lamps::Feedback;

/// One control a person touched, as the FLX4 said it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Touch {
    pub control: Control,
    pub reading: Reading,
    pub at: Instant,
}

/// The port named `part` among `names`, else the first whose name contains
/// it, ignoring case: "ZenJ" is the port of that name, not "ZenJ send".
pub fn find(names: &[String], part: &str) -> Option<usize> {
    let part = part.to_ascii_lowercase();
    let lower: Vec<String> = names.iter().map(|n| n.to_ascii_lowercase()).collect();
    lower
        .iter()
        .position(|n| *n == part)
        .or_else(|| lower.iter().position(|n| n.contains(&part)))
}

/// Every message arriving on the input port `part`, as raw bytes, pushed
/// to `heard` until the answer is dropped.
pub fn listen(
    part: &str,
    heard: std::sync::mpsc::Sender<Vec<u8>>,
) -> Result<MidiInputConnection<()>, String> {
    let mut input = MidiInput::new("zenj-listen").map_err(|e| e.to_string())?;
    input.ignore(midir::Ignore::None);
    let ports = input.ports();
    let names: Vec<String> = ports
        .iter()
        .map(|p| input.port_name(p).unwrap_or_default())
        .collect();
    let i = find(&names, part)
        .ok_or_else(|| format!("no MIDI input named like `{part}` among {names:?}"))?;
    input
        .connect(
            &ports[i],
            "zenj-listen",
            move |_stamp, bytes, _| {
                let _ = heard.send(bytes.to_vec());
            },
            (),
        )
        .map_err(|e| e.to_string())
}

/// Every MIDI input port's name, in the order midir lists them.
pub fn input_names() -> Result<Vec<String>, String> {
    let input = MidiInput::new("zenj-list").map_err(|e| e.to_string())?;
    Ok(input
        .ports()
        .iter()
        .map(|p| input.port_name(p).unwrap_or_default())
        .collect())
}

/// Every MIDI output port's name.
pub fn output_names() -> Result<Vec<String>, String> {
    let output = MidiOutput::new("zenj-list").map_err(|e| e.to_string())?;
    Ok(output
        .ports()
        .iter()
        .map(|p| output.port_name(p).unwrap_or_default())
        .collect())
}

/// The channel of the FLX4's mixer.
const MIXER: u8 = 6;
/// The first CC past those of the knobs that hold a position, each an MSB
/// below 0x20 and its LSB 0x20 above it: the browse knob's turning is there.
const TURNING: u8 = 0x40;

/// What a hand is on that no map names, if `m` is one's doing at all: a
/// button pressed, or a knob turned. The mixer's knobs a map does not name
/// are the volumes — the master's, the headphones' and their mix.
fn by_hand(m: &Message) -> Option<Control> {
    match *m {
        Message::NoteOn {
            channel,
            note,
            velocity,
        } => (velocity > 0).then_some(Control::Unnamed(channel, note)),
        Message::Control {
            channel, control, ..
        } => Some(match channel == MIXER && control < TURNING {
            true => Control::Volume,
            false => Control::Unnamed(channel, control),
        }),
        _ => None,
    }
}

/// How many times in [`TURNED_IN`] a control no map names speaks before a hand
/// is turning it: a jog the bass shakes or a knob between two readings says a
/// word or two by itself, and a hand on either says dozens.
const TURNS: usize = 5;
const TURNED_IN: Duration = Duration::from_secs(2);

/// The turnings of controls no map names, each since when it was last heard.
#[derive(Default)]
struct Turning(HashMap<(u8, u8), VecDeque<Instant>>);

impl Turning {
    /// Whether `m`, heard at `now`, may be a hand's: all but a turning too
    /// slight to be one.
    fn is_hand(&mut self, m: &Message, now: Instant) -> bool {
        let Message::Control {
            channel, control, ..
        } = *m
        else {
            return true;
        };
        let heard = self.0.entry((channel, control)).or_default();
        heard.push_back(now);
        while heard.front().is_some_and(|t| now - *t > TURNED_IN) {
            heard.pop_front();
        }
        heard.len() >= TURNS
    }
}

/// The FLX4, observed: every message decoded through `map` and each control
/// it names pushed to `touches`, and one it does not name as a hand on an
/// unnamed one ([`by_hand`]), once it is turned enough to be one
/// ([`Turning`]). A full queue drops the touch: the hands' reader is behind, and
/// the next touch says where the control is.
pub fn observe(
    mut map: Map,
    mut touches: Producer<Touch>,
) -> Result<MidiInputConnection<()>, String> {
    let mut input = MidiInput::new("zenj-flx4").map_err(|e| e.to_string())?;
    input.ignore(midir::Ignore::None);
    let ports = input.ports();
    let names: Vec<String> = ports
        .iter()
        .map(|p| input.port_name(p).unwrap_or_default())
        .collect();
    let i = find(&names, &map.port)
        .ok_or_else(|| format!("no MIDI input named like `{}` among {names:?}", map.port))?;
    let mut decoder = Decoder::new();
    let mut out = Vec::new();
    let mut turning = Turning::default();
    input
        .connect(
            &ports[i],
            "zenj-observe",
            move |_stamp, bytes, _| {
                out.clear();
                for &b in bytes {
                    decoder.push(b, &mut out);
                }
                for m in &out {
                    let named = map.decode(m);
                    let unnamed = || {
                        let hand = by_hand(m)?;
                        let turned = turning.is_hand(m, Instant::now());
                        turned.then_some((hand, Reading::Pressed))
                    };
                    if let Some((control, reading)) = named.or_else(unnamed) {
                        let _ = touches.push(Touch {
                            control,
                            reading,
                            at: Instant::now(),
                        });
                    }
                }
            },
            (),
        )
        .map_err(|e| e.to_string())
}

/// What rekordbox sends back on the input port `part` — its lamps and meters
/// for the ZenJ port — decoded into `feedback` until the answer is dropped.
pub fn hear(part: &str, feedback: Arc<Mutex<Feedback>>) -> Result<MidiInputConnection<()>, String> {
    let mut input = MidiInput::new("zenj-lamps").map_err(|e| e.to_string())?;
    input.ignore(midir::Ignore::None);
    let ports = input.ports();
    let names: Vec<String> = ports
        .iter()
        .map(|p| input.port_name(p).unwrap_or_default())
        .collect();
    let i = find(&names, part)
        .ok_or_else(|| format!("no MIDI input named like `{part}` among {names:?}"))?;
    let mut decoder = Decoder::new();
    let mut out = Vec::new();
    input
        .connect(
            &ports[i],
            "zenj-lamps",
            move |_stamp, bytes, _| {
                out.clear();
                for &b in bytes {
                    decoder.push(b, &mut out);
                }
                let mut f = feedback.lock().unwrap_or_else(|e| e.into_inner());
                for m in &out {
                    f.hear(m);
                }
            },
            (),
        )
        .map_err(|e| e.to_string())
}

/// The virtual controller's port, open for sending.
pub struct Out {
    conn: MidiOutputConnection,
}

impl Out {
    /// The output port whose name contains `part`.
    pub fn open(part: &str) -> Result<Out, String> {
        let output = MidiOutput::new("zenj-hands").map_err(|e| e.to_string())?;
        let ports = output.ports();
        let names: Vec<String> = ports
            .iter()
            .map(|p| output.port_name(p).unwrap_or_default())
            .collect();
        let i = find(&names, part)
            .ok_or_else(|| format!("no MIDI output named like `{part}` among {names:?}"))?;
        let conn = output
            .connect(&ports[i], "zenj-hands")
            .map_err(|e| e.to_string())?;
        Ok(Out { conn })
    }

    pub fn send(&mut self, messages: &[Message]) -> Result<(), String> {
        for m in messages {
            self.conn.send(&m.encode()).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A press or a turn is a hand's**, whatever its control; a release and
    /// the controller's own chatter are not.
    #[test]
    fn a_press_or_a_turn_is_a_hands() {
        let note = |velocity| Message::NoteOn {
            channel: 6,
            note: 0x41,
            velocity,
        };
        assert_eq!(by_hand(&note(127)), Some(Control::Unnamed(6, 0x41)));
        assert_eq!(by_hand(&note(0)), None);
        let (channel, program, note, velocity) = (6, 0, 0x41, 0);
        assert_eq!(by_hand(&Message::Program { channel, program }), None);
        let off = Message::NoteOff {
            channel,
            note,
            velocity,
        };
        assert_eq!(by_hand(&off), None);
    }

    /// **The mixer's knobs no map names are its volumes**: the headphones'
    /// mix, both its bytes, and no browse knob, jog or beat FX.
    #[test]
    fn a_volume_is_told_from_a_turn() {
        let turn = |channel, control| {
            let value = 1;
            by_hand(&Message::Control {
                channel,
                control,
                value,
            })
        };
        assert_eq!(turn(6, 0x0C), Some(Control::Volume));
        assert_eq!(turn(6, 0x2C), Some(Control::Volume));
        let unnamed = |channel, n| Some(Control::Unnamed(channel, n));
        assert_eq!(turn(6, 0x40), unnamed(6, 0x40), "the browse knob");
        assert_eq!(turn(6, 0x64), unnamed(6, 0x64), "with shift");
        assert_eq!(turn(0, 0x22), unnamed(0, 0x22), "a jog");
        assert_eq!(turn(4, 0x02), unnamed(4, 0x02), "the beat FX");
    }

    /// **A twitch is no hand**: a control no map names is a hand's from its
    /// fifth word in two seconds, each control counted by itself; a press is
    /// one at once.
    #[test]
    fn a_twitch_is_no_hand() {
        let mut turning = Turning::default();
        let t = Instant::now();
        let mut hand = |channel, ms| {
            let m = Message::Control {
                channel,
                control: 0x22,
                value: 1,
            };
            turning.is_hand(&m, t + Duration::from_millis(ms))
        };
        assert_eq!([0, 100, 200, 300].map(|ms| hand(0, ms)), [false; 4]);
        assert!(!hand(1, 350), "the other jog");
        assert!(hand(0, 400));
        assert!(!hand(0, 5_000), "a word alone, later");
        let press = Message::NoteOn {
            channel: 6,
            note: 0x41,
            velocity: 127,
        };
        assert!(Turning::default().is_hand(&press, t));
    }

    #[test]
    fn a_port_is_found_by_a_part_of_its_name() {
        let names = vec![
            "Microsoft GS Wavetable Synth".to_string(),
            "DDJ-FLX4".to_string(),
            "ZenJ send".to_string(),
            "ZenJ".to_string(),
        ];
        assert_eq!(find(&names, "ddj-flx4"), Some(1));
        assert_eq!(find(&names, "zenj"), Some(3));
        assert_eq!(find(&names, "ZenJ send"), Some(2));
        assert_eq!(find(&names, "wavetable"), Some(0));
        assert_eq!(find(&names, "launchpad"), None);
    }
}
