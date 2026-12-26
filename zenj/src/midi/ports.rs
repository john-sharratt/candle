//! The two MIDI ports: the FLX4's, observed — Windows MIDI Services lets any
//! number of applications open it beside rekordbox (§6.3) — and the virtual
//! controller's, which rekordbox has learned and ZenJ drives.
//!
//! Each opens by a part of its name, so a port renumbered after a replug is
//! still found.

use std::sync::{Arc, Mutex};
use std::time::Instant;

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

/// Whether `m` is a hand on the controller, whatever it is on: a button
/// pressed, a knob turned.
fn by_hand(m: &Message) -> bool {
    match m {
        Message::NoteOn { velocity, .. } => *velocity > 0,
        Message::Control { .. } => true,
        _ => false,
    }
}

/// The FLX4, observed: every message decoded through `map` and each control
/// it names pushed to `touches`, and one it does not name as a hand on an
/// unnamed one. A full queue drops the touch: the hands' reader is behind, and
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
                    let unnamed = || by_hand(m).then_some((Control::Unnamed, Reading::Pressed));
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
        assert!(by_hand(&note(127)));
        assert!(!by_hand(&note(0)));
        let (channel, control, value) = (6, 0x40, 1);
        assert!(by_hand(&Message::Control {
            channel,
            control,
            value
        }));
        let (program, note, velocity) = (0, 0x41, 0);
        assert!(!by_hand(&Message::Program { channel, program }));
        assert!(!by_hand(&Message::NoteOff {
            channel,
            note,
            velocity
        }));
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
