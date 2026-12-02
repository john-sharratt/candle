//! What rekordbox says of each deck back on the ZenJ port (§4.2): the lamps
//! and meters it lights on a controller, sent as MIDI. The ZenJ port is a
//! loopback, so what rekordbox sends out of "ZenJ" arrives in zenj on
//! "ZenJ send" — rekordbox's own word on whether a deck plays, loops, is
//! master or on air, which hot cues it has, and its level, without reading
//! its memory.
//!
//! Which message means what is the mapping file's: its output columns
//! (`maps/ZenJ.midi.csv`), read by [`Outputs::parse`], so the file rekordbox
//! is given and the decoding here cannot disagree.

use std::collections::HashMap;

use serde::Serialize;

use crate::midi::Message;

/// One deck as rekordbox lights it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Lamps {
    pub playing: bool,
    pub cue: bool,
    pub sync: bool,
    pub master: bool,
    pub loop_active: bool,
    pub quantize: bool,
    pub slip: bool,
    pub reverse: bool,
    pub key_lock: bool,
    pub key_sync: bool,
    pub headphone_cue: bool,
    pub fx: bool,
    /// Lit while the track is loaded and ready.
    pub loaded: bool,
    /// Lit while the track nears its end.
    pub end_warning: bool,
    pub on_air: bool,
    /// The channel's level meter, `0..=127`.
    pub level: u8,
    /// Which of hot cues 1–8 are set.
    pub hot_cues: [bool; 8],
    /// Each stem's lamp: vocal, instruments, bass, drums.
    pub stems: [bool; 4],
}

impl Lamps {
    /// Set the lamp `function` names to `value`: a note's velocity, or a
    /// controller's value.
    fn set(&mut self, function: &str, value: u8) {
        let on = value > 0;
        match function {
            "PlayingState" => self.playing = on,
            "Cue" => self.cue = on,
            "Sync" => self.sync = on,
            "Master" => self.master = on,
            "GetLoopActive" => self.loop_active = on,
            "Quantize" => self.quantize = on,
            "Slip" => self.slip = on,
            "Reverse" => self.reverse = on,
            "MasterTempo" => self.key_lock = on,
            "KeySync" => self.key_sync = on,
            "HeadphoneCue" => self.headphone_cue = on,
            "FX1-1On" | "FX2-1On" => self.fx = on,
            "LoadedIndicator" => self.loaded = on,
            "EndWarningIndicator" => self.end_warning = on,
            "OnAirIndicator" => self.on_air = on,
            "ChannelLevel" => self.level = value,
            "ActivePartVocal" => self.stems[0] = on,
            "ActivePartInst" => self.stems[1] = on,
            "ActivePartBass" => self.stems[2] = on,
            "ActivePartDrums" => self.stems[3] = on,
            other => {
                if let Some(n) = other
                    .strip_prefix("PAD")
                    .and_then(|p| p.strip_suffix("_HotCue"))
                    .and_then(|n| n.parse::<usize>().ok())
                    .filter(|n| (1..=8).contains(n))
                {
                    self.hot_cues[n - 1] = on;
                }
            }
        }
    }
}

/// Which deck a global row's lamp is on, by its function: the beat FX unit
/// of each deck.
fn deck_of_global(function: &str) -> Option<u8> {
    match function {
        "FX1-1On" => Some(1),
        "FX2-1On" => Some(2),
        _ => None,
    }
}

/// What each message rekordbox sends means: by its status and first data
/// byte (`0x90` for a note on or off on channel 0, `0xB0` for a
/// controller), the function and the deck, 1-based.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Outputs(HashMap<(u8, u8), (String, u8)>);

fn hex16(s: &str) -> Result<(u8, u8), String> {
    let v = u16::from_str_radix(s, 16).map_err(|_| format!("`{s}` is no MIDI code"))?;
    Ok(((v >> 8) as u8, (v & 0xFF) as u8))
}

impl Outputs {
    /// The output columns of the mapping file `csv`: a code sent on each
    /// deck's channel, a code of its own per deck, or one code for a deck
    /// its function names.
    pub fn parse(csv: &str) -> Result<Outputs, String> {
        let mut out = HashMap::new();
        for line in csv.lines().filter(|l| !l.starts_with(['@', '#', ','])) {
            let cols: Vec<&str> = line.trim_end_matches('\r').split(',').collect();
            if cols.len() < 13 {
                continue;
            }
            let function = cols[0].to_string();
            let decks: Vec<&str> = cols[9..13]
                .iter()
                .copied()
                .filter(|c| !c.is_empty())
                .collect();
            match (cols[8], decks.is_empty()) {
                ("", true) => {}
                ("", false) => {
                    for (i, code) in decks.iter().enumerate() {
                        out.insert(hex16(code)?, (function.clone(), i as u8 + 1));
                    }
                }
                (code, true) => {
                    if let Some(d) = deck_of_global(&function) {
                        out.insert(hex16(code)?, (function.clone(), d));
                    }
                }
                (code, false) => {
                    let (status, data) = hex16(code)?;
                    for (i, ch) in decks.iter().enumerate() {
                        let ch: u8 = ch
                            .parse()
                            .map_err(|_| format!("`{ch}` is no channel in `{line}`"))?;
                        out.insert((status | ch, data), (function.clone(), i as u8 + 1));
                    }
                }
            }
        }
        Ok(Outputs(out))
    }
}

/// Every deck's lamps, as rekordbox has said them so far.
#[derive(Debug, Clone, Default)]
pub struct Feedback {
    outputs: Outputs,
    pub decks: Vec<Lamps>,
}

impl Feedback {
    pub fn new(outputs: Outputs, decks: usize) -> Feedback {
        Feedback {
            outputs,
            decks: vec![Lamps::default(); decks],
        }
    }

    /// Take in one message rekordbox sent.
    pub fn hear(&mut self, m: &Message) {
        let (key, value) = match *m {
            Message::NoteOn {
                channel,
                note,
                velocity,
            } => ((0x90 | channel, note), velocity),
            Message::NoteOff { channel, note, .. } => ((0x90 | channel, note), 0),
            Message::Control {
                channel,
                control,
                value,
            } => ((0xB0 | channel, control), value),
            _ => return,
        };
        let Some((function, deck)) = self.outputs.0.get(&key) else {
            return;
        };
        if let Some(lamps) = self.decks.get_mut(*deck as usize - 1) {
            lamps.set(function, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn shipped() -> Feedback {
        let csv = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("maps")
                .join("ZenJ.midi.csv"),
        )
        .unwrap();
        Feedback::new(Outputs::parse(&csv).unwrap(), 2)
    }

    fn on(channel: u8, note: u8) -> Message {
        Message::NoteOn {
            channel,
            note,
            velocity: 0x7F,
        }
    }

    /// **Each lamp lands on its deck**: playing on deck 2's channel, a loop
    /// by deck 1's own code, deck 1's beat FX by its unit, a hot cue's pad,
    /// the level meter's value; a note off puts the lamp out.
    #[test]
    fn each_lamp_lands_on_its_deck() {
        let mut f = shipped();
        f.hear(&on(1, 0x6E));
        f.hear(&on(15, 0x04));
        f.hear(&on(0, 0x47));
        f.hear(&on(0, 0x32));
        f.hear(&on(1, 0x5C));
        f.hear(&Message::Control {
            channel: 0,
            control: 0x02,
            value: 96,
        });
        f.hear(&Message::Control {
            channel: 15,
            control: 0x0D,
            value: 127,
        });
        assert!(f.decks[1].playing && !f.decks[0].playing);
        assert!(f.decks[0].loop_active && !f.decks[1].loop_active);
        assert!(f.decks[0].fx);
        assert_eq!(
            f.decks[0].hot_cues,
            [false, false, true, false, false, false, false, false]
        );
        assert!(f.decks[1].master);
        assert_eq!(f.decks[0].level, 96);
        assert!(f.decks[1].on_air);

        f.hear(&Message::NoteOff {
            channel: 1,
            note: 0x6E,
            velocity: 0,
        });
        assert!(!f.decks[1].playing);
    }

    /// **What the file does not send back is ignored**: a message no output
    /// column names lights nothing.
    #[test]
    fn what_is_not_sent_back_lights_nothing() {
        let mut f = shipped();
        f.hear(&on(0, 0x0B));
        f.hear(&on(9, 0x00));
        assert_eq!(f.decks, vec![Lamps::default(); 2]);
    }

    #[test]
    fn a_broken_code_is_refused() {
        assert_eq!(
            Outputs::parse("Sync,Sync,Button,9058,0,1,,,ZZ58,0,1,,,,x\n").unwrap_err(),
            "`ZZ58` is no MIDI code"
        );
    }
}
