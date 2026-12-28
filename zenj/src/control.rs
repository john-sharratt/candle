//! Every control ZenJ names, on the FLX4 and on the virtual controller alike:
//! the faders and knobs, which hold a position, and the buttons, which are
//! pressed. One vocabulary for the maps (`midi::map`), the observed hands
//! (`hands`), the conductor, and the plans it runs.
//!
//! A control is written `deck1.fader`, `mixer.crossfader`, `browser.load2`,
//! `sampler.3`.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// An EQ band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Band {
    High,
    Mid,
    Low,
}

/// A control that holds a position, `0..=1` (a centred knob rests at 0.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Knob {
    Fader(u8),
    Trim(u8),
    Eq(u8, Band),
    /// The deck's colour filter (the FLX4's Smart CFX knob).
    Filter(u8),
    Tempo(u8),
    Crossfader,
    FxLevel,
    /// The sampler's output level.
    SamplerVolume,
}

/// A control that is pressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Button {
    Play(u8),
    Cue(u8),
    Sync(u8),
    /// Touching the jog wheel's top.
    Jog(u8),
    /// Hot cue pad 1–8 on a deck.
    HotCue(u8, u8),
    LoopIn(u8),
    LoopOut(u8),
    /// A four-beat auto loop on, or off when one is running.
    AutoLoop(u8),
    /// The beat FX on a deck's channel.
    Fx(u8),
    /// The browser's selected row, loaded to a deck.
    Load(u8),
    BrowseUp,
    BrowseDown,
    /// A sampler slot, 1–16.
    Sampler(u8),
    /// Automix started, or stopped when it runs.
    Automix,
    /// The deck made the tempo master.
    Master(u8),
    /// Back to the track's start.
    JumpToStart(u8),
    /// The last loop played again, or left.
    Reloop(u8),
    /// The loop held, or let go of, without leaving the track.
    ActiveLoop(u8),
    LoopHalf(u8),
    LoopDouble(u8),
    /// The loop moved a loop's length back, or forward.
    LoopLeft(u8),
    LoopRight(u8),
    Quantize(u8),
    Slip(u8),
    Reverse(u8),
    /// Master tempo: the key held while the tempo moves.
    KeyLock(u8),
    KeySync(u8),
    KeyReset(u8),
    /// The key a semitone up, or down.
    SemitoneUp(u8),
    SemitoneDown(u8),
    TempoReset(u8),
    /// Back, or forward, by one of [`JUMPS`].
    JumpBack(u8, u8),
    JumpForward(u8, u8),
    /// The previous track of the list loaded, or the next.
    TrackPrev(u8),
    TrackNext(u8),
    /// The deck in the headphones.
    HeadphoneCue(u8),
    /// The deck's tempo a step up, or down: what a tempo ride presses.
    TempoUp(u8),
    TempoDown(u8),
    /// One of the deck's stems — its vocal, its instruments, its bass, its
    /// drums — muted, or back. rekordbox separates none of a track it streams
    /// from Spotify.
    StemVocal(u8),
    StemInst(u8),
    StemBass(u8),
    StemDrums(u8),
    /// The browser into the folder selected, or back out.
    BrowseForward,
    BrowseBack,
    /// The beat FX unit's next effect, and its beat up or down.
    FxSelect,
    FxBeatUp,
    FxBeatDown,
}

/// The beats of rekordbox's beat jumps ZenJ presses, longest first.
pub const JUMPS: [u8; 3] = [16, 4, 1];

/// Any control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Control {
    Knob(Knob),
    Button(Button),
    /// One of the FLX4's no map names — the browse knob, the jog's turning,
    /// shift — of which only that a hand is on it is known, and what the
    /// controller calls it: its MIDI channel, and its note's or CC's number.
    Unnamed(u8, u8),
    /// One of the FLX4's own volumes — the master's, the headphones' — which
    /// no map names.
    Volume,
}

impl Control {
    /// Whether it says only how loud something is: a fader, a trim, the
    /// master, the headphones. Turned, it takes the decks from nobody (§6.3).
    pub fn is_volume(self) -> bool {
        matches!(
            self,
            Control::Volume | Control::Knob(Knob::Fader(_) | Knob::Trim(_))
        )
    }
}

impl Knob {
    /// Where the knob rests: faders down, knobs centred, the crossfader in
    /// the middle.
    pub fn rest(self) -> f32 {
        match self {
            Knob::Fader(_) | Knob::FxLevel => 0.0,
            _ => 0.5,
        }
    }

    /// The deck a knob is on; `None` for the mixer's own.
    pub fn deck(self) -> Option<u8> {
        match self {
            Knob::Fader(d) | Knob::Trim(d) | Knob::Eq(d, _) | Knob::Filter(d) | Knob::Tempo(d) => {
                Some(d)
            }
            Knob::Crossfader | Knob::FxLevel | Knob::SamplerVolume => None,
        }
    }
}

impl Button {
    /// The deck a button is on; `None` for the browser's, the sampler's and
    /// Automix.
    pub fn deck(self) -> Option<u8> {
        match self {
            Button::Play(d)
            | Button::Cue(d)
            | Button::Sync(d)
            | Button::Jog(d)
            | Button::HotCue(d, _)
            | Button::LoopIn(d)
            | Button::LoopOut(d)
            | Button::AutoLoop(d)
            | Button::Fx(d)
            | Button::Load(d)
            | Button::Master(d)
            | Button::JumpToStart(d)
            | Button::Reloop(d)
            | Button::ActiveLoop(d)
            | Button::LoopHalf(d)
            | Button::LoopDouble(d)
            | Button::LoopLeft(d)
            | Button::LoopRight(d)
            | Button::Quantize(d)
            | Button::Slip(d)
            | Button::Reverse(d)
            | Button::KeyLock(d)
            | Button::KeySync(d)
            | Button::KeyReset(d)
            | Button::SemitoneUp(d)
            | Button::SemitoneDown(d)
            | Button::TempoReset(d)
            | Button::JumpBack(d, _)
            | Button::JumpForward(d, _)
            | Button::TrackPrev(d)
            | Button::TrackNext(d)
            | Button::HeadphoneCue(d)
            | Button::TempoUp(d)
            | Button::TempoDown(d)
            | Button::StemVocal(d)
            | Button::StemInst(d)
            | Button::StemBass(d)
            | Button::StemDrums(d) => Some(d),
            Button::BrowseUp
            | Button::BrowseDown
            | Button::BrowseForward
            | Button::BrowseBack
            | Button::Sampler(_)
            | Button::Automix
            | Button::FxSelect
            | Button::FxBeatUp
            | Button::FxBeatDown => None,
        }
    }
}

fn band_name(b: Band) -> &'static str {
    match b {
        Band::High => "high",
        Band::Mid => "mid",
        Band::Low => "low",
    }
}

impl fmt::Display for Control {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Control::Unnamed(channel, n) => {
                write!(f, "a control no map names (channel {channel}, {n:#04x})")
            }
            Control::Volume => f.write_str("a volume no map names"),
            Control::Knob(k) => match k {
                Knob::Fader(d) => write!(f, "deck{d}.fader"),
                Knob::Trim(d) => write!(f, "deck{d}.trim"),
                Knob::Eq(d, b) => write!(f, "deck{d}.eq_{}", band_name(b)),
                Knob::Filter(d) => write!(f, "deck{d}.filter"),
                Knob::Tempo(d) => write!(f, "deck{d}.tempo"),
                Knob::Crossfader => f.write_str("mixer.crossfader"),
                Knob::FxLevel => f.write_str("mixer.fx_level"),
                Knob::SamplerVolume => f.write_str("sampler.volume"),
            },
            Control::Button(b) => match b {
                Button::Play(d) => write!(f, "deck{d}.play"),
                Button::Cue(d) => write!(f, "deck{d}.cue"),
                Button::Sync(d) => write!(f, "deck{d}.sync"),
                Button::Jog(d) => write!(f, "deck{d}.jog"),
                Button::HotCue(d, n) => write!(f, "deck{d}.hotcue{n}"),
                Button::LoopIn(d) => write!(f, "deck{d}.loop_in"),
                Button::LoopOut(d) => write!(f, "deck{d}.loop_out"),
                Button::AutoLoop(d) => write!(f, "deck{d}.auto_loop"),
                Button::Fx(d) => write!(f, "deck{d}.fx"),
                Button::Load(d) => write!(f, "browser.load{d}"),
                Button::BrowseUp => f.write_str("browser.up"),
                Button::BrowseDown => f.write_str("browser.down"),
                Button::Sampler(n) => write!(f, "sampler.{n}"),
                Button::Automix => f.write_str("mixer.automix"),
                Button::BrowseForward => f.write_str("browser.forward"),
                Button::BrowseBack => f.write_str("browser.back"),
                Button::FxSelect => f.write_str("fx.select"),
                Button::FxBeatUp => f.write_str("fx.beat_up"),
                Button::FxBeatDown => f.write_str("fx.beat_down"),
                // The deck's further buttons, by the name each goes by.
                other => match (other.deck(), deck_button_name(other)) {
                    (Some(d), Some(name)) => write!(f, "deck{d}.{name}"),
                    _ => write!(f, "{other:?}"),
                },
            },
        }
    }
}

/// A deck's button, made for deck `n`.
type DeckButton = fn(u8) -> Button;

/// The name each of a deck's further buttons goes by after `deckN.`.
const DECK_BUTTONS: [(&str, DeckButton); 32] = [
    ("master", Button::Master),
    ("jump_start", Button::JumpToStart),
    ("reloop", Button::Reloop),
    ("active_loop", Button::ActiveLoop),
    ("loop_half", Button::LoopHalf),
    ("loop_double", Button::LoopDouble),
    ("loop_left", Button::LoopLeft),
    ("loop_right", Button::LoopRight),
    ("quantize", Button::Quantize),
    ("slip", Button::Slip),
    ("reverse", Button::Reverse),
    ("key_lock", Button::KeyLock),
    ("key_sync", Button::KeySync),
    ("key_reset", Button::KeyReset),
    ("semitone_up", Button::SemitoneUp),
    ("semitone_down", Button::SemitoneDown),
    ("tempo_reset", Button::TempoReset),
    ("jump_back_1", |d| Button::JumpBack(d, 1)),
    ("jump_forward_1", |d| Button::JumpForward(d, 1)),
    ("jump_back_4", |d| Button::JumpBack(d, 4)),
    ("jump_forward_4", |d| Button::JumpForward(d, 4)),
    ("jump_back_16", |d| Button::JumpBack(d, 16)),
    ("jump_forward_16", |d| Button::JumpForward(d, 16)),
    ("track_prev", Button::TrackPrev),
    ("track_next", Button::TrackNext),
    ("headphone_cue", Button::HeadphoneCue),
    ("tempo_up", Button::TempoUp),
    ("tempo_down", Button::TempoDown),
    ("stem_vocal", Button::StemVocal),
    ("stem_inst", Button::StemInst),
    ("stem_bass", Button::StemBass),
    ("stem_drums", Button::StemDrums),
];

/// The name `b` goes by after `deckN.`, when it is one of [`DECK_BUTTONS`].
fn deck_button_name(b: Button) -> Option<&'static str> {
    let d = b.deck()?;
    DECK_BUTTONS
        .iter()
        .find(|(_, make)| make(d) == b)
        .map(|(name, _)| *name)
}

/// The decks a name may carry: 1 to 4.
fn deck_number(t: &str) -> Option<u8> {
    let d: u8 = t.parse().ok()?;
    (1..=4).contains(&d).then_some(d)
}

impl FromStr for Control {
    type Err = String;

    fn from_str(s: &str) -> Result<Control, String> {
        let bad = || format!("`{s}` names no control");
        let (group, name) = s.split_once('.').ok_or_else(bad)?;
        let knob = |k| Ok(Control::Knob(k));
        let button = |b| Ok(Control::Button(b));
        if let Some(d) = group.strip_prefix("deck") {
            let d = deck_number(d).ok_or_else(bad)?;
            if let Some(n) = name.strip_prefix("hotcue") {
                let n: u8 = n.parse().map_err(|_| bad())?;
                return if (1..=8).contains(&n) {
                    button(Button::HotCue(d, n))
                } else {
                    Err(bad())
                };
            }
            return match name {
                "fader" => knob(Knob::Fader(d)),
                "trim" => knob(Knob::Trim(d)),
                "eq_high" => knob(Knob::Eq(d, Band::High)),
                "eq_mid" => knob(Knob::Eq(d, Band::Mid)),
                "eq_low" => knob(Knob::Eq(d, Band::Low)),
                "filter" => knob(Knob::Filter(d)),
                "tempo" => knob(Knob::Tempo(d)),
                "play" => button(Button::Play(d)),
                "cue" => button(Button::Cue(d)),
                "sync" => button(Button::Sync(d)),
                "jog" => button(Button::Jog(d)),
                "loop_in" => button(Button::LoopIn(d)),
                "loop_out" => button(Button::LoopOut(d)),
                "auto_loop" => button(Button::AutoLoop(d)),
                "fx" => button(Button::Fx(d)),
                other => match DECK_BUTTONS.iter().find(|(n, _)| *n == other) {
                    Some((_, make)) => button(make(d)),
                    None => Err(bad()),
                },
            };
        }
        match (group, name) {
            ("mixer", "crossfader") => knob(Knob::Crossfader),
            ("mixer", "fx_level") => knob(Knob::FxLevel),
            ("mixer", "automix") => button(Button::Automix),
            ("sampler", "volume") => knob(Knob::SamplerVolume),
            ("browser", "up") => button(Button::BrowseUp),
            ("browser", "down") => button(Button::BrowseDown),
            ("browser", "forward") => button(Button::BrowseForward),
            ("browser", "back") => button(Button::BrowseBack),
            ("fx", "select") => button(Button::FxSelect),
            ("fx", "beat_up") => button(Button::FxBeatUp),
            ("fx", "beat_down") => button(Button::FxBeatDown),
            ("browser", load) => {
                let d = load.strip_prefix("load").and_then(deck_number);
                d.map(|d| Control::Button(Button::Load(d))).ok_or_else(bad)
            }
            ("sampler", n) => {
                let n: u8 = n.parse().map_err(|_| bad())?;
                if (1..=16).contains(&n) {
                    button(Button::Sampler(n))
                } else {
                    Err(bad())
                }
            }
            _ => Err(bad()),
        }
    }
}

impl Serialize for Control {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Control {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Control, D::Error> {
        let text = String::deserialize(d)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

impl Serialize for Knob {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Control::Knob(*self).serialize(s)
    }
}

impl<'de> Deserialize<'de> for Knob {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Knob, D::Error> {
        match Control::deserialize(d)? {
            Control::Knob(k) => Ok(k),
            other => Err(serde::de::Error::custom(format!("{other} is not a knob"))),
        }
    }
}

impl Serialize for Button {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Control::Button(*self).serialize(s)
    }
}

impl<'de> Deserialize<'de> for Button {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Button, D::Error> {
        match Control::deserialize(d)? {
            Control::Button(b) => Ok(b),
            other => Err(serde::de::Error::custom(format!("{other} is not a button"))),
        }
    }
}

impl From<Knob> for Control {
    fn from(k: Knob) -> Control {
        Control::Knob(k)
    }
}

impl From<Button> for Control {
    fn from(b: Button) -> Control {
        Control::Button(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every control's name reads back as itself.**
    #[test]
    fn every_name_reads_back() {
        let mut all: Vec<Control> = Vec::new();
        for d in 1..=4 {
            for k in [
                Knob::Fader(d),
                Knob::Trim(d),
                Knob::Eq(d, Band::High),
                Knob::Eq(d, Band::Mid),
                Knob::Eq(d, Band::Low),
                Knob::Filter(d),
                Knob::Tempo(d),
            ] {
                all.push(k.into());
            }
            for b in [
                Button::Play(d),
                Button::Cue(d),
                Button::Sync(d),
                Button::Jog(d),
                Button::LoopIn(d),
                Button::LoopOut(d),
                Button::AutoLoop(d),
                Button::Fx(d),
                Button::Load(d),
            ] {
                all.push(b.into());
            }
            for n in 1..=8 {
                all.push(Button::HotCue(d, n).into());
            }
            for (_, make) in DECK_BUTTONS {
                all.push(make(d).into());
            }
        }
        for n in 1..=16 {
            all.push(Button::Sampler(n).into());
        }
        all.extend([
            Control::Knob(Knob::Crossfader),
            Control::Knob(Knob::FxLevel),
            Control::Knob(Knob::SamplerVolume),
            Control::Button(Button::BrowseUp),
            Control::Button(Button::BrowseDown),
            Control::Button(Button::BrowseForward),
            Control::Button(Button::BrowseBack),
            Control::Button(Button::Automix),
            Control::Button(Button::FxSelect),
            Control::Button(Button::FxBeatUp),
            Control::Button(Button::FxBeatDown),
        ]);
        for c in &all {
            assert_eq!(c.to_string().parse::<Control>().as_ref(), Ok(c), "{c}");
        }
        assert_eq!(
            Control::Knob(Knob::Eq(2, Band::Low)).to_string(),
            "deck2.eq_low"
        );
        assert_eq!(
            Control::Button(Button::Load(1)).to_string(),
            "browser.load1"
        );
        assert_eq!(
            Control::Button(Button::KeyLock(2)).to_string(),
            "deck2.key_lock"
        );
        assert_eq!(
            "sampler.volume".parse::<Control>(),
            Ok(Control::Knob(Knob::SamplerVolume))
        );
    }

    #[test]
    fn a_name_outside_the_vocabulary_is_refused() {
        for s in [
            "deck5.fader",
            "deck0.play",
            "deck1.hotcue9",
            "deck1.hotcue0",
            "deck1.volume",
            "sampler.17",
            "browser.load5",
            "mixer",
            "fader",
            "",
        ] {
            assert_eq!(
                s.parse::<Control>(),
                Err(format!("`{s}` names no control")),
                "{s}"
            );
        }
    }

    #[test]
    fn where_a_knob_rests() {
        assert_eq!(Knob::Fader(1).rest(), 0.0);
        assert_eq!(Knob::Eq(1, Band::Low).rest(), 0.5);
        assert_eq!(Knob::Crossfader.deck(), None);
    }
}
