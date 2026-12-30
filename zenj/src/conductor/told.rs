//! What a plan does, one line to the log as each of its moves is made: the
//! beat it was due on, where each playing deck stood and at what tempo, and
//! the move in words. A mix that sounded wrong is then read back from the log
//! alone — which deck started on which beat, what key it was put in, where a
//! loop was set and left, and what each fader and EQ was sent to.

use crate::control::{Band, Knob};
use crate::deck::Snapshot;
use crate::plan::Move;

/// `knob` in words.
fn knob(k: Knob) -> String {
    match k {
        Knob::Fader(d) => format!("deck {d}'s fader"),
        Knob::Eq(d, Band::High) => format!("deck {d}'s highs"),
        Knob::Eq(d, Band::Mid) => format!("deck {d}'s mids"),
        Knob::Eq(d, Band::Low) => format!("deck {d}'s bass"),
        Knob::Filter(d) => format!("deck {d}'s filter"),
        Knob::Trim(d) => format!("deck {d}'s trim"),
        Knob::Tempo(d) => format!("deck {d}'s tempo"),
        Knob::Crossfader => "the crossfader".into(),
        Knob::FxLevel => "the effect's level".into(),
        Knob::SamplerVolume => "the sampler's volume".into(),
    }
}

/// `act` in words.
fn words(act: &Move) -> String {
    match *act {
        Move::Set { knob: k, to } => format!("{} to {to:.2}", knob(k)),
        Move::Ramp { knob: k, to, beats } => {
            format!("{} to {to:.2} over {beats:.0} beats", knob(k))
        }
        Move::Press { button } => format!("{button:?} pressed"),
        Move::Start { deck } => format!("deck {deck} started"),
        Move::Stop { deck } => format!("deck {deck} stopped"),
        Move::Match { deck } => format!("deck {deck} synced"),
        Move::Own { deck, bpm } => format!("deck {deck} at its own {bpm:.1} BPM"),
        Move::KeyLock { deck } => format!("deck {deck}'s key locked"),
        Move::Nudge { deck, semitones } => {
            format!("deck {deck}'s key {semitones:+} semitones from its own")
        }
        Move::Ride { deck, bpm, seconds } => {
            format!("deck {deck} ridden to {bpm:.1} BPM over {seconds:.0} s")
        }
        Move::Loop { deck, beats } => format!("deck {deck} looped for {beats} beats"),
        Move::ExitLoop { deck } => format!("deck {deck}'s loop left"),
        Move::Seek { deck, beat } => format!("deck {deck} sought to beat {beat}"),
    }
}

/// `act`, due at the plan's beat `at` and made at `beat`, with the decks as
/// `snap` has them.
pub fn line(at: f64, beat: f64, act: &Move, snap: &Snapshot) -> String {
    let decks: Vec<String> = snap
        .decks
        .iter()
        .filter_map(|d| {
            let stands = d.beat?;
            let still = if d.playing { "" } else { " still" };
            Some(format!(
                "deck {} at {stands:.2}, {:.1}{still}",
                d.number, d.bpm
            ))
        })
        .collect();
    format!(
        "beat {at:.0}, made at {beat:.2}: {} [{}]",
        words(act),
        decks.join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

    fn deck(number: u8, beat: Option<f64>, bpm: f32, playing: bool) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: None,
            bpm,
            position_ms: 0.0,
            beat,
            playing,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    /// **A move is told with its beat and where both decks stood**; a deck
    /// whose beat is not read is left out.
    #[test]
    fn a_move_and_where_the_decks_stood() {
        let mut snap = Snapshot {
            decks: vec![
                deck(1, Some(164.03), 107.5, true),
                deck(2, Some(1.5), 107.5, false),
            ],
            master: Some(1),
            blind: None,
        };
        assert_eq!(
            line(164.0, 164.03, &Move::Start { deck: 2 }, &snap),
            "beat 164, made at 164.03: deck 2 started \
             [deck 1 at 164.03, 107.5; deck 2 at 1.50, 107.5 still]"
        );
        snap.decks[1].beat = None;
        let up = Move::Ramp {
            knob: Knob::Fader(2),
            to: 0.4,
            beats: 16.0,
        };
        assert_eq!(
            line(164.0, 164.03, &up, &snap),
            "beat 164, made at 164.03: deck 2's fader to 0.40 over 16 beats \
             [deck 1 at 164.03, 107.5]"
        );
    }

    #[test]
    fn a_key_and_a_loop_in_words() {
        assert_eq!(
            words(&Move::Nudge {
                deck: 2,
                semitones: 1
            }),
            "deck 2's key +1 semitones from its own"
        );
        assert_eq!(
            words(&Move::Loop { deck: 1, beats: 4 }),
            "deck 1 looped for 4 beats"
        );
        assert_eq!(
            words(&Move::Set {
                knob: Knob::Eq(1, Band::Low),
                to: 0.0
            }),
            "deck 1's bass to 0.00"
        );
    }
}
