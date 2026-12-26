//! The mixer as ZenJ needs it, from wherever a person left it, and as a
//! person needs it, from wherever ZenJ did (§6.3), neither heard as a jump
//! nor as a silence.
//!
//! **ZenJ takes over** ([`taking`]): one deck plays on ([`kept`]), its loop
//! left, its EQ, its filter and the crossfader eased to the middle and its
//! fader to the hour's level. Another deck playing unheard is stopped, and one
//! heard, a blend left standing, is faded out and then stopped: one track is on
//! air, as every plan begins.
//!
//! **ZenJ lets go** ([`giving`]): each control it moved is walked to where the
//! hardware sits, except where that would take the track on air out of the
//! room. The hardware's faders are wherever they were last left, down as like
//! as not, and a hand brushing the decks does not stop the music.

use crate::control::{Band, Button, Knob};
use crate::deck::{Deck, Snapshot};
use crate::mixer::{Mixer, HEARD};
use crate::plan::Move;

/// The beats a control is eased over.
pub const EASE: f64 = 4.0;
/// The beats a fader is moved over: a deck left in a blend faded out, the one
/// that plays on brought to the hour's level.
pub const FADE: f64 = 16.0;
/// The least of the track on air the room keeps, of what it hears of it.
const KEPT: f32 = 0.5;

/// The deck that plays on as ZenJ takes over: the one on air, unless another
/// is heard more than twice as much, as when a blend was left near its end.
pub fn kept(snap: &Snapshot, mixer: &Mixer) -> Option<u8> {
    let air = snap.on_air()?.number;
    let over = |d: &&Deck| d.playing && mixer.air(d.number) > 2.0 * mixer.air(air);
    let louder = snap
        .decks
        .iter()
        .filter(over)
        .max_by(|a, b| mixer.air(a.number).total_cmp(&mixer.air(b.number)));
    Some(louder.map_or(air, |d| d.number))
}

/// The moves that make the mixer ZenJ's from beat `at` of deck `air`, the one
/// that plays on: made the master when another still is, its fader brought to
/// `level`, the hour's, when that is known.
pub fn taking(
    snap: &Snapshot,
    mixer: &Mixer,
    air: u8,
    level: Option<f32>,
    at: f64,
) -> Vec<(f64, Move)> {
    let mut out = vec![(at, Move::ExitLoop { deck: air })];
    let another = |d: &Deck| d.number != air && d.playing && d.lamps.master;
    if snap.decks.iter().any(another) {
        let button = Button::Master(air);
        out.push((at, Move::Press { button }));
    }
    let eq = [Band::High, Band::Mid, Band::Low].map(|b| Knob::Eq(air, b));
    for knob in eq.into_iter().chain([Knob::Filter(air), Knob::Crossfader]) {
        let off = match mixer.knob(knob) {
            Some(x) => (x - 0.5).abs() > 1.0 / 127.0,
            // Nobody has said where the crossfader is, and one left at an end
            // would shut the next track out.
            None => knob == Knob::Crossfader,
        };
        if off {
            let (to, beats) = (0.5, EASE);
            out.push((at, Move::Ramp { knob, to, beats }));
        }
    }
    let knob = Knob::Fader(air);
    let stands = mixer.knob(knob).unwrap_or(1.0);
    if let Some(to) = level.filter(|l| (l - stands).abs() > 0.05) {
        let beats = FADE;
        out.push((at, Move::Ramp { knob, to, beats }));
    }
    for d in snap.decks.iter().filter(|d| d.playing && d.number != air) {
        let deck = d.number;
        out.push((at, Move::ExitLoop { deck }));
        let when = match mixer.air(deck) > HEARD {
            true => {
                let (knob, to, beats) = (Knob::Fader(deck), 0.0, FADE);
                out.push((at, Move::Ramp { knob, to, beats }));
                at + FADE
            }
            false => at,
        };
        out.push((when, Move::Stop { deck }));
    }
    out
}

/// `walk` without the moves that would take the deck on air, `air`, out of the
/// room.
pub fn giving(walk: Vec<(f64, Move)>, mixer: &Mixer, air: Option<u8>) -> Vec<(f64, Move)> {
    let Some(n) = air else { return walk };
    let now = mixer.air(n);
    let quietens = |m: &Move| match *m {
        Move::Ramp { knob, to, .. } if knob == Knob::Fader(n) || knob == Knob::Crossfader => {
            let mut then = mixer.clone();
            then.moved(knob, to);
            then.air(n) < now * KEPT
        }
        _ => false,
    };
    walk.into_iter().filter(|(_, m)| !quietens(m)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;

    fn deck(number: u8) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: None,
            bpm: 128.0,
            position_ms: 0.0,
            beat: Some(100.0),
            playing: true,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    fn both() -> Snapshot {
        Snapshot {
            decks: vec![deck(1), deck(2)],
            master: Some(1),
            blind: None,
        }
    }

    fn ramp(knob: Knob, to: f32, beats: f64) -> (f64, Move) {
        (100.0, Move::Ramp { knob, to, beats })
    }

    /// **What a person left is put right**: the bass they cut comes back, the
    /// blend they walked away from is finished, and what is as it should be is
    /// left alone.
    #[test]
    fn a_blend_left_standing_is_finished() {
        let mut m = Mixer::default();
        m.moved(Knob::Eq(1, Band::Low), 0.0);
        m.moved(Knob::Eq(1, Band::High), 0.5);
        m.moved(Knob::Crossfader, 0.4);
        m.moved(Knob::Fader(1), 0.7);
        assert_eq!(
            taking(&both(), &m, 1, None, 100.0),
            [
                (100.0, Move::ExitLoop { deck: 1 }),
                ramp(Knob::Eq(1, Band::Low), 0.5, EASE),
                ramp(Knob::Crossfader, 0.5, EASE),
                (100.0, Move::ExitLoop { deck: 2 }),
                ramp(Knob::Fader(2), 0.0, FADE),
                (116.0, Move::Stop { deck: 2 }),
            ]
        );
        m.moved(Knob::Fader(2), 0.0);
        let unheard = taking(&both(), &m, 1, None, 100.0);
        assert_eq!(unheard.last(), Some(&(100.0, Move::Stop { deck: 2 })));
    }

    /// **A track left low comes up to the hour's level**, and one near it is
    /// left where it is.
    #[test]
    fn a_track_left_low_comes_up() {
        let mut m = Mixer::default();
        m.moved(Knob::Crossfader, 0.5);
        m.moved(Knob::Fader(1), 0.15);
        let mut snap = both();
        snap.decks[1].playing = false;
        let up = ramp(Knob::Fader(1), 1.0, FADE);
        let moves = |m: &Mixer| taking(&snap, m, 1, Some(1.0), 100.0);
        assert_eq!(moves(&m), [(100.0, Move::ExitLoop { deck: 1 }), up]);
        m.moved(Knob::Fader(1), 0.97);
        assert_eq!(moves(&m), [(100.0, Move::ExitLoop { deck: 1 })]);
    }

    /// **The deck that plays on is the one on air, or one far louder.**
    #[test]
    fn the_louder_deck_plays_on() {
        let mut m = Mixer::default();
        m.moved(Knob::Fader(1), 0.6);
        assert_eq!(kept(&both(), &m), Some(1));
        m.moved(Knob::Fader(1), 0.2);
        assert_eq!(kept(&both(), &m), Some(2));
        assert_eq!(kept(&Snapshot::blind("closed"), &m), None);
    }

    /// **A deck faded out by hand and left running is not taken for the one
    /// on air**: it is stopped, and the one heard leads.
    #[test]
    fn a_deck_faded_out_and_left_running_is_stopped() {
        let mut m = Mixer::default();
        m.moved(Knob::Fader(1), 0.0);
        m.moved(Knob::Crossfader, 0.5);
        let mut snap = both();
        snap.decks[0].lamps.master = true;
        let button = Button::Master(2);
        let air = kept(&m.led(&snap), &m).unwrap();
        assert_eq!(
            taking(&snap, &m, air, None, 100.0),
            [
                (100.0, Move::ExitLoop { deck: 2 }),
                (100.0, Move::Press { button }),
                (100.0, Move::ExitLoop { deck: 1 }),
                (100.0, Move::Stop { deck: 1 }),
            ]
        );
    }

    /// **Letting go never silences the track on air**: its fader and the
    /// crossfader stay where the hardware would shut it out, and the rest is
    /// walked.
    #[test]
    fn letting_go_keeps_the_track_on_air() {
        let mut m = Mixer::default();
        m.moved(Knob::Fader(1), 1.0);
        m.moved(Knob::Fader(2), 1.0);
        let low = ramp(Knob::Eq(1, Band::Low), 0.2, EASE);
        let walk = vec![
            ramp(Knob::Fader(1), 0.0, EASE),
            ramp(Knob::Fader(2), 0.0, EASE),
            low,
            ramp(Knob::Crossfader, 1.0, EASE),
        ];
        assert_eq!(
            giving(walk.clone(), &m, Some(1)),
            [ramp(Knob::Fader(2), 0.0, EASE), low]
        );
        let near = vec![ramp(Knob::Fader(1), 0.8, EASE)];
        assert_eq!(giving(near.clone(), &m, Some(1)), near);
        assert_eq!(giving(walk.clone(), &m, None), walk);
    }
}
