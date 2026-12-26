//! The decks lent to a person (§6.3): a touch on the FLX4 gives them the
//! mixer, and ZenJ has it back once nobody has touched it for the cooldown.
//! Decks a person asked for by name are theirs, and not lent.
//!
//! What plays says when, besides the clock:
//!
//! - **music heard**: after the cooldown, a blend left standing too, or sooner
//!   when one track plays alone and is about to end with nobody at the decks
//!   to follow it;
//! - **none**, played out, stopped or its fader down: soon. The party has no
//!   use for a silence, whoever made it: a hand still at work keeps the decks,
//!   and one that has gone has left them to ZenJ;
//! - **none, every deck empty** or out of sight: after the cooldown. A person
//!   is choosing what to put on, or rekordbox cannot be read, and what the
//!   room hears is not known.

use std::time::{Duration, Instant};

use crate::deck::Snapshot;
use crate::hands::Holder;
use crate::mixer::{Mixer, HEARD};
use crate::music::Grid;

/// How long untouched is nobody at the decks, for a track about to end or a
/// silence.
const SOON: Duration = Duration::from_secs(15);
/// A track with this much left is about to end: a load and a blend's worth.
const ENDING_S: f64 = 60.0;

/// What the room hears of the decks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Heard {
    /// Nothing, and no deck holds a track that could be.
    Bare,
    Nothing,
    /// One deck, and the seconds its track has left, when they are known and
    /// it is in no loop.
    One(Option<f64>),
    Two,
}

/// What the room hears of `snap` through `mixer`; `tracks` holds each deck's
/// grid and length.
pub fn heard(snap: &Snapshot, mixer: &Mixer, tracks: &[(u8, Grid, u64)]) -> Heard {
    let mut on = snap
        .decks
        .iter()
        .filter(|d| d.playing && mixer.air(d.number) > HEARD);
    match (on.next(), on.next()) {
        (None, _) if !snap.decks.iter().any(|d| d.loaded) => Heard::Bare,
        (None, _) => Heard::Nothing,
        (Some(_), Some(_)) => Heard::Two,
        (Some(d), None) => {
            let track = tracks.iter().find(|t| t.0 == d.number);
            Heard::One(match track {
                _ if d.lamps.loop_active => None,
                Some((_, grid, ms)) => {
                    let rate = f64::from(d.bpm.max(1.0) / grid.bpm.max(1.0));
                    Some((*ms as f64 - d.position_ms).max(0.0) / 1000.0 / rate)
                }
                // Its length is not known: rekordbox's own lamp says when it
                // is about to end.
                None => d.lamps.end_warning.then_some(0.0),
            })
        }
    }
}

/// The decks lent, and to whom they go back.
#[derive(Debug, Clone, PartialEq)]
pub struct Lent {
    /// Who had them.
    pub to: Holder,
    /// Since when.
    pub since: Instant,
    touched: Instant,
}

impl Lent {
    pub fn new(to: Holder, now: Instant) -> Lent {
        Lent {
            to,
            since: now,
            touched: now,
        }
    }

    /// A hand is on the decks.
    pub fn touched(&mut self, now: Instant) {
        self.touched = now;
    }

    /// How long until they go back, with `heard` heard at `now`, if they are
    /// let alone.
    pub fn back_in(&self, heard: Heard, now: Instant, cooldown: Duration) -> Duration {
        let wait = match heard {
            Heard::Nothing => SOON.min(cooldown),
            Heard::One(Some(left)) if left <= ENDING_S => SOON.min(cooldown),
            Heard::One(_) | Heard::Two | Heard::Bare => cooldown,
        };
        wait.saturating_sub(now.saturating_duration_since(self.touched))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::Knob;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;

    const COOL: Duration = Duration::from_secs(60);

    fn s(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    fn deck(number: u8, position_ms: f64) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: None,
            bpm: 120.0,
            position_ms,
            beat: Some(position_ms / 500.0),
            playing: true,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    /// **They go back a cooldown after the last touch**, from a blend left
    /// standing too.
    #[test]
    fn they_go_back_after_the_last_touch() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t);
        let one = Heard::One(Some(200.0));
        assert_eq!(l.back_in(one, t + s(20), COOL), s(40));
        l.touched(t + s(30));
        assert_eq!(l.back_in(one, t + s(60), COOL), s(30));
        assert_eq!(l.back_in(Heard::Two, t + s(60), COOL), s(30));
        assert_eq!(l.back_in(one, t + s(90), COOL), s(0));
    }

    /// **A track about to end does not wait for the cooldown.**
    #[test]
    fn a_track_near_its_end_brings_zenj_sooner() {
        let t = Instant::now();
        let l = Lent::new(Holder::Zenj, t);
        assert_eq!(l.back_in(Heard::One(Some(61.0)), t + s(6), COOL), s(54));
        assert_eq!(l.back_in(Heard::One(Some(59.0)), t + s(6), COOL), s(9));
    }

    /// **A silence does not either**, and a hand still at work in it keeps the
    /// decks.
    #[test]
    fn a_silence_brings_zenj_sooner() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t);
        assert_eq!(l.back_in(Heard::Nothing, t + s(5), COOL), s(10));
        l.touched(t + s(14));
        assert_eq!(l.back_in(Heard::Nothing, t + s(28), COOL), s(1));
        assert_eq!(l.back_in(Heard::Nothing, t + s(29), COOL), s(0));
        assert_eq!(l.back_in(Heard::Nothing, t + s(17), s(5)), s(2));
    }

    /// **Decks empty or out of sight go back after the cooldown.**
    #[test]
    fn empty_decks_go_back() {
        let t = Instant::now();
        let l = Lent::new(Holder::Zenj, t);
        assert_eq!(l.back_in(Heard::Bare, t + s(20), COOL), s(40));
        assert_eq!(l.back_in(Heard::Bare, t + s(60), COOL), s(0));
        let none = Snapshot::blind("gone");
        assert_eq!(heard(&none, &Mixer::default(), &[]), Heard::Bare);
    }

    /// **What is heard is what plays with its way open**, and a loop has no
    /// end.
    #[test]
    fn what_the_room_hears() {
        let grid = Grid {
            bpm: 100.0,
            first_beat_ms: 0.0,
        };
        let tracks = [(1, grid, 180_000)];
        let mut snap = Snapshot {
            decks: vec![deck(1, 60_000.0), deck(2, 0.0)],
            master: Some(1),
            blind: None,
        };
        let mut m = Mixer::default();
        assert_eq!(heard(&snap, &m, &tracks), Heard::Two);
        m.moved(Knob::Fader(2), 0.0);
        let Heard::One(Some(left)) = heard(&snap, &m, &tracks) else {
            panic!("one deck is heard");
        };
        assert!((left - 100.0).abs() < 1e-3, "120 s at 1.2 times its tempo");
        snap.decks[0].lamps.end_warning = true;
        assert_eq!(heard(&snap, &m, &[]), Heard::One(Some(0.0)), "by its lamp");
        snap.decks[0].lamps.loop_active = true;
        assert_eq!(heard(&snap, &m, &tracks), Heard::One(None));
        m.moved(Knob::Fader(1), 0.0);
        assert_eq!(heard(&snap, &m, &tracks), Heard::Nothing);
    }
}
