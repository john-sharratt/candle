//! The decks lent to a person (§6.3): a touch on the FLX4 gives them the
//! mixer, and ZenJ has it back once nobody has touched it for the cooldown.
//! Decks a person asked for by name are theirs, and not lent.
//!
//! What plays says when, besides the clock:
//!
//! - **music heard**: after the cooldown, a blend left standing too, or sooner
//!   when one track plays alone and is about to end with nobody at the decks
//!   to follow it;
//! - **none, its track played out**: soon, since that is a silence nobody
//!   made;
//! - **none, stopped or its fader down**: not at all. A person made that
//!   silence, for a toast or a word to the room, and ZenJ does not break it;
//!   the cooldown begins again as the music does;
//! - **none, every deck empty**: after the cooldown. Nobody stopped anything:
//!   nothing was loaded yet, or rekordbox was opened again.

use std::time::{Duration, Instant};

use crate::deck::Snapshot;
use crate::hands::Holder;
use crate::mixer::{Mixer, HEARD};
use crate::music::Grid;

/// How long untouched is nobody at the decks, for a track about to end or
/// played out.
const SOON: Duration = Duration::from_secs(15);
/// A track with this much left is about to end: a load and a blend's worth.
const ENDING_S: f64 = 60.0;
/// A deck that stops with this much left has played its track out.
const OUT_S: f64 = 1.0;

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
    /// What was heard at the last look, once there was one.
    heard: Option<Heard>,
    /// Whether what was last heard played out to its end.
    out: bool,
}

impl Lent {
    pub fn new(to: Holder, now: Instant) -> Lent {
        Lent {
            to,
            since: now,
            touched: now,
            heard: None,
            out: false,
        }
    }

    /// A hand is on the decks.
    pub fn touched(&mut self, now: Instant) {
        self.touched = now;
    }

    /// rekordbox is gone: the silence is its own, though it stopped the decks
    /// before it went.
    pub fn gone(&mut self) {
        self.heard = None;
        self.out = false;
    }

    /// How long until they go back, with `heard` heard at `now`, if they are
    /// let alone; none while a person's silence lasts.
    pub fn back_in(&mut self, heard: Heard, now: Instant, cooldown: Duration) -> Option<Duration> {
        // A deck emptied in a person's silence leaves it theirs.
        let kept = self.heard == Some(Heard::Nothing) && !self.out;
        let heard = match heard {
            Heard::Bare if kept => Heard::Nothing,
            heard => heard,
        };
        let was = self.heard.replace(heard);
        if heard == Heard::Nothing {
            if was != Some(Heard::Nothing) {
                self.out = matches!(was, Some(Heard::One(Some(left))) if left <= OUT_S);
            }
        } else if was == Some(Heard::Nothing) && !self.out {
            // Music again after a person's silence.
            self.touched = now;
        }
        let soon = SOON.min(cooldown);
        let wait = match heard {
            Heard::Nothing if self.out => soon,
            Heard::Nothing => return None,
            Heard::One(Some(left)) if left <= ENDING_S => soon,
            Heard::One(_) | Heard::Two | Heard::Bare => cooldown,
        };
        Some(wait.saturating_sub(now.saturating_duration_since(self.touched)))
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
        assert_eq!(l.back_in(one, t + s(20), COOL), Some(s(40)));
        l.touched(t + s(30));
        assert_eq!(l.back_in(one, t + s(60), COOL), Some(s(30)));
        assert_eq!(l.back_in(Heard::Two, t + s(60), COOL), Some(s(30)));
        assert_eq!(l.back_in(one, t + s(90), COOL), Some(s(0)));
    }

    /// **A track about to end does not wait for the cooldown**, and one played
    /// out unattended is followed.
    #[test]
    fn a_track_near_its_end_brings_zenj_sooner() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t);
        l.back_in(Heard::One(Some(65.0)), t, COOL);
        let ending = Heard::One(Some(59.0));
        assert_eq!(l.back_in(ending, t + s(6), COOL), Some(s(9)));
        l.touched(t + s(60));
        l.back_in(Heard::One(Some(0.5)), t + s(65), COOL);
        assert_eq!(l.back_in(Heard::Nothing, t + s(66), COOL), Some(s(9)));
        assert_eq!(l.back_in(Heard::Nothing, t + s(75), COOL), Some(s(0)));
    }

    /// **A silence a person made lasts as long as they like**, and the
    /// cooldown begins again with the music.
    #[test]
    fn a_silence_made_by_hand_is_kept() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t);
        l.back_in(Heard::One(Some(90.0)), t, COOL);
        assert_eq!(l.back_in(Heard::Nothing, t + s(5), COOL), None);
        assert_eq!(l.back_in(Heard::Nothing, t + s(900), COOL), None);
        let again = Heard::One(Some(90.0));
        assert_eq!(l.back_in(again, t + s(901), COOL), Some(COOL));
    }

    /// **Empty decks are nobody's silence**: they go back after the cooldown,
    /// but where a person had stopped the music first.
    #[test]
    fn empty_decks_go_back() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t);
        assert_eq!(l.back_in(Heard::Bare, t + s(20), COOL), Some(s(40)));
        assert_eq!(l.back_in(Heard::Bare, t + s(60), COOL), Some(s(0)));
        let mut l = Lent::new(Holder::Zenj, t);
        l.back_in(Heard::One(Some(90.0)), t, COOL);
        assert_eq!(l.back_in(Heard::Nothing, t + s(5), COOL), None);
        assert_eq!(l.back_in(Heard::Bare, t + s(90), COOL), None);
        l.gone();
        assert_eq!(l.back_in(Heard::Bare, t + s(91), COOL), Some(s(0)));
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
