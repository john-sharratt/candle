//! The decks lent to a person (§6.3): a touch on the FLX4 gives them the
//! mixer, and ZenJ has it back once nobody has touched it for the cooldown.
//! Decks a person asked for by name are theirs, and not lent.
//!
//! **Stop and play alone are no mixing.** A person who stops the music has
//! paused ZenJ with it, for as long as they like; one who presses play has
//! ended the pause, and ZenJ goes on at once from what plays. Anything else —
//! a jog, a knob, a second deck started over the first — is a person mixing.
//!
//! What plays says when they go back, besides the clock:
//!
//! - **music heard**: once the decks have answered the button when only play
//!   was pressed, since they were taken or since a pause. Otherwise after the
//!   cooldown, a blend left standing too, or sooner when one track plays alone
//!   and is about to end with nobody at the decks to follow it;
//! - **none, stopped by a person**: not until it plays again;
//! - **none, its track played out, stopped with no hand on the decks or its
//!   fader down**: soon, since nobody asked for that silence;
//! - **none, every deck empty** or out of sight: after the cooldown. Nobody
//!   stopped anything: nothing was loaded yet, or rekordbox was opened again.

use std::time::{Duration, Instant};

use crate::deck::{Deck, Snapshot};
use crate::hands::Holder;
use crate::mixer::{Mixer, HEARD};
use crate::music::Grid;

/// How long untouched is nobody at the decks, for a track about to end or a
/// silence nobody asked for.
const SOON: Duration = Duration::from_secs(15);
/// How long after a play button the decks have answered it, and are read as
/// it left them.
const ANSWERED: Duration = Duration::from_secs(1);
/// Music that stops within this of a touch was stopped by it.
const BY_HAND: Duration = Duration::from_secs(3);
/// A track with this much left is about to end: a load and a blend's worth.
pub const ENDING_S: f64 = 60.0;
/// A deck that stops with this much left has played its track out.
const OUT_S: f64 = 1.0;

/// What the room hears of the decks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Heard {
    /// Nothing, and no deck holds a track that could be.
    Bare,
    /// Nothing: every deck is stopped.
    Stopped,
    /// Nothing, though a deck plays: its way to the room is shut.
    Shut,
    /// One deck, and the seconds its track has left, when they are known and
    /// it is in no loop.
    One(Option<f64>),
    Two,
}

/// The seconds `d`'s track has left at the tempo it plays, when they are known
/// and it is in no loop; `tracks` holds each deck's grid and length.
pub fn left_s(d: &Deck, tracks: &[(u8, Grid, u64)]) -> Option<f64> {
    if d.lamps.loop_active {
        return None;
    }
    match tracks.iter().find(|t| t.0 == d.number) {
        Some((_, grid, ms)) => {
            let rate = f64::from(d.bpm.max(1.0) / grid.bpm.max(1.0));
            Some((*ms as f64 - d.position_ms).max(0.0) / 1000.0 / rate)
        }
        // Its length is not known: rekordbox's own lamp says when it is about
        // to end.
        None => d.lamps.end_warning.then_some(0.0),
    }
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
        (None, _) if snap.decks.iter().any(|d| d.playing) => Heard::Shut,
        (None, _) => Heard::Stopped,
        (Some(_), Some(_)) => Heard::Two,
        (Some(d), None) => Heard::One(left_s(d, tracks)),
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
    /// Whether the person mixes: more than play was pressed since they had
    /// the decks, or since they stopped the music.
    pub mixing: bool,
    /// What was heard at the last look, once there was one.
    heard: Option<Heard>,
    /// Whether what was last heard fell silent by itself.
    out: bool,
    /// How many decks played at the last look, once there was one.
    playing: Option<usize>,
}

impl Lent {
    /// Lent at `now` to somebody `mixing`, or who only pressed play.
    pub fn new(to: Holder, now: Instant, mixing: bool) -> Lent {
        Lent {
            to,
            since: now,
            touched: now,
            mixing,
            heard: None,
            out: false,
            playing: None,
        }
    }

    /// A hand is on the decks, `mixing` when it is on more than play or a
    /// volume.
    pub fn touched(&mut self, now: Instant, mixing: bool) {
        self.touched = now;
        self.mixing |= mixing;
    }

    /// `playing` decks play, heard or not: one started over another is a
    /// blend begun.
    pub fn playing(&mut self, playing: usize) {
        let was = self.playing.replace(playing);
        self.mixing |= playing > 1 && was.is_some_and(|n| n < playing);
    }

    /// rekordbox is gone: the silence is its own, though it stopped the decks
    /// before it went.
    pub fn gone(&mut self) {
        self.heard = None;
        self.out = false;
    }

    /// How long until they go back, with `heard` heard at `now`, if they are
    /// let alone; none while a person's pause lasts.
    pub fn back_in(&mut self, heard: Heard, now: Instant, cooldown: Duration) -> Option<Duration> {
        // A deck emptied in a pause leaves it one.
        let paused = self.heard == Some(Heard::Stopped) && !self.out;
        let heard = match heard {
            Heard::Bare if paused => Heard::Stopped,
            heard => heard,
        };
        let was = self.heard.replace(heard);
        if heard == Heard::Stopped {
            let alone = now.saturating_duration_since(self.touched) > BY_HAND;
            match was {
                Some(Heard::Stopped) => {}
                Some(Heard::One(Some(left))) if left <= OUT_S => self.out = true,
                // Silent as they were taken: by the play pressed, or by
                // nobody.
                None => self.out = self.mixing,
                _ => self.out = alone,
            }
            if !self.out {
                self.mixing = false;
                return None;
            }
        } else if paused {
            self.touched = now;
        }
        let since = now.saturating_duration_since(self.touched);
        let wait = match heard {
            Heard::One(_) if !self.mixing => ANSWERED,
            Heard::Stopped | Heard::Shut => SOON,
            Heard::One(Some(left)) if left <= ENDING_S => SOON,
            Heard::One(_) | Heard::Two | Heard::Bare => cooldown,
        };
        Some(wait.min(cooldown).saturating_sub(since))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::Knob;
    use crate::deck::lamps::Lamps;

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
        let mut l = Lent::new(Holder::Zenj, t, true);
        let one = Heard::One(Some(200.0));
        assert_eq!(l.back_in(one, t + s(20), COOL), Some(s(40)));
        l.touched(t + s(30), true);
        assert_eq!(l.back_in(one, t + s(60), COOL), Some(s(30)));
        assert_eq!(l.back_in(Heard::Two, t + s(60), COOL), Some(s(30)));
        assert_eq!(l.back_in(one, t + s(90), COOL), Some(s(0)));
    }

    /// **A track about to end does not wait for the cooldown**, and one played
    /// out unattended, or faded out and left, is followed.
    #[test]
    fn a_track_near_its_end_brings_zenj_sooner() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t, true);
        let one = |left| Heard::One(Some(left));
        assert_eq!(l.back_in(one(61.0), t + s(6), COOL), Some(s(54)));
        assert_eq!(l.back_in(one(59.0), t + s(6), COOL), Some(s(9)));
        l.touched(t + s(60), true);
        l.back_in(one(0.5), t + s(65), COOL);
        assert_eq!(l.back_in(Heard::Stopped, t + s(66), COOL), Some(s(9)));
        assert_eq!(l.back_in(Heard::Stopped, t + s(75), COOL), Some(s(0)));
        let mut l = Lent::new(Holder::Zenj, t, true);
        assert_eq!(l.back_in(Heard::Shut, t + s(5), COOL), Some(s(10)));
        let mut l = Lent::new(Holder::Zenj, t, true);
        let silent = l.back_in(Heard::Stopped, t + s(5), COOL);
        assert_eq!(silent, Some(s(10)), "a silence they came to");
    }

    /// **Music a person stopped waits for them to play it**, and they are
    /// ZenJ's at once when they do: whatever they did before it, and unless
    /// they do more after.
    #[test]
    fn a_pause_lasts_until_play() {
        let t = Instant::now();
        let one = Heard::One(Some(90.0));
        for mixing in [false, true] {
            let mut l = Lent::new(Holder::Zenj, t, mixing);
            l.back_in(one, t, COOL);
            assert_eq!(l.back_in(Heard::Stopped, t + s(1), COOL), None);
            assert_eq!(l.back_in(Heard::Bare, t + s(60), COOL), None, "emptied");
            assert_eq!(l.back_in(Heard::Stopped, t + s(900), COOL), None);
            l.touched(t + s(901), false);
            assert_eq!(l.back_in(one, t + s(901), COOL), Some(s(1)));
            let mut worked = l.clone();
            worked.touched(t + s(901), true);
            assert_eq!(worked.back_in(one, t + s(902), COOL), Some(s(59)));
            assert_eq!(l.back_in(one, t + s(902), COOL), Some(s(0)));
        }
        // Stopped before the first look.
        let mut l = Lent::new(Holder::Zenj, t, false);
        assert_eq!(l.back_in(Heard::Stopped, t, COOL), None);
    }

    /// **One of two decks stopped is no pause**, and one started over another
    /// is mixing.
    #[test]
    fn a_second_deck_started_is_mixing() {
        let t = Instant::now();
        let one = Heard::One(Some(90.0));
        let mut l = Lent::new(Holder::Zenj, t, false);
        l.back_in(Heard::Two, t, COOL);
        assert_eq!(l.back_in(one, t + s(1), COOL), Some(s(0)));
        for (counts, mixing) in [
            ([1, 2], true),
            ([2, 1], false),
            ([0, 1], false),
            ([2, 2], false),
        ] {
            let mut l = Lent::new(Holder::Zenj, t, false);
            counts.into_iter().for_each(|n| l.playing(n));
            assert_eq!(l.mixing, mixing, "{counts:?}");
        }
    }

    /// **Music that stops with no hand on the decks is no pause**, and one
    /// stopped by a hand is.
    #[test]
    fn a_stop_is_a_hands_or_nobodys() {
        let t = Instant::now();
        for (after, back) in [(3, None), (4, Some(s(11)))] {
            let mut l = Lent::new(Holder::Zenj, t, true);
            l.back_in(Heard::One(None), t + s(1), COOL);
            assert_eq!(l.back_in(Heard::Stopped, t + s(after), COOL), back);
        }
    }

    /// **Decks empty or out of sight go back after the cooldown**, and so does
    /// a rekordbox that stopped them as it went.
    #[test]
    fn empty_decks_go_back() {
        let t = Instant::now();
        let mut l = Lent::new(Holder::Zenj, t, true);
        assert_eq!(l.back_in(Heard::Bare, t + s(20), COOL), Some(s(40)));
        assert_eq!(l.back_in(Heard::Bare, t + s(60), COOL), Some(s(0)));
        l.back_in(Heard::One(Some(90.0)), t + s(60), COOL);
        l.touched(t + s(60), true);
        assert_eq!(l.back_in(Heard::Stopped, t + s(61), COOL), None);
        l.gone();
        assert_eq!(l.back_in(Heard::Bare, t + s(120), COOL), Some(s(0)));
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
        assert_eq!(heard(&snap, &m, &tracks), Heard::Shut);
        snap.decks.iter_mut().for_each(|d| d.playing = false);
        assert_eq!(heard(&snap, &m, &tracks), Heard::Stopped);
    }
}
