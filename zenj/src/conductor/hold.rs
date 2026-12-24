//! The track on air held in a loop while no next is ready (§7.3): the floor
//! is never silent. Near its end, with ZenJ mixing and nothing armed, four of
//! its bars are looped, begun on a phrase of four bars and with enough of the
//! track left after them to blend out of; once a plan is armed the loop is
//! left, and the track plays on into it.

use crate::control::Button;
use crate::deck::Deck;
use crate::music::Grid;

/// The loop held, in beats: rekordbox's 4-beat auto loop doubled twice.
const LOOP: f64 = 16.0;
/// The beats of the track kept from the loop's start to its end.
const LEFT: f64 = 96.0;

/// The beats a deck is on air with no plan armed before it may be held: the
/// deck a blend has just left still shows as playing for a look or two.
const SEEN: f64 = 4.0;

/// The deck held, while one is.
#[derive(Debug, Default)]
pub struct Hold {
    held: Option<u8>,
    /// The deck on air with no plan armed, and the beat it was first seen so.
    unplanned: Option<(u8, f64)>,
}

/// The beat the loop of a track `ms` long on `grid` begins at.
fn begins(grid: &Grid, ms: u64) -> f64 {
    ((grid.beat_at(ms as f64) - LEFT) / LOOP).floor() * LOOP
}

impl Hold {
    /// Whether a deck is held.
    pub fn on(&self) -> bool {
        self.held.is_some()
    }

    /// What to press for `air`, the deck on air, its track `ms` long on
    /// `grid`: the loop, when it has come to where it begins, and it is not
    /// so near the end that a loop would be cut.
    pub fn hold(&mut self, air: &Deck, grid: &Grid, ms: u64) -> Vec<Button> {
        // Another deck on air since: that one is let go of already.
        self.held = self.held.filter(|n| *n == air.number);
        let Some(b) = air.beat else {
            return Vec::new();
        };
        let seen = match self.unplanned {
            Some((n, first)) if n == air.number => first.min(b),
            _ => b,
        };
        self.unplanned = Some((air.number, seen));
        let from = begins(grid, ms);
        let due = from >= 0.0 && b >= from && b < from + LEFT - LOOP && b >= seen + SEEN;
        if self.on() || !air.playing || air.lamps.loop_active || !due {
            return Vec::new();
        }
        self.held = Some(air.number);
        let n = air.number;
        vec![
            Button::AutoLoop(n),
            Button::LoopDouble(n),
            Button::LoopDouble(n),
        ]
    }

    /// A plan is armed, or ZenJ does not mix: no deck is on air without one.
    pub fn planned(&mut self) {
        self.unplanned = None;
    }

    /// What to press to let go: the loop left, while the deck held is still
    /// in it.
    pub fn release(&mut self, deck: impl Fn(u8) -> Option<Deck>) -> Vec<Button> {
        let Some(n) = self.held.take() else {
            return Vec::new();
        };
        match deck(n).is_some_and(|d| d.lamps.loop_active) {
            true => vec![Button::Reloop(n)],
            false => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;

    fn air(beat: f64, looping: bool) -> Deck {
        Deck {
            number: 1,
            loaded: true,
            song: None,
            track: None,
            bpm: 120.0,
            position_ms: 0.0,
            beat: Some(beat),
            playing: true,
            looping: None,
            lamps: Lamps {
                loop_active: looping,
                ..Lamps::default()
            },
        }
    }

    /// **The loop begins on a phrase with 24 bars left, once**, and is left
    /// once: a track of 400 beats at 120 is looped from beat 304.
    #[test]
    fn a_track_is_held_near_its_end() {
        let grid = Grid {
            bpm: 120.0,
            first_beat_ms: 0.0,
        };
        let ms = 200_000;
        assert_eq!(begins(&grid, ms), 304.0);
        let mut h = Hold::default();
        assert_eq!(h.hold(&air(200.0, false), &grid, ms), []);
        assert_eq!(h.hold(&air(303.9, false), &grid, ms), []);
        assert_eq!(h.hold(&air(390.0, false), &grid, ms), [], "too near");
        assert_eq!(h.release(|_| Some(air(303.9, false))), []);
        assert_eq!(
            h.hold(&air(304.1, false), &grid, ms),
            [
                Button::AutoLoop(1),
                Button::LoopDouble(1),
                Button::LoopDouble(1)
            ]
        );
        assert!(h.on());
        assert_eq!(h.hold(&air(306.0, false), &grid, ms), [], "held already");
        assert_eq!(h.release(|_| Some(air(310.0, true))), [Button::Reloop(1)]);
        assert!(!h.on());
        assert_eq!(h.release(|_| Some(air(312.0, true))), []);
    }

    /// **The deck a blend has just left is not held**: seen on air for a look
    /// after its plan is done, past where a loop would begin, it is held only
    /// once it has played on a bar.
    #[test]
    fn a_deck_just_left_is_not_held() {
        let grid = Grid {
            bpm: 120.0,
            first_beat_ms: 0.0,
        };
        let ms = 200_000;
        let mut h = Hold::default();
        assert_eq!(h.hold(&air(200.0, false), &grid, ms), []);
        h.planned();
        assert_eq!(h.hold(&air(320.0, false), &grid, ms), []);
        assert_eq!(h.hold(&air(323.9, false), &grid, ms), []);
        assert_eq!(h.hold(&air(324.0, false), &grid, ms).len(), 3);
    }

    /// **A track too short to hold is left to play.**
    #[test]
    fn a_short_track_is_not_held() {
        let grid = Grid {
            bpm: 120.0,
            first_beat_ms: 0.0,
        };
        assert_eq!(Hold::default().hold(&air(10.0, false), &grid, 40_000), []);
    }
}
