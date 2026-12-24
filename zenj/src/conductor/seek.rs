//! A seek (§5.3): a cued deck moved to the beat its track enters from, by
//! rekordbox's beat jump buttons — relative, so the seek needs no knowledge of
//! the jump's size — pressed while the beat the reader sees is short of or
//! past the target. The first jump measures the jump's size, so the seek
//! stops once it is as close as whole jumps can bring it.

use std::time::{Duration, Instant};

use crate::control::Button;

/// How close to its target a seek counts as there, in beats.
pub const NEAR: f64 = 0.25;
/// The least time between jumps: the beat a jump made is read before the
/// next.
pub const JUMP_GAP: Duration = Duration::from_millis(120);
/// How long a seek goes on with the deck not moving before it is let go.
pub const GIVE_UP: Duration = Duration::from_secs(8);

/// One deck on its way to beat `to`.
#[derive(Debug, Clone, Copy)]
pub struct Seek {
    pub deck: u8,
    pub to: f64,
    /// When it began, or the deck was last seen moved by a jump.
    moved: Instant,
    /// The last jump: when, and the beat before it.
    jumped: Option<(Instant, f64)>,
    /// How far one jump moves the deck, once seen.
    size: Option<f64>,
}

impl Seek {
    pub fn new(deck: u8, to: f64, start: Instant) -> Seek {
        Seek {
            deck,
            to,
            moved: start,
            jumped: None,
            size: None,
        }
    }

    /// The button to press at `now`, with the deck at `beat`, if any; and
    /// whether the seek is over.
    pub fn look(&mut self, beat: f64, now: Instant) -> (Option<Button>, bool) {
        if let Some((at, before)) = self.jumped {
            let moved = (beat - before).abs();
            if moved > 0.01 {
                self.moved = now;
            }
            if now.duration_since(at) < JUMP_GAP {
                return (None, false);
            }
            if moved > 0.01 {
                self.size.get_or_insert(moved);
            }
        }
        if now.duration_since(self.moved) >= GIVE_UP {
            return (None, true);
        }
        let off = self.to - beat;
        // There, or as near as a whole jump can bring it.
        let near = self.size.map_or(NEAR, |s| (s / 2.0).max(NEAR));
        if off.abs() <= near {
            return (None, true);
        }
        self.jumped = Some((now, beat));
        let press = match off > 0.0 {
            true => Button::JumpForward(self.deck),
            false => Button::JumpBack(self.deck),
        };
        (Some(press), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A paused deck at `from` whose jumps move `size` beats, sought to
    /// `to` and looked at every 50 ms: its presses and where it ends.
    fn seek(from: f64, to: f64, size: f64) -> (usize, f64, bool) {
        let t0 = Instant::now();
        let mut s = Seek::new(2, to, t0);
        let mut beat = from;
        let mut presses = 0;
        for i in 0..400 {
            let now = t0 + Duration::from_millis(i * 50);
            match s.look(beat, now) {
                (Some(Button::JumpForward(2)), _) => {
                    beat += size;
                    presses += 1;
                }
                (Some(Button::JumpBack(2)), _) => {
                    beat -= size;
                    presses += 1;
                }
                (Some(other), _) => panic!("{other:?}"),
                (None, true) => return (presses, beat, true),
                (None, false) => {}
            }
        }
        (presses, beat, false)
    }

    /// **A seek jumps to its beat**: forward from the cue in 4-beat jumps,
    /// back when past it, nothing when there.
    #[test]
    fn a_seek_jumps_to_its_beat() {
        assert_eq!(seek(0.0, 64.0, 4.0), (16, 64.0, true));
        assert_eq!(seek(96.0, 64.0, 16.0), (2, 64.0, true));
        assert_eq!(seek(0.0, 280.0, 4.0), (70, 280.0, true), "over 8 s of it");
        assert_eq!(seek(64.0, 64.0, 4.0), (0, 64.0, true));
    }

    /// **A jump that cannot land does not hunt**: with 8-beat jumps, a
    /// target 4 beats off a whole jump stops within one.
    #[test]
    fn a_jump_that_cannot_land_does_not_hunt() {
        let (presses, beat, over) = seek(0.0, 36.0, 8.0);
        assert!(over);
        assert!((beat - 36.0).abs() <= 4.0, "{beat}");
        assert!(presses <= 5, "{presses}");
    }

    /// **A deck that does not move is let go** once the seek's time is up.
    #[test]
    fn a_deck_that_does_not_move_is_let_go() {
        let t0 = Instant::now();
        let mut s = Seek::new(1, 32.0, t0);
        assert_eq!(s.look(0.0, t0).0, Some(Button::JumpForward(1)));
        assert_eq!(s.look(0.0, t0 + GIVE_UP), (None, true));
    }
}
