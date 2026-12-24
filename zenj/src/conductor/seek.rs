//! A seek (§5.3): a cued deck moved to the beat its track enters from, by
//! rekordbox's beat jump buttons, pressed while the beat the reader sees is
//! short of or past the target: the longest of [`JUMPS`] that does not pass
//! it, down to a beat at a time. rekordbox cues a track where its file
//! starts, whatever beat of a bar that is, so a seek is what puts a deck on
//! its bars.

use std::time::{Duration, Instant};

use crate::control::{Button, JUMPS};

/// How close to its target a seek counts as there, in beats: beat sync
/// brings the rest into phase as the deck starts.
pub const NEAR: f64 = 0.5;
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
}

impl Seek {
    pub fn new(deck: u8, to: f64, start: Instant) -> Seek {
        Seek {
            deck,
            to,
            moved: start,
            jumped: None,
        }
    }

    /// The button to press at `now`, with the deck at `beat`, if any; and
    /// whether the seek is over.
    pub fn look(&mut self, beat: f64, now: Instant) -> (Option<Button>, bool) {
        if let Some((at, before)) = self.jumped {
            if (beat - before).abs() > 0.01 {
                self.moved = now;
            }
            if now.duration_since(at) < JUMP_GAP {
                return (None, false);
            }
        }
        if now.duration_since(self.moved) >= GIVE_UP {
            return (None, true);
        }
        let off = self.to - beat;
        if off.abs() <= NEAR {
            return (None, true);
        }
        self.jumped = Some((now, beat));
        let by = JUMPS
            .into_iter()
            .find(|&n| f64::from(n) <= off.abs() + NEAR)
            .unwrap_or(1);
        let press = match off > 0.0 {
            true => Button::JumpForward(self.deck, by),
            false => Button::JumpBack(self.deck, by),
        };
        (Some(press), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A paused deck at `from` sought to `to` and looked at every 50 ms: its
    /// presses, where it ends, and whether the seek is over.
    fn seek(from: f64, to: f64) -> (usize, f64, bool) {
        let t0 = Instant::now();
        let mut s = Seek::new(2, to, t0);
        let mut beat = from;
        let mut presses = 0;
        for i in 0..400 {
            let now = t0 + Duration::from_millis(i * 50);
            match s.look(beat, now) {
                (Some(Button::JumpForward(2, n)), _) => {
                    beat += f64::from(n);
                    presses += 1;
                }
                (Some(Button::JumpBack(2, n)), _) => {
                    beat -= f64::from(n);
                    presses += 1;
                }
                (Some(other), _) => panic!("{other:?}"),
                (None, true) => return (presses, beat, true),
                (None, false) => {}
            }
        }
        (presses, beat, false)
    }

    /// **A seek jumps to its beat**: by the longest jumps that do not pass
    /// it, back when past it, nothing when there.
    #[test]
    fn a_seek_jumps_to_its_beat() {
        assert_eq!(seek(0.0, 64.0), (4, 64.0, true));
        assert_eq!(seek(96.0, 60.0), (3, 60.0, true));
        assert_eq!(seek(0.0, 280.0), (19, 280.0, true));
        assert_eq!(seek(64.0, 64.0), (0, 64.0, true));
    }

    /// **A track cued off its bars is put on them**: two beats before its
    /// first downbeat it is moved two, and three before, on its way to beat
    /// 32, it lands on 32 and not a beat either side; off its beats by a part
    /// of one, it ends on the nearest.
    #[test]
    fn a_track_cued_off_its_bars_is_put_on_them() {
        assert_eq!(seek(-2.0, 0.0), (2, 0.0, true));
        assert_eq!(seek(-3.0, 32.0), (5, 32.0, true));
        assert_eq!(seek(-2.25, 0.0), (2, -0.25, true));
        assert_eq!(seek(-2.75, 0.0), (3, 0.25, true));
    }

    /// **A deck that does not move is let go** once the seek's time is up.
    #[test]
    fn a_deck_that_does_not_move_is_let_go() {
        let t0 = Instant::now();
        let mut s = Seek::new(1, 32.0, t0);
        assert_eq!(s.look(0.0, t0).0, Some(Button::JumpForward(1, 16)));
        assert_eq!(s.look(0.0, t0 + GIVE_UP), (None, true));
    }
}
