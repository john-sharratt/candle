//! A tempo ride (§5.3): one deck's tempo moved to a target slowly enough not
//! to be heard, by rekordbox's tempo step buttons — relative, so the ride
//! needs no knowledge of the deck's tempo range — pressed whenever the tempo
//! the reader sees falls behind a straight line from where it began to the
//! target. It only ever presses toward the target, waiting while it is ahead
//! of its line, and the first press measures rekordbox's step, so the ride
//! holds the line within a step and never wobbles about it.

use std::time::{Duration, Instant};

use crate::control::Button;

/// The closest a ride holds its line before it knows rekordbox's step.
pub const TOLERANCE: f32 = 0.05;
/// The least time between presses: the tempo a press made is read before the
/// next.
pub const PRESS_GAP: Duration = Duration::from_millis(80);
/// How long past its time a ride may take to arrive before it is let go.
pub const GRACE: Duration = Duration::from_secs(4);

/// One deck's tempo on its way to `to`.
#[derive(Debug, Clone, Copy)]
pub struct Ride {
    pub deck: u8,
    pub to: f32,
    pub seconds: f64,
    start: Instant,
    /// The tempo it began from, read at its first look.
    from: Option<f32>,
    /// The last press: when, and the tempo before it.
    pressed: Option<(Instant, f32)>,
    /// How far one press moves the tempo, once seen.
    step: Option<f32>,
}

impl Ride {
    pub fn new(deck: u8, to: f32, seconds: f64, start: Instant) -> Ride {
        Ride {
            deck,
            to,
            seconds: seconds.max(0.0),
            start,
            from: None,
            pressed: None,
            step: None,
        }
    }

    /// The tempo the ride should be at `now`.
    fn line(&self, from: f32, now: Instant) -> f32 {
        let f = match self.seconds > 0.0 {
            true => (now.duration_since(self.start).as_secs_f64() / self.seconds).min(1.0) as f32,
            false => 1.0,
        };
        from + (self.to - from) * f
    }

    /// The button to press at `now`, with the deck at `bpm`, if any; and
    /// whether the ride is over.
    pub fn look(&mut self, bpm: f32, now: Instant) -> (Option<Button>, bool) {
        let from = *self.from.get_or_insert(bpm);
        if let Some((at, before)) = self.pressed {
            if now.duration_since(at) < PRESS_GAP {
                return (None, false);
            }
            let moved = (bpm - before).abs();
            if self.step.is_none() && moved > 0.001 {
                self.step = Some(moved);
            }
        }
        let tolerance = self.step.map_or(TOLERANCE, |s| (s * 0.6).max(TOLERANCE));
        let elapsed = now.duration_since(self.start);
        let due = Duration::from_secs_f64(self.seconds);
        let arrived = elapsed >= due && (bpm - self.to).abs() <= tolerance;
        if arrived || elapsed >= due + GRACE {
            return (None, true);
        }
        // How far behind its line the tempo is, toward the target: ahead of
        // the line it waits for the line to catch up, so it never presses back.
        let up = self.to > from;
        let behind = match up {
            true => self.line(from, now) - bpm,
            false => bpm - self.line(from, now),
        };
        if behind <= tolerance {
            return (None, false);
        }
        self.pressed = Some((now, bpm));
        let press = match up {
            true => Button::TempoUp(self.deck),
            false => Button::TempoDown(self.deck),
        };
        (Some(press), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deck whose tempo moves `step` BPM per press, ridden from 128 to 124
    /// over 4 s, looked at every 20 ms: what it presses, and where its tempo
    /// is each second.
    fn ride(step: f32) -> (Vec<f32>, usize, bool) {
        let t0 = Instant::now();
        let mut r = Ride::new(1, 124.0, 4.0, t0);
        let mut bpm = 128.0f32;
        let mut each_second = Vec::new();
        let mut presses = 0;
        let mut over = false;
        for i in 0..=300 {
            let now = t0 + Duration::from_millis(i * 20);
            let (press, done) = r.look(bpm, now);
            match press {
                Some(Button::TempoDown(1)) => {
                    bpm -= step;
                    presses += 1;
                }
                Some(Button::TempoUp(1)) => {
                    bpm += step;
                    presses += 1;
                }
                Some(other) => panic!("{other:?}"),
                None => {}
            }
            if i % 50 == 0 {
                each_second.push(bpm);
            }
            if done {
                over = true;
                break;
            }
        }
        (each_second, presses, over)
    }

    /// **A ride follows its line and arrives**: 128 to 124 in 4 s, a second
    /// at a time within a step of the line, never pressing back up, and over
    /// once there.
    #[test]
    fn a_ride_follows_its_line_and_arrives() {
        let (seconds, presses, over) = ride(0.1);
        assert!(over);
        assert_eq!(presses, 40, "4 BPM in 0.1 steps, none undone");
        for (i, bpm) in seconds.iter().enumerate() {
            let line = 128.0 - i as f32;
            assert!((bpm - line).abs() <= 0.11, "second {i}: {bpm} off {line}");
        }
    }

    /// **A coarse step does not wobble**: with half-BPM steps the ride holds
    /// within one, presses only down, and arrives.
    #[test]
    fn a_coarse_step_does_not_wobble() {
        let (_, presses, over) = ride(0.5);
        assert!(over);
        assert_eq!(presses, 8, "4 BPM in 0.5 steps, none undone");
    }

    /// **A deck that does not answer is let go** once the ride's time and the
    /// grace are past.
    #[test]
    fn a_deck_that_does_not_answer_is_let_go() {
        let t0 = Instant::now();
        let mut r = Ride::new(2, 120.0, 1.0, t0);
        assert_eq!(r.look(124.0, t0).0, None, "on the line at first");
        let late = t0 + Duration::from_secs(6);
        assert_eq!(r.look(124.0, late), (None, true));
    }
}
