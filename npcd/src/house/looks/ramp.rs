//! A look coming in before its entry fires (`docs/house_lights.md` §4.8): from
//! the look in force to the entry's, over the minutes before it, whole at the
//! instant it fires.
//!
//! **Where it stands is the clock's alone**: a light at an instant is a share
//! of the way from one look to the other, so a restart, or a show that had the
//! room meanwhile, goes on from where it should be.
//!
//! It is asked a [`STEP_MS`] at a time: each step is the room as it should be
//! at the step's end, faded to until then, so one step's fade ends where the
//! next begins and the last ends on the instant the entry fires.

use super::draw::Look;
use super::target::Target;

/// How long a step is (ms).
pub const STEP_MS: f64 = 60_000.0;

/// A look coming in.
#[derive(Clone, Debug, PartialEq)]
pub struct Ramp {
    /// The look in force until the entry fires.
    pub from: Look,
    /// The entry's look.
    pub to: Look,
    /// When it begins to come in (Unix ms).
    pub start: f64,
    /// When the entry fires: the look is whole (Unix ms).
    pub at: f64,
}

impl Ramp {
    /// How far in the look is at `t`, 0 to 1.
    pub fn share(&self, t: f64) -> f64 {
        ((t - self.start) / (self.at - self.start)).clamp(0.0, 1.0)
    }

    /// The end of the step at `now`: the first at least `least` ms off, the
    /// last being the firing.
    pub fn step_end(&self, now: f64, least: f64) -> f64 {
        let steps = ((now - self.start) / STEP_MS).floor() + 1.0;
        let next = self.start + steps * STEP_MS;
        let short = (now + least - next).max(0.0);
        (next + (short / STEP_MS).ceil() * STEP_MS).min(self.at)
    }

    /// A light `from` in the look in force and `to` in the one coming in, as
    /// it is at `t`.
    pub fn target(&self, from: Target, to: Target, t: f64) -> Target {
        from.toward(to, self.share(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: f64 = 60_000.0;

    fn hour() -> Ramp {
        Ramp {
            from: Look::Day,
            to: Look::named("evening"),
            start: 0.0,
            at: 60.0 * MINUTE,
        }
    }

    fn t(kelvin: u16, level: u8) -> Target {
        Target { kelvin, level }
    }

    /// **A light goes evenly from one look to the other**: as it was at the
    /// start, halfway at the middle, whole at the end and after it.
    #[test]
    fn a_light_goes_evenly() {
        let r = hour();
        let at = |m: f64| r.target(t(4000, 20), t(2700, 60), m * MINUTE);
        assert_eq!(at(-5.0), t(4000, 20));
        assert_eq!(at(0.0), t(4000, 20));
        assert_eq!(at(15.0), t(3700, 30));
        assert_eq!(at(30.0), t(3400, 40));
        assert_eq!(at(60.0), t(2700, 60));
        assert_eq!(at(90.0), t(2700, 60));
    }

    /// **No light goes down on its way up**: minute by minute, a light never
    /// moves by more than two points.
    #[test]
    fn no_minute_is_a_jump() {
        let r = hour();
        for to in [60, 70, 80, 100] {
            let at = |m: u32| r.target(Target::OFF, t(2700, to), f64::from(m) * MINUTE);
            for m in 2..=60 {
                let (was, now) = (at(m - 1).level, at(m).level);
                assert!(now >= was && now - was <= 2, "{to}: {was} to {now}");
            }
        }
    }

    /// **A step ends on the minute and the last at the firing**; one asked to
    /// be longer ends on a later minute.
    #[test]
    fn a_step_ends_on_the_minute() {
        let r = hour();
        assert_eq!(r.step_end(0.0, 0.0), MINUTE);
        assert_eq!(r.step_end(1_500.0, 0.0), MINUTE);
        assert_eq!(r.step_end(MINUTE, 0.0), 2.0 * MINUTE);
        assert_eq!(r.step_end(50_000.0, 10_000.0), MINUTE);
        assert_eq!(r.step_end(50_001.0, 10_000.0), 2.0 * MINUTE);
        assert_eq!(r.step_end(59.5 * MINUTE, 0.0), 60.0 * MINUTE);
        assert_eq!(r.step_end(59.9 * MINUTE, 10_000.0), 60.0 * MINUTE);
    }
}
