//! What a look asks of one light: the bulb's own white at a temperature, at
//! a brightness — none at all being the light off.

use serde::{Deserialize, Serialize};

/// No light that falls on a face is warmer than this (`docs/house_lights.md`
/// §4.3): warmer, beside the screens and the last of the daylight, it tints
/// a face red.
pub const NEUTRAL: u16 = 4000;

/// One light's white.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Target {
    /// Its temperature, in kelvin, to the hundred.
    pub kelvin: u16,
    /// Its brightness, in percent; 0 is off.
    pub level: u8,
}

impl Target {
    pub const OFF: Target = Target {
        kelvin: 2700,
        level: 0,
    };

    /// `kelvin` at `level` (0 to 1), the temperature to the hundred and the
    /// brightness to the percent.
    pub fn new(kelvin: f64, level: f64) -> Target {
        Target {
            kelvin: ((kelvin / 100.0).round() * 100.0).clamp(2200.0, 6500.0) as u16,
            level: (level.clamp(0.0, 1.0) * 100.0).round() as u8,
        }
    }

    pub fn is_off(self) -> bool {
        self.level == 0
    }

    /// Whether `other` is far enough from it to be worth a change: a light
    /// going on or off, its brightness by 3 points or its white by 200 K.
    pub fn moved(self, other: Target) -> bool {
        if self.is_off() || other.is_off() {
            return self.is_off() != other.is_off();
        }
        self.level.abs_diff(other.level) >= 3 || self.kelvin.abs_diff(other.kelvin) >= 200
    }

    /// It as a score writes it, on light `light`.
    pub fn layer(self, light: &str) -> String {
        format!(
            "white {} @{} on {light}",
            self.kelvin,
            f64::from(self.level) / 100.0
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A target is its white to the hundred and its brightness to the
    /// percent**, held to what a bulb's white makes.
    #[test]
    fn a_target_is_rounded_to_what_shows() {
        assert_eq!(
            Target::new(2741.0, 0.354),
            Target {
                kelvin: 2700,
                level: 35
            }
        );
        assert_eq!(Target::new(9000.0, 2.0).kelvin, 6500);
        assert_eq!(
            Target::new(1500.0, -1.0),
            Target {
                kelvin: 2200,
                level: 0
            }
        );
        assert!(Target::new(1500.0, -1.0).is_off());
    }

    /// **A change is worth sending when a light goes on or off, or moves by
    /// what an eye sees.**
    #[test]
    fn a_change_is_worth_sending_when_seen() {
        let t = Target::new(3000.0, 0.4);
        assert!(!t.moved(Target::new(3100.0, 0.42)));
        assert!(t.moved(Target::new(3000.0, 0.43)));
        assert!(t.moved(Target::new(3200.0, 0.4)));
        assert!(t.moved(Target::OFF));
        assert!(!Target::OFF.moved(Target::new(5000.0, 0.0)));
    }

    /// **A target is written as the score's white layer.**
    #[test]
    fn a_target_is_its_layer() {
        assert_eq!(
            Target::new(2700.0, 0.35).layer("wiz_d422c8"),
            "white 2700 @0.35 on wiz_d422c8"
        );
        assert_eq!(Target::OFF.layer("wiz_1"), "white 2700 @0 on wiz_1");
    }
}
