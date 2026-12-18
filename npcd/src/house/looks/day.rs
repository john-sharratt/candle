//! The day look (`docs/house_lights.md` §4.2): the room faces the sun across
//! the glass, so by day it is brightest by the glass and darkest at its far
//! side. The day look fills the gradient the daylight leaves — nothing by the
//! glass while the sun is up, more the farther a light stands from it and the
//! lower the sun — in a white that follows the daylight's, cooler at midday
//! and warmer toward evening, so the filled side never looks a different
//! colour from the side the window lights.

use super::target::Target;

/// How far from the glass, as a share of the room's depth, the daylight
/// reaches on its own: the lights nearer than this stay off by day.
pub const BY_GLASS: f64 = 0.25;

/// The sun's height, in degrees, at which the day is as bright as it gets.
pub const HIGH_SUN: f64 = 50.0;

/// How much a dull day lifts the fill (`lights_day brighter`).
pub const LIFT: f64 = 0.25;

/// The fill for a light `depth` from the glass (0 by it, 1 at the far
/// side) with the sun `elevation` degrees up; lifted on a dull day.
pub fn fill(depth: f64, elevation: f64, brighter: bool) -> Target {
    let high = (elevation / HIGH_SUN).clamp(0.0, 1.0);
    let kelvin = 2700.0 + 2300.0 * high;
    if depth < BY_GLASS {
        return Target::new(kelvin, 0.0);
    }
    let reach = ((depth - BY_GLASS) / (1.0 - BY_GLASS)).clamp(0.0, 1.0);
    let lift = if brighter { LIFT } else { 0.0 };
    Target::new(kelvin, reach * (0.25 + 0.45 * (1.0 - high)) + lift)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(kelvin: u16, level: u8) -> Target {
        Target { kelvin, level }
    }

    /// **By the glass is off while the sun is up; the far side is filled, the
    /// more the lower the sun, in a white that warms as it falls.**
    #[test]
    fn the_fill_follows_the_daylight() {
        assert_eq!(fill(0.1, 60.0, false), t(5000, 0), "by the glass");
        assert_eq!(fill(1.0, 60.0, false), t(5000, 25), "far side, midday");
        assert_eq!(fill(1.0, 10.0, false), t(3200, 61), "far side, late");
        assert_eq!(fill(0.625, 10.0, false), t(3200, 31), "halfway");
        assert_eq!(fill(1.0, 0.0, false), t(2700, 70), "the sun on the horizon");
    }

    /// **A dull day lifts the fill** where the fill reaches; the glass side
    /// stays off.
    #[test]
    fn a_dull_day_lifts_the_fill() {
        assert_eq!(fill(1.0, 60.0, true), t(5000, 50));
        assert_eq!(fill(0.1, 60.0, true), t(5000, 0));
        assert_eq!(fill(1.0, 0.0, true).level, 95);
    }
}
