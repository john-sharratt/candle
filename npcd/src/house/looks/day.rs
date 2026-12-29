//! The day look (`docs/house_lights.md` §4.2): by day the house wants few of
//! its lights. The day look fills what the daylight leaves — nothing by the
//! glass while the sun is up, more the farther a light stands from it, the
//! lower the sun and the thicker the cloud — in a white that follows the
//! daylight's, cooler at midday and warmer toward evening, so the filled side
//! never looks a different colour from the side the window lights. While the
//! sun itself shines in through a window the fill goes out, as far as the
//! cloud lets the sun through.

use super::sun::Sun;
use super::target::Target;

/// How far from the glass, as a share of the room's depth, the daylight
/// reaches on its own: the lights nearer than this stay off by day.
pub const BY_GLASS: f64 = 0.25;

/// The sun's height, in degrees, at which the day is as bright as it gets.
pub const HIGH_SUN: f64 = 50.0;

/// How much a day said to be dull lifts the fill (`lights_day brighter`).
pub const LIFT: f64 = 0.25;

/// The share of the daylight a sky wholly clouded takes away.
pub const CLOUDED: f64 = 0.6;

/// The cloud a sky nobody has read is taken to have.
pub const UNREAD: f64 = 0.5;

/// A fill under this is no help by day: the light is off.
pub const LEAST: f64 = 0.10;

/// The sun shines in through a window while it stands within this many
/// degrees of where the window faces.
pub const ASLANT: f64 = 60.0;

/// The sun shines in through a window while it is under this height, in
/// degrees: higher, it falls down the glass.
pub const STEEP: f64 = 65.0;

/// The day outside, as far as it is known.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sky {
    /// The share of the sky under cloud, 0 to 1, where it has been read.
    pub cloud: Option<f64>,
    /// Whether the day has been said to be dull.
    pub brighter: bool,
}

impl Sky {
    /// The cloud the day is drawn with: a day said to be dull is overcast.
    fn covered(&self) -> f64 {
        match self.brighter {
            true => 1.0,
            false => self.cloud.unwrap_or(UNREAD).clamp(0.0, 1.0),
        }
    }

    /// How far the sun gets through, 0 to 1: wholly under three tenths of
    /// cloud, not at all over seven.
    fn clear(&self) -> f64 {
        ((0.7 - self.covered()) / 0.4).clamp(0.0, 1.0)
    }
}

/// Whether the sun shines in through any of `windows`, each the bearing it
/// faces in degrees clockwise from true north.
pub fn shines_in(sun: Sun, windows: &[f64]) -> bool {
    let up = sun.elevation > 0.0 && sun.elevation < STEEP;
    up && windows.iter().any(|w| {
        let off = (sun.bearing - w).rem_euclid(360.0);
        off.min(360.0 - off) < ASLANT
    })
}

/// The fill for a light `depth` from the glass (0 by it, 1 at the far
/// side) with the sun at `sun`, the house's `windows` facing where they do,
/// under `sky`.
pub fn fill(depth: f64, sun: Sun, windows: &[f64], sky: Sky) -> Target {
    let high = (sun.elevation / HIGH_SUN).clamp(0.0, 1.0);
    let kelvin = 2700.0 + 2300.0 * high;
    if depth < BY_GLASS {
        return Target::new(kelvin, 0.0);
    }
    let reach = ((depth - BY_GLASS) / (1.0 - BY_GLASS)).clamp(0.0, 1.0);
    let daylight = high * (1.0 - CLOUDED * sky.covered());
    let shone = match shines_in(sun, windows) {
        true => sky.clear(),
        false => 0.0,
    };
    let lift = if sky.brighter { LIFT } else { 0.0 };
    let level = reach * (0.10 + 0.40 * (1.0 - daylight)) * (1.0 - shone) + lift;
    Target::new(kelvin, if level < LEAST { 0.0 } else { level })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(kelvin: u16, level: u8) -> Target {
        Target { kelvin, level }
    }

    fn sun(elevation: f64, bearing: f64) -> Sun {
        Sun { elevation, bearing }
    }

    fn cloud(c: f64) -> Sky {
        Sky {
            cloud: Some(c),
            brighter: false,
        }
    }

    const DULL: Sky = Sky {
        cloud: Some(0.0),
        brighter: true,
    };

    /// **By the glass is off while the sun is up; the far side is filled, the
    /// more the lower the sun, in a white that warms as it falls; a fill too
    /// low to help is off.**
    #[test]
    fn the_fill_follows_the_daylight() {
        let at = |depth, up| fill(depth, sun(up, 0.0), &[], cloud(0.0));
        assert_eq!(at(0.1, 60.0), t(5000, 0), "by the glass");
        assert_eq!(at(1.0, 60.0), t(5000, 10), "far side, clear midday");
        assert_eq!(at(0.8, 60.0), t(5000, 0), "nearer, clear midday");
        assert_eq!(at(1.0, 10.0), t(3200, 42), "far side, early");
        assert_eq!(at(0.625, 10.0), t(3200, 21), "halfway");
        assert_eq!(at(1.0, 0.0), t(2700, 50), "the sun on the horizon");
    }

    /// **Cloud thickens the fill**, and a sky nobody has read is half
    /// clouded.
    #[test]
    fn cloud_thickens_the_fill() {
        let at = |sky| fill(1.0, sun(60.0, 0.0), &[], sky).level;
        assert_eq!(at(cloud(1.0)), 34);
        assert_eq!(at(cloud(0.5)), 22);
        assert_eq!(at(Sky::default()), 22);
    }

    /// **The sun shining in puts the fill out**: wholly under a clear sky,
    /// half under a half-clouded one, not at all under a clouded one.
    #[test]
    fn the_sun_shining_in_puts_the_fill_out() {
        let west = [270.0];
        let at = |c| fill(1.0, sun(30.0, 260.0), &west, cloud(c)).level;
        assert_eq!(at(0.1), 0);
        assert_eq!(at(0.3), 0);
        assert_eq!(at(0.5), 17);
        assert_eq!(at(0.9), 39);
    }

    /// **The sun shines in while it stands before a window and not over
    /// it**, across north as anywhere else.
    #[test]
    fn the_sun_shines_in_before_a_window() {
        assert!(shines_in(sun(30.0, 260.0), &[20.0, 270.0]));
        assert!(!shines_in(sun(30.0, 80.0), &[20.0, 270.0]), "behind");
        assert!(!shines_in(sun(70.0, 270.0), &[270.0]), "over it");
        assert!(!shines_in(sun(-1.0, 270.0), &[270.0]), "set");
        assert!(shines_in(sun(30.0, 350.0), &[10.0]));
        assert!(!shines_in(sun(30.0, 260.0), &[]));
    }

    /// **A day said to be dull is overcast and lifted**, whatever was read
    /// and wherever the sun stands; the glass side stays off.
    #[test]
    fn a_day_said_dull_lifts_the_fill() {
        let at = |depth, s| fill(depth, s, &[270.0], DULL);
        assert_eq!(at(1.0, sun(60.0, 0.0)), t(5000, 59));
        assert_eq!(at(1.0, sun(60.0, 270.0)), t(5000, 59));
        assert_eq!(at(0.1, sun(60.0, 0.0)), t(5000, 0));
    }
}
