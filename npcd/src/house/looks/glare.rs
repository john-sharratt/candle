//! What a light must leave off while the television is watched
//! (`docs/house_lights.md` §4.4): a spot whose beam, run out along its
//! bearing or toward its aim, crosses the screen would land on it or shine
//! back off it. Worked out from the plan, so a spot re-aimed or added needs
//! no look written for it.

use effector_bridge::show::plan::{Fixture, Rect};

/// The way `f` points across the floor, as a unit step east and south; `None`
/// for a spot aimed straight down or not aimed at all.
fn heading(f: &Fixture) -> Option<(f64, f64)> {
    if f.down {
        return None;
    }
    let (dx, dy) = match (f.bearing, f.aim) {
        (Some(b), _) => {
            let r = b.to_radians();
            (r.sin(), -r.cos())
        }
        (None, Some((x, y))) => (x - f.at.0, y - f.at.1),
        (None, None) => return None,
    };
    let len = dx.hypot(dy);
    (len > 0.0).then(|| (dx / len, dy / len))
}

/// Whether `f`'s beam crosses `screen` on the floor plan.
pub fn crosses(f: &Fixture, screen: Rect) -> bool {
    let Some((dx, dy)) = heading(f) else {
        return false;
    };
    let (mut near, mut far) = (0.0_f64, f64::INFINITY);
    for (from, d, lo, hi) in [
        (f.at.0, dx, screen.x, screen.x + screen.w),
        (f.at.1, dy, screen.y, screen.y + screen.h),
    ] {
        if d.abs() < 1e-12 {
            if from < lo || from > hi {
                return false;
            }
            continue;
        }
        let (a, b) = ((lo - from) / d, (hi - from) / d);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    near <= far
}

#[cfg(test)]
mod tests {
    use super::super::roles::tests::spot;
    use super::*;

    /// The television on the east wall of a made-up room.
    const TV: Rect = Rect {
        x: 1050.0,
        y: 230.0,
        w: 44.0,
        h: 320.0,
    };

    /// **A spot aimed across the screen is caught; one aimed elsewhere, one
    /// pointed straight down and one not aimed are not.**
    #[test]
    fn a_beam_across_the_screen_is_caught() {
        assert!(crosses(
            &spot("2", "lounge", (785.0, 595.0), Some(70.0)),
            TV
        ));
        assert!(!crosses(
            &spot("1", "lounge", (841.0, 321.0), Some(190.0)),
            TV
        ));
        assert!(!crosses(
            &spot("3", "lounge", (770.0, 872.0), Some(150.0)),
            TV
        ));
        assert!(
            !crosses(&spot("x", "lounge", (785.0, 595.0), Some(250.0)), TV),
            "the beam runs away from it"
        );
        let mut down = spot("13", "kitchen", (1070.0, 400.0), Some(90.0));
        down.down = true;
        assert!(!crosses(&down, TV));
        assert!(!crosses(&spot("9", "entrance", (900.0, 400.0), None), TV));
        let mut aimed = spot("8", "desk", (900.0, 400.0), None);
        aimed.aim = Some((1000.0, 400.0));
        assert!(crosses(&aimed, TV), "toward its aim, run on past it");
    }
}
