//! A white made from a bulb's red, green and blue: what a bulb whose own
//! white LEDs are not to be used is told in place of it
//! (`docs/house_lights.md` §3). The senders — [`super::stage`] and
//! [`crate::profile::wiz`] — do it last, so nothing that draws a look or a
//! show knows of it.

use crate::proto::wiz::{Pilot, KELVIN};

use super::colour::Glow;

/// `pilot` with a white of the bulb's own as the colour of its temperature at
/// the same dimming; any other as it is. One of the bulb's own scenes is made
/// inside the bulb, and stays the bulb's.
pub fn by_rgb(pilot: Pilot) -> Pilot {
    let Pilot::White { kelvin, dimming } = pilot else {
        return pilot;
    };
    let kelvin = kelvin.clamp(*KELVIN.start(), *KELVIN.end());
    match Glow::kelvin(f64::from(kelvin)).pilot() {
        Pilot::Colour { r, g, b, .. } => Pilot::Colour { r, g, b, dimming },
        other => other,
    }
}

/// `pilot` as a bulb is told it: by red, green and blue when it is `rgb_only`.
pub fn fitted(pilot: Pilot, rgb_only: bool) -> Pilot {
    match rgb_only {
        true => by_rgb(pilot),
        false => pilot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A white is its temperature's colour at the dimming asked**, and off,
    /// a colour and a scene are as they were.
    #[test]
    fn a_white_is_made_of_red_green_and_blue() {
        let white = |kelvin, dimming| Pilot::White { kelvin, dimming };
        let colour = |r, g, b, dimming| Pilot::Colour { r, g, b, dimming };
        assert_eq!(by_rgb(white(2700, 60)), colour(255, 167, 87, 60));
        assert_eq!(by_rgb(white(4000, 20)), colour(255, 206, 166, 20));
        assert_eq!(by_rgb(white(9000, 100)), by_rgb(white(6500, 100)));
        for as_it_is in [
            Pilot::Off,
            colour(1, 2, 3, 40),
            Pilot::Scene {
                id: 4,
                speed: 100,
                dimming: 50,
            },
        ] {
            assert_eq!(by_rgb(as_it_is), as_it_is);
        }
        assert_eq!(fitted(white(2700, 60), false), white(2700, 60));
        assert_eq!(fitted(white(2700, 60), true), colour(255, 167, 87, 60));
    }
}
