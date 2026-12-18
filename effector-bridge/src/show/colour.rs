//! A light's colour as a show draws it, and what a bulb is told for it.
//!
//! A pattern draws each light as a [`Glow`]: red, green and blue from 0 to 1,
//! where the brightest channel is how bright the light is. Glows add where
//! beams cross, so two beams passing blend. A bulb is told the glow's hue at
//! full channel and its brightness as the dimming; a glow too faint to show is
//! black with the bulb left on, so the next flash needs no power-on.
//!
//! A score names a colour as `#rrggbb`, `hue:<degrees>`, `white` or `black`.

use crate::proto::wiz::{Pilot, DIM_FLOOR};

/// A light's colour and brightness: each channel from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glow(pub [f64; 3]);

/// The faintest glow a bulb is lit for; below it the light is black.
pub const FAINTEST: f64 = 0.06;

/// Black, with the bulb left on: what a dark light is told.
pub const BLACK: Pilot = Pilot::Colour {
    r: 0,
    g: 0,
    b: 0,
    dimming: DIM_FLOOR,
};

impl Glow {
    pub const DARK: Glow = Glow([0.0; 3]);
    pub const WHITE: Glow = Glow([1.0; 3]);

    /// The glow of `(r, g, b)` at full.
    pub fn rgb(r: u8, g: u8, b: u8) -> Glow {
        Glow([
            f64::from(r) / 255.0,
            f64::from(g) / 255.0,
            f64::from(b) / 255.0,
        ])
    }

    /// The fully saturated colour at `degrees` round the colour wheel: red at
    /// 0, green at 120, blue at 240.
    pub fn hue(degrees: f64) -> Glow {
        let h = degrees.rem_euclid(360.0) / 60.0;
        let x = 1.0 - (h % 2.0 - 1.0).abs();
        Glow(match h as u32 {
            0 => [1.0, x, 0.0],
            1 => [x, 1.0, 0.0],
            2 => [0.0, 1.0, x],
            3 => [0.0, x, 1.0],
            4 => [x, 0.0, 1.0],
            _ => [1.0, 0.0, x],
        })
    }

    /// The colour of white light at `kelvin`, made from red, green and blue
    /// at full: what a white is blended through when it meets a colour.
    /// Tanner Helland's fit to the black body's colours.
    pub fn kelvin(kelvin: f64) -> Glow {
        let t = kelvin.clamp(1_000.0, 40_000.0) / 100.0;
        let r = if t <= 66.0 {
            255.0
        } else {
            329.698_727_446 * (t - 60.0).powf(-0.133_204_759_2)
        };
        let g = if t <= 66.0 {
            99.470_802_586_1 * t.ln() - 161.119_568_166_1
        } else {
            288.122_169_528_3 * (t - 60.0).powf(-0.075_514_849_2)
        };
        let b = if t >= 66.0 {
            255.0
        } else if t <= 19.0 {
            0.0
        } else {
            138.517_731_223_1 * (t - 10.0).ln() - 305.044_792_730_7
        };
        Glow([r, g, b].map(|c| c.clamp(0.0, 255.0) / 255.0))
    }

    /// A colour as a score names it: `#rrggbb`, `hue:<degrees>`, `white` or
    /// `black`.
    pub fn parse(s: &str) -> Result<Glow, String> {
        let s = s.trim();
        if let Some(hex) = s.strip_prefix('#') {
            let ok = hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit());
            if !ok {
                return Err(format!("`{s}` is no colour: `#` and six hex digits"));
            }
            let at = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).unwrap_or(0);
            return Ok(Glow::rgb(at(0), at(2), at(4)));
        }
        if let Some(deg) = s.strip_prefix("hue:") {
            return deg
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|d| d.is_finite())
                .map(Glow::hue)
                .ok_or_else(|| format!("`{s}` is no colour: `hue:` and degrees"));
        }
        match s {
            "white" => Ok(Glow::WHITE),
            "black" => Ok(Glow::DARK),
            _ => Err(format!(
                "`{s}` is no colour: `#rrggbb`, `hue:<degrees>`, `white` or `black`"
            )),
        }
    }

    /// It at `k` of its brightness.
    pub fn times(self, k: f64) -> Glow {
        Glow(self.0.map(|c| c * k))
    }

    /// It and `other` together, each channel held to full.
    pub fn plus(self, other: Glow) -> Glow {
        let [a, b, c] = self.0;
        let [x, y, z] = other.0;
        Glow([(a + x).min(1.0), (b + y).min(1.0), (c + z).min(1.0)])
    }

    /// Between it, at 0, and `other`, at 1.
    pub fn toward(self, other: Glow, t: f64) -> Glow {
        let t = t.clamp(0.0, 1.0);
        let [a, b, c] = self.0;
        let [x, y, z] = other.0;
        Glow([a + (x - a) * t, b + (y - b) * t, c + (z - c) * t])
    }

    /// How bright it is: its brightest channel.
    pub fn level(self) -> f64 {
        self.0.into_iter().fold(0.0, f64::max)
    }

    /// What a bulb is told to show it: its hue at full channel, its
    /// brightness as the dimming, black when it is too faint to show.
    pub fn pilot(self) -> Pilot {
        let level = self.level().min(1.0);
        if level < FAINTEST {
            return BLACK;
        }
        let [r, g, b] = self.0.map(|c| (c.max(0.0) / level * 255.0).round() as u8);
        let dimming = ((level * 100.0).round() as u8).max(DIM_FLOOR);
        Pilot::Colour { r, g, b, dimming }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn colour(r: u8, g: u8, b: u8, dimming: u8) -> Pilot {
        Pilot::Colour { r, g, b, dimming }
    }

    /// **The wheel's primaries and secondaries are where they belong.**
    #[test]
    fn the_wheel_turns_through_the_colours() {
        assert_eq!(Glow::hue(0.0), Glow([1.0, 0.0, 0.0]));
        assert_eq!(Glow::hue(120.0), Glow([0.0, 1.0, 0.0]));
        assert_eq!(Glow::hue(240.0), Glow([0.0, 0.0, 1.0]));
        assert_eq!(Glow::hue(60.0), Glow([1.0, 1.0, 0.0]));
        assert_eq!(Glow::hue(300.0), Glow([1.0, 0.0, 1.0]));
        assert_eq!(Glow::hue(-120.0), Glow::hue(240.0), "round the wheel");
        assert_eq!(Glow::hue(480.0), Glow::hue(120.0));
    }

    /// **A score's colours read as they are written**, and anything else is
    /// refused saying what a colour is.
    #[test]
    fn a_scores_colours_read() {
        assert_eq!(Glow::parse("#ff0033"), Ok(Glow::rgb(255, 0, 51)));
        assert_eq!(Glow::parse(" hue:240 "), Ok(Glow::hue(240.0)));
        assert_eq!(Glow::parse("white"), Ok(Glow::WHITE));
        assert_eq!(Glow::parse("black"), Ok(Glow::DARK));
        assert!(Glow::parse("#ff00").is_err());
        assert!(Glow::parse("#gg0000").is_err());
        assert!(Glow::parse("hue:north").is_err());
        assert_eq!(
            Glow::parse("teal"),
            Err("`teal` is no colour: `#rrggbb`, `hue:<degrees>`, `white` or `black`".into())
        );
    }

    /// **A bulb is told the glow's hue at full and its brightness as the
    /// dimming.**
    #[test]
    fn a_glow_is_told_as_hue_and_dimming() {
        assert_eq!(Glow::hue(240.0).times(0.5).pilot(), colour(0, 0, 255, 50));
        assert_eq!(Glow([0.4, 0.2, 0.0]).pilot(), colour(255, 128, 0, 40));
        assert_eq!(Glow::WHITE.pilot(), colour(255, 255, 255, 100));
        assert_eq!(
            Glow::hue(0.0).times(0.08).pilot(),
            colour(255, 0, 0, 10),
            "faint, at the bulb's floor"
        );
    }

    /// **A white's colour runs from amber to blue-white**, as the black body
    /// does: warm white is full red with less green and less blue still.
    #[test]
    fn a_whites_colour_follows_the_black_body() {
        assert_eq!(Glow::kelvin(2700.0).pilot(), colour(255, 167, 87, 100));
        assert_eq!(Glow::kelvin(4000.0).pilot(), colour(255, 206, 166, 100));
        assert_eq!(Glow::kelvin(6600.0).pilot(), colour(255, 255, 255, 100));
        assert_eq!(Glow::kelvin(1500.0).pilot(), colour(255, 108, 0, 100));
    }

    /// **Too faint to show is black, the bulb left on.**
    #[test]
    fn too_faint_is_black() {
        assert_eq!(Glow::DARK.pilot(), BLACK);
        assert_eq!(Glow::WHITE.times(0.05).pilot(), BLACK);
        assert_eq!(BLACK, colour(0, 0, 0, 10));
    }

    /// **Glows add where beams cross, each channel held to full**, and a fade
    /// runs between two.
    #[test]
    fn glows_add_and_fade() {
        let crossed = Glow::hue(0.0).times(0.7).plus(Glow::hue(0.0).times(0.6));
        assert_eq!(crossed, Glow([1.0, 0.0, 0.0]));
        assert_eq!(Glow::hue(0.0).plus(Glow::hue(240.0)), Glow([1.0, 0.0, 1.0]));
        assert_eq!(Glow::DARK.toward(Glow::WHITE, 0.25), Glow([0.25; 3]));
        assert_eq!(Glow::DARK.toward(Glow::WHITE, 4.0), Glow::WHITE);
    }
}
