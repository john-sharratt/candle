//! What the house's lights show at a moment, in the order they hang round the
//! house, so a ring of LEDs shows a lap of the house as a lap of itself.

use serde::{Deserialize, Serialize};

/// Red, green and blue.
pub type Rgb = [u8; 3];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Glow {
    /// Whether it is the house's own look rather than a show.
    pub calm: bool,
    /// Each light's colour; none while the house is not heard.
    pub lights: Vec<Rgb>,
    /// How a motherboard is to be told it, when a person tries that out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial: Option<Trial>,
}

/// A motherboard's headers tried out: all a person may say of how it is told.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trial {
    /// The one header or zone lit, from 0; every one when not said.
    pub header: Option<u8>,
    pub way: Way,
}

/// How a newer MSI board ([`super::mystic_ports`]) is told its colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    /// Each header's LEDs, a report a header.
    Leds,
    /// A colour for each header, all in the one report of its setup.
    Setup,
    /// The same, at the brightness the setup is otherwise sent with.
    SetupLow,
}

impl Glow {
    /// What the `i`th LED of a row shows. A show is seen light by light, over
    /// and over along the row. A look is one colour, as bright as the house is
    /// on the whole: a computer does not light a house that has gone to bed.
    pub fn led(&self, i: usize) -> Rgb {
        let Some(n) = u32::try_from(self.lights.len()).ok().filter(|n| *n > 0) else {
            return [0; 3];
        };
        if !self.calm {
            return self.lights[i % self.lights.len()];
        }
        let of = |c: usize| self.lights.iter().map(|l| u32::from(l[c])).sum::<u32>() / n;
        [of(0) as u8, of(1) as u8, of(2) as u8]
    }

    /// A row of `n` LEDs.
    pub fn row(&self, n: usize) -> Vec<Rgb> {
        match self.calm {
            true => vec![self.led(0); n],
            false => (0..n).map(|i| self.led(i)).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A show goes round a ring of LEDs as it goes round the house**, and
    /// starts again where the row is longer.
    #[test]
    fn a_show_is_seen_light_by_light() {
        let g = Glow {
            calm: false,
            lights: vec![[255, 0, 0], [0, 0, 0], [0, 0, 255]],
            trial: None,
        };
        assert_eq!(g.row(4), [[255, 0, 0], [0, 0, 0], [0, 0, 255], [255, 0, 0]]);
    }

    /// **A house gone to bed but for one light leaves the computer dim**, and
    /// one that is not heard has nothing to show.
    #[test]
    fn a_look_is_as_bright_as_the_house() {
        let mut lights = vec![[0, 0, 0]; 9];
        lights.push([200, 100, 50]);
        let g = Glow {
            calm: true,
            lights,
            trial: None,
        };
        assert_eq!(g.row(2), [[20, 10, 5]; 2]);
        assert_eq!(Glow::default().row(2), [[0, 0, 0]; 2]);
    }
}
