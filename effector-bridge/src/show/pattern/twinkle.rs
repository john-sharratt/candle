//! Lights by themselves: a scatter of them glinting and dying away, never the
//! same few twice running, and the whole room breathing. What plays where the
//! music has no beat to hit.

use std::f64::consts::TAU;

use super::super::colour::Glow;
use super::super::light::Light;

/// A number from 0 to 1 that is always the same for `light` on `turn`, and
/// has nothing to do with its neighbours'.
fn chance(light: usize, turn: u64) -> f64 {
    let mut x = (light as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (turn + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Every light's glow at `beat`: `share` of them struck afresh every `every`
/// beats, each dying away before the next.
pub fn twinkle(lights: &[Light], colour: Glow, share: f64, every: f64, beat: f64) -> Vec<Glow> {
    let turn = beat / every;
    let left = 1.0 - turn.fract();
    (0..lights.len())
        .map(|i| match chance(i, turn as u64) < share {
            true => colour.times(left * left),
            false => Glow::DARK,
        })
        .collect()
}

/// How full a breath of `over` beats is at `beat`: empty, full half way, and
/// empty again.
pub fn breath(over: f64, beat: f64) -> f64 {
    0.5 - 0.5 * (TAU * beat / over).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::house;

    /// **A few glint at once, not the same few, and each light has its
    /// turn.**
    #[test]
    fn a_few_glint_at_once() {
        let lights = house();
        let mut turns = vec![0; lights.len()];
        let mut lit = 0;
        for t in 0..64 {
            for (i, g) in twinkle(&lights, Glow::WHITE, 0.25, 1.0, f64::from(t))
                .iter()
                .enumerate()
            {
                if g.level() > 0.0 {
                    assert_eq!(*g, Glow::WHITE);
                    turns[i] += 1;
                    lit += 1;
                }
            }
        }
        let share = f64::from(lit) / (64.0 * 13.0);
        assert!((0.18..0.32).contains(&share), "{share}");
        assert!(turns.iter().all(|n| *n > 4), "{turns:?}");
        let fading = twinkle(&lights, Glow::WHITE, 1.0, 1.0, 0.5);
        assert_eq!(fading, vec![Glow::WHITE.times(0.25); 13]);
    }

    /// **A breath fills and empties.**
    #[test]
    fn a_breath_fills_and_empties() {
        assert_eq!([0.0, 8.0, 16.0].map(|b| breath(16.0, b)), [0.0, 1.0, 0.0]);
    }
}
