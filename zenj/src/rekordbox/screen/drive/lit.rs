//! Whether a word on rekordbox's screen is lit (§6.4): rekordbox draws a
//! switched-on button's label in its blue — `LINK` when Ableton Link is on —
//! and an off one in grey or white. Told by the share of the label's drawn
//! pixels that are blue.

use super::super::super::shot::Shot;
use super::super::pixels::Rect;

/// A pixel this bright is part of the label, not the button behind it.
const DRAWN: u32 = 90;
/// The share of the label's pixels that must be blue for it to be lit.
const LIT: f32 = 0.3;

/// Whether the label at `r` in `s` is drawn in blue; `None` when nothing is
/// drawn there.
pub fn lit(s: &Shot, r: Rect) -> Option<bool> {
    let r = r.within(s.width, s.height);
    let (mut drawn, mut blue) = (0u32, 0u32);
    for y in r.y..r.y + r.h {
        for x in r.x..r.x + r.w {
            let p = (y as usize * s.width + x as usize) * 4;
            let [red, green, b] = [s.rgba[p], s.rgba[p + 1], s.rgba[p + 2]].map(u32::from);
            if red.max(green).max(b) < DRAWN {
                continue;
            }
            drawn += 1;
            if b > red + 50 && b > green + 10 {
                blue += 1;
            }
        }
    }
    (drawn > 0).then(|| blue as f32 / drawn as f32 >= LIT)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label(rgb: [u8; 3]) -> Shot {
        // A 10 × 4 label: its middle row drawn, the rest the dark bar.
        let mut rgba = [16u8, 16, 16, 255].repeat(40);
        for x in 0..10 {
            rgba[(10 + x) * 4..(10 + x) * 4 + 3].copy_from_slice(&rgb);
        }
        Shot {
            width: 10,
            height: 4,
            rgba,
        }
    }

    /// **Blue is lit, grey and white are not, dark is nothing**: rekordbox's
    /// LINK on, off, and a box with nothing drawn.
    #[test]
    fn blue_is_lit() {
        let all = Rect::new(0, 0, 10, 4);
        assert_eq!(lit(&label([59, 130, 246]), all), Some(true));
        assert_eq!(lit(&label([150, 150, 150]), all), Some(false));
        assert_eq!(lit(&label([240, 240, 240]), all), Some(false));
        assert_eq!(lit(&label([20, 20, 20]), all), None);
    }
}
