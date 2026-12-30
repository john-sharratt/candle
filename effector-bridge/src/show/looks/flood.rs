//! The flood: a colour coming in from the glass, one more light at a time,
//! the newest carrying a swell of white.

use super::house::{kitchen, off, on, MOVING};

/// The order the house fills in.
pub const ORDER: [&str; 10] = [
    "wiz_b2d96c",
    "wiz_d422c8",
    "wiz_b2c544",
    "wiz_b2cd4e",
    "wiz_b2da4e",
    "wiz_b2d404",
    "wiz_b2dbbe",
    "wiz_cd29a0",
    "wiz_b2d486",
    "wiz_ca9b46",
];

/// Its phrases, `beats` a light, and the full house held after them until the
/// next look takes the room.
pub fn text(colour: &str, beats: f64) -> String {
    let half = beats / 2.0;
    let mut lines = Vec::new();
    for k in 0..ORDER.len() {
        let lit = on(&format!("wash {colour} @1"), &ORDER[..=k]);
        for foam in ["@0>.5", "@.5>0"] {
            let newest = on(&format!("wash white {foam}"), &ORDER[k..=k]);
            lines.push(format!(
                "{half} beats: {} + {} + {lit} + {newest}",
                off(),
                kitchen(0.5)
            ));
        }
    }
    let full = on(&format!("wash {colour} @1"), &MOVING);
    lines.push(format!("4 beats: {full} + {}", kitchen(1.0)));
    lines.join("\n")
}
