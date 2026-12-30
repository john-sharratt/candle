//! The strobe: every bulb pulses on its own, swelling to white in three
//! steps, cut, and off for longer than it was lit, the next always across the
//! room.

/// The lights that begin on each eighth of a round.
const TURNS: [&[&str]; 8] = [
    &["wiz_b2d486", "wiz_b2d96c"],
    &["wiz_cd3138", "wiz_d422c8"],
    &["wiz_b2da4e"],
    &["wiz_ca9b46", "wiz_b2c544"],
    &["wiz_b2dbbe", "wiz_ca88e4"],
    &["wiz_cd3144"],
    &["wiz_cd29a0", "wiz_b2cd4e"],
    &["wiz_b2d404"],
];
/// Each pulse's steps: just begun, one eighth on, two on.
const SWELLS: [f64; 3] = [0.33, 0.67, 1.0];

/// One round of it: eight sixteenths, two beats of its own tempo.
pub fn text() -> String {
    (0..TURNS.len())
        .map(|k| {
            let mut line = "1/4 beats: white 4000 @0".to_string();
            for (ago, level) in SWELLS.iter().enumerate() {
                for light in TURNS[(k + TURNS.len() - ago) % TURNS.len()] {
                    line.push_str(&format!(" + wash white @{level} where {light}"));
                }
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
}
