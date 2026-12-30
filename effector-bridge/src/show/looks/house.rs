//! The house's lights as the looks group them (`zenj/kb/nye/lights.md`): the
//! three tracks that move, each from the glass, and the kitchen, which stands
//! white beside them.
//!
//! A look names lights `where` they are: a room without one is drawn without
//! it.

/// The desk track, from the glass.
pub const DESK: [&str; 4] = ["wiz_b2d96c", "wiz_b2c544", "wiz_b2da4e", "wiz_b2d404"];
/// The lounge track, from the glass.
pub const LOUNGE: [&str; 4] = ["wiz_d422c8", "wiz_b2cd4e", "wiz_b2dbbe", "wiz_b2d486"];
/// The entrance, from the glass.
pub const ENTRANCE: [&str; 2] = ["wiz_cd29a0", "wiz_ca9b46"];
/// The kitchen, from the glass.
pub const KITCHEN: [&str; 3] = ["wiz_ca88e4", "wiz_cd3144", "wiz_cd3138"];

/// The tracks a look moves on: all but the kitchen.
pub const MOVING: [&str; 3] = ["desk", "lounge", "entrance"];

/// `layer` on each of `places`, joined.
pub fn on(layer: &str, places: &[&str]) -> String {
    let each: Vec<String> = places
        .iter()
        .map(|p| format!("{layer} where {p}"))
        .collect();
    each.join(" + ")
}

/// The kitchen's white at `level`.
pub fn kitchen(level: f64) -> String {
    format!("white 4000 @{level} where kitchen")
}

/// Every light but the kitchen's switched off.
pub fn off() -> String {
    on("white 4000 @0", &MOVING)
}
