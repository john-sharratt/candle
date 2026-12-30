//! The pulse: two colours on crossed diagonals, swelling with the beat and
//! trading places at each swell through a third.

use super::house::{kitchen, on, DESK, ENTRANCE, LOUNGE};

/// Two colours John matched, and the one they pass through; `None` for a pair
/// that fades straight across.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    pub a: &'static str,
    pub b: &'static str,
    pub dip: Option<&'static str>,
}

impl Pair {
    pub fn has(&self, colour: &str) -> bool {
        self.a == colour || self.b == colour
    }
}

const fn pair(a: &'static str, b: &'static str, dip: Option<&'static str>) -> Pair {
    Pair { a, b, dip }
}

/// The pairs for any strong section.
pub const GENERAL: [Pair; 4] = [
    pair("blue", "pink", Some("purple")),
    pair("cyan", "pink", Some("purple")),
    pair("blue", "orange", Some("pink")),
    pair("white", "blue", None),
];
/// The more intense parts.
pub const INTENSE: Pair = pair("red", "purple", Some("pink"));
/// Anger.
pub const ANGER: Pair = pair("red", "blue", Some("purple"));

/// Its four phrases, two to a swell: full on the first beat and on every swell
/// after it.
pub fn text(p: Pair) -> String {
    let one = [
        DESK[0],
        DESK[1],
        LOUNGE[2],
        LOUNGE[3],
        ENTRANCE[0],
        ENTRANCE[1],
    ];
    let other = [DESK[2], DESK[3], LOUNGE[0], LOUNGE[1]];
    let sink = |c: &str| format!("wash {c}>{} @1>.25", p.dip.unwrap_or(c));
    let rise = |c: &str| format!("wash {}>{c} @.25>1", p.dip.unwrap_or(c));
    [
        (sink(p.a), sink(p.b)),
        (rise(p.b), rise(p.a)),
        (sink(p.b), sink(p.a)),
        (rise(p.a), rise(p.b)),
    ]
    .iter()
    .map(|(near, far)| {
        format!(
            "1 beat: {} + {} + {}",
            on(near, &one),
            on(far, &other),
            kitchen(1.0)
        )
    })
    .collect::<Vec<_>>()
    .join("\n")
}
