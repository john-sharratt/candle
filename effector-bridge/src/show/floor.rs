//! A room with its show, as a page draws it (`docs/zenj.md` §14.1): the
//! plan's walls, the outlines of what stands in it and where each light
//! hangs, beside the timeline the lights play. What the world keeps and the
//! page's server reads back: the server draws the same timeline on the same
//! lights the bulbs are drawn on, so the page shows what they are told.
//!
//! The plan's names, notes and labels are left out: a page is shown to
//! guests, and whose desk is whose is not theirs to read.

use serde::{Deserialize, Serialize};

use super::light::Light;
use super::timeline::Timeline;

/// How a house's lights stand, or are wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lights {
    /// Following the music.
    On,
    /// Dark.
    Off,
    /// Low and warm, whatever plays.
    Dim,
    /// Full white, whatever plays.
    Bright,
    /// The house's own: neither.
    House,
}

/// A stretch of the room's edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wall {
    /// `wall`, `glass`, `door` or `opening`.
    pub kind: String,
    pub from: [f64; 2],
    pub to: [f64; 2],
}

/// The outline of something standing in the room: a rectangle's north-west
/// corner, width and depth, or a circle's middle and radius.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outline {
    Rect([f64; 4]),
    Circle([f64; 3]),
}

/// Where a light hangs, and the way it points in degrees clockwise from
/// north, when it is not straight down.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hung {
    pub name: String,
    pub at: [f64; 2],
    pub bearing: Option<f64>,
}

/// A room's floor.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Floor {
    pub walls: Vec<Wall>,
    pub items: Vec<Outline>,
    pub lights: Vec<Hung>,
}

/// The floor with what its lights play.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Staged {
    pub floor: Floor,
    /// The lights the show is drawn on, in its order.
    pub lights: Vec<Light>,
    pub timeline: Timeline,
}

#[derive(Deserialize)]
struct Item {
    #[serde(default)]
    rect: Option<[f64; 4]>,
    #[serde(default)]
    circle: Option<[f64; 3]>,
}

#[derive(Deserialize)]
struct Spot {
    at: [f64; 2],
    #[serde(default)]
    bulb: Option<String>,
    #[serde(default)]
    bearing: Option<f64>,
}

#[derive(Deserialize)]
struct Plan {
    #[serde(default)]
    walls: Vec<Wall>,
    #[serde(default)]
    items: Vec<Item>,
    #[serde(default)]
    spots: Vec<Spot>,
}

/// The floor the plan `json` draws, read from `file`.
pub fn floor(file: &str, json: &str) -> Result<Floor, String> {
    let plan: Plan = serde_json::from_str(json).map_err(|e| format!("{file}: {e}"))?;
    let outline = |i: &Item| {
        let rect = i.rect.map(Outline::Rect);
        rect.or_else(|| i.circle.map(Outline::Circle))
    };
    let hung = |s: Spot| {
        Some(Hung {
            name: s.bulb?,
            at: s.at,
            bearing: s.bearing,
        })
    };
    Ok(Floor {
        walls: plan.walls,
        items: plan.items.iter().filter_map(outline).collect(),
        lights: plan.spots.into_iter().filter_map(hung).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A floor is its walls, outlines and hung lights, and no names**: a
    /// spot with no bulb and an item with no outline are left out.
    #[test]
    fn a_floor_is_drawn_without_its_names() {
        let json = r#"{
            "name": "home",
            "walls": [{"kind": "glass", "from": [0, 0], "to": [100, 0], "label": "view"}],
            "items": [
                {"id": "desk", "name": "Somebody's desk", "rect": [1, 2, 3, 4]},
                {"id": "table", "circle": [5, 6, 7]},
                {"id": "note"}
            ],
            "spots": [
                {"id": "1", "track": "lounge", "at": [10, 20], "bearing": 90, "bulb": "wiz_1"},
                {"id": "2", "track": "lounge", "at": [30, 40]}
            ]
        }"#;
        let f = floor("room.json", json).unwrap();
        assert_eq!(
            serde_json::to_string(&f).unwrap(),
            r#"{"walls":[{"kind":"glass","from":[0.0,0.0],"to":[100.0,0.0]}],"items":[{"rect":[1.0,2.0,3.0,4.0]},{"circle":[5.0,6.0,7.0]}],"lights":[{"name":"wiz_1","at":[10.0,20.0],"bearing":90.0}]}"#
        );
        assert!(floor("room.json", "{")
            .unwrap_err()
            .starts_with("room.json: "));
    }
}
