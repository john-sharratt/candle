//! The room's plan read for its lights (`docs/house_lights.md` §3): every
//! spot the plan names a bulb for is a light of the show, placed by where it
//! stands — its bearing from the middle of the room's lights, its depth from
//! the glass (the plan's `y`, north being the glass), and its track. A spot
//! with no bulb is not one. A plan is refused when it is ambiguous: a spot or
//! a bulb twice.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use super::light::Light;

#[derive(Deserialize)]
struct Plan {
    #[serde(default)]
    spots: Vec<Spot>,
    #[serde(default)]
    items: Vec<Item>,
}

#[derive(Deserialize)]
struct Spot {
    id: String,
    track: String,
    at: [f64; 2],
    #[serde(default)]
    bulb: Option<String>,
    #[serde(default)]
    bearing: Option<f64>,
    #[serde(default)]
    aim: Option<[f64; 2]>,
    #[serde(default)]
    aim_target: Option<String>,
    #[serde(default)]
    down: bool,
    #[serde(default)]
    rgb_only: bool,
}

#[derive(Deserialize)]
struct Item {
    id: String,
    #[serde(default)]
    rect: Option<[f64; 4]>,
    #[serde(default)]
    circle: Option<[f64; 3]>,
}

/// A rectangle of the plan's floor: its north-west corner, its width east
/// and its depth south, in the plan's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// A lit spot as the plan places it: the light a show draws on, and where
/// the spot is and what it is aimed at, for what a look must leave off.
#[derive(Debug, Clone, PartialEq)]
pub struct Fixture {
    pub light: Light,
    /// The spot's id in the plan: `4`.
    pub spot: String,
    /// Where it hangs on the floor plan.
    pub at: (f64, f64),
    /// Its bearing, degrees clockwise from north, when it has one.
    pub bearing: Option<f64>,
    /// The point it is aimed at, when the plan gives one.
    pub aim: Option<(f64, f64)>,
    /// The item it is aimed at, by its id: `dining-table`.
    pub aim_target: Option<String>,
    /// Aimed straight down.
    pub down: bool,
    /// Its bulb's own white LEDs are not used: its whites are made of red,
    /// green and blue.
    pub rgb_only: bool,
}

/// A room as its plan draws it for its lights: each lit spot, every spot
/// with no bulb by its id, and the footprint of every item by its id.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Room {
    pub fixtures: Vec<Fixture>,
    pub unlit: Vec<String>,
    pub items: BTreeMap<String, Rect>,
}

/// The bearing of `at` from `mid`, degrees clockwise from north (north is
/// toward smaller `y`).
pub fn bearing(mid: (f64, f64), at: (f64, f64)) -> f64 {
    let (dx, dy) = (at.0 - mid.0, at.1 - mid.1);
    (dx.atan2(-dy).to_degrees() + 360.0) % 360.0
}

/// The lights of the plan `json`, read from `file`, in the plan's order.
pub fn lights(file: &str, json: &str) -> Result<Vec<Light>, String> {
    Ok(room(file, json)?
        .fixtures
        .into_iter()
        .map(|f| f.light)
        .collect())
}

/// The room the plan `json` draws, read from `file`: its lit spots in the
/// plan's order, each placed as [`lights`] places it.
pub fn room(file: &str, json: &str) -> Result<Room, String> {
    let plan: Plan = serde_json::from_str(json).map_err(|e| format!("{file}: {e}"))?;
    let items = plan
        .items
        .iter()
        .filter_map(|i| {
            let rect = match (i.rect, i.circle) {
                (Some([x, y, w, h]), _) => Rect { x, y, w, h },
                (None, Some([x, y, r])) => Rect {
                    x: x - r,
                    y: y - r,
                    w: 2.0 * r,
                    h: 2.0 * r,
                },
                (None, None) => return None,
            };
            Some((i.id.clone(), rect))
        })
        .collect();
    let unlit = plan
        .spots
        .iter()
        .filter(|s| s.bulb.is_none())
        .map(|s| s.id.clone())
        .collect();
    let (mut ids, mut bulbs) = (BTreeSet::new(), BTreeSet::new());
    for s in &plan.spots {
        if !ids.insert(s.id.as_str()) {
            return Err(format!("{file}: the spot `{}` is given twice", s.id));
        }
        if let Some(b) = &s.bulb {
            if !bulbs.insert(b.as_str()) {
                return Err(format!(
                    "{file}: the bulb `{b}` is in two spots, `{}` among them",
                    s.id
                ));
            }
        }
    }
    let lit: Vec<&Spot> = plan.spots.iter().filter(|s| s.bulb.is_some()).collect();
    if lit.is_empty() {
        return Ok(Room {
            fixtures: Vec::new(),
            unlit,
            items,
        });
    }
    let n = lit.len() as f64;
    let mid = (
        lit.iter().map(|s| s.at[0]).sum::<f64>() / n,
        lit.iter().map(|s| s.at[1]).sum::<f64>() / n,
    );
    let (near, far) = lit.iter().fold((f64::MAX, f64::MIN), |(lo, hi), s| {
        (lo.min(s.at[1]), hi.max(s.at[1]))
    });
    let span = (far - near).max(1.0);
    let fixtures = lit
        .iter()
        .map(|s| Fixture {
            light: Light {
                name: s.bulb.clone().unwrap_or_default(),
                angle: bearing(mid, (s.at[0], s.at[1])),
                depth: (s.at[1] - near) / span,
                run: s.track.clone(),
                at: [s.at[0] - mid.0, s.at[1] - mid.1],
            },
            spot: s.id.clone(),
            at: (s.at[0], s.at[1]),
            bearing: s.bearing,
            aim: s.aim.map(|[x, y]| (x, y)),
            aim_target: s.aim_target.clone(),
            down: s.down,
            rgb_only: s.rgb_only,
        })
        .collect();
    Ok(Room {
        fixtures,
        unlit,
        items,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &str = r#"{
      "spots": [
        {"id": "1", "track": "lounge", "at": [800, 200], "bulb": "wiz_000001"},
        {"id": "2", "track": "lounge", "at": [800, 800], "bulb": "wiz_000002"},
        {"id": "5", "track": "desk", "at": [200, 200], "bulb": "wiz_000005"},
        {"id": "8", "track": "desk", "at": [200, 800], "bulb": "wiz_000008"},
        {"id": "9", "track": "entrance", "at": [100, 1000]}
      ]
    }"#;

    /// **The plan's bulbs are the lights, each by its bearing from their
    /// middle, its depth from the glass and its track**; a spot with no bulb
    /// is not one.
    #[test]
    fn the_plans_bulbs_are_the_lights() {
        let l = lights("room.json", PLAN).unwrap();
        let names: Vec<&str> = l.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(
            names,
            ["wiz_000001", "wiz_000002", "wiz_000005", "wiz_000008"]
        );
        let angles: Vec<f64> = l.iter().map(|x| x.angle.round()).collect();
        assert_eq!(angles, [45.0, 135.0, 315.0, 225.0]);
        let depths: Vec<f64> = l.iter().map(|x| x.depth).collect();
        assert_eq!(depths, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(l[2].run, "desk");
        assert_eq!(l[0].at, [300.0, -300.0], "from their middle");
    }

    /// **The room is its lit spots with their aims, its spots with no bulb,
    /// and its items' footprints** — a round item by the square round it.
    #[test]
    fn the_room_is_its_spots_aims_and_items() {
        let json = r#"{
          "items": [
            {"id": "tv", "rect": [1050, 230, 44, 320]},
            {"id": "plant", "circle": [890, 70, 40]},
            {"id": "label-only"}
          ],
          "spots": [
            {"id": "2", "track": "lounge", "at": [785, 595], "bearing": 70, "aim": [860, 568], "bulb": "wiz_b2cd4e"},
            {"id": "4", "track": "lounge", "at": [770, 1208], "aim_target": "dining-table", "bulb": "wiz_b2d486"},
            {"id": "13", "track": "kitchen", "at": [-180, 820], "down": true, "bulb": "wiz_cd3138", "rgb_only": true},
            {"id": "14", "track": "kitchen", "at": [-180, 900]}
          ]
        }"#;
        let r = room("room.json", json).unwrap();
        assert_eq!(r.unlit, ["14"]);
        assert_eq!(
            r.items,
            BTreeMap::from([
                (
                    "plant".to_string(),
                    Rect {
                        x: 850.0,
                        y: 30.0,
                        w: 80.0,
                        h: 80.0
                    }
                ),
                (
                    "tv".to_string(),
                    Rect {
                        x: 1050.0,
                        y: 230.0,
                        w: 44.0,
                        h: 320.0
                    }
                ),
            ])
        );
        let [two, four, thirteen] = r.fixtures.as_slice() else {
            panic!("three lit spots")
        };
        assert_eq!(
            (two.spot.as_str(), two.at, two.bearing, two.aim),
            ("2", (785.0, 595.0), Some(70.0), Some((860.0, 568.0)))
        );
        assert_eq!(four.aim_target.as_deref(), Some("dining-table"));
        assert!(thirteen.down && !two.down);
        assert_eq!(thirteen.light.run, "kitchen");
        assert_eq!(
            lights("room.json", json).unwrap(),
            r.fixtures
                .iter()
                .map(|f| f.light.clone())
                .collect::<Vec<_>>()
        );
    }

    /// **An ambiguous plan is refused**, naming what is given twice; a plan
    /// with no bulbs has no lights.
    #[test]
    fn an_ambiguous_plan_is_refused() {
        let twice = PLAN.replace("wiz_000008", "wiz_000005");
        assert_eq!(
            lights("f", &twice).unwrap_err(),
            "f: the bulb `wiz_000005` is in two spots, `8` among them"
        );
        let spot = PLAN.replace(r#""id": "8""#, r#""id": "5""#);
        assert_eq!(
            lights("f", &spot).unwrap_err(),
            "f: the spot `5` is given twice"
        );
        assert!(lights("f", r#"{"spots": []}"#).unwrap().is_empty());
        assert!(lights("f", "{").is_err());
    }
}
