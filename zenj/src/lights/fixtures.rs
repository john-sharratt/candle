//! The fixture map (§9.1, `docs/house_lights.md` §3): the room's plan — the
//! mind's `house/front-room/room.json` — read for its spots. Every spot the
//! plan names a bulb for is a fixture: which bulb it is, where it stands, its
//! place around the room's loop, its track, and what it points at. A spot with
//! no bulb is a plain bulb, in the room but not driven.
//!
//! A bulb is named as WiZ names it (`wiz_d422c8`, the last three octets of its
//! hardware address); where it is on the network is learned by asking
//! (`super::find`), never written here. A plan is refused when it is ambiguous:
//! a spot or a bulb twice.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use effector_bridge::proto::wiz_discover::name;
use serde::Deserialize;

/// What a bulb points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Aim {
    /// Something on the floor: the table, where a hit lands.
    Floor,
    /// A wall or a pillar: a wash that stays off faces.
    Wall,
    /// The hands at the decks.
    Decks,
    /// The room, softly.
    Wash,
}

impl Aim {
    pub fn name(self) -> &'static str {
        match self {
            Aim::Floor => "floor",
            Aim::Wall => "wall",
            Aim::Decks => "decks",
            Aim::Wash => "wash",
        }
    }
}

/// One bulb, where it stands in the room.
#[derive(Debug, Clone, PartialEq)]
pub struct Fixture {
    /// The spot's number, as the plan and the house call it.
    pub id: String,
    /// The bulb in it, as WiZ names it.
    pub bulb: String,
    /// Its place around the room's loop, clockwise from north: what a chase
    /// and a rotation walk.
    pub pos: u32,
    /// Which track it hangs on, by the plan's order of tracks.
    pub run: u32,
    pub aim: Aim,
    /// The groups a scene reaches it through: its track.
    pub tags: Vec<String>,
    /// Where it stands, in centimetres from the room's north-west corner.
    pub at: (f64, f64),
    /// Its bearing from the middle of the room's lights, degrees clockwise
    /// from north.
    pub angle: f64,
}

impl Fixture {
    /// Whether `group` names it: one of its tags, or its aim.
    pub fn in_group(&self, group: &str) -> bool {
        self.aim.name() == group || self.tags.iter().any(|t| t == group)
    }

    /// Whether the bulb at hardware address `mac` is its bulb.
    pub fn is(&self, mac: &str) -> bool {
        name(mac) == self.bulb
    }
}

#[derive(Deserialize)]
struct Plan {
    #[serde(default)]
    tracks: Vec<PlanTrack>,
    #[serde(default)]
    spots: Vec<PlanSpot>,
}

#[derive(Deserialize)]
struct PlanTrack {
    id: String,
}

#[derive(Deserialize)]
struct PlanSpot {
    id: String,
    track: String,
    at: [f64; 2],
    #[serde(default)]
    aim_target: Option<String>,
    #[serde(default)]
    bulb: Option<String>,
}

/// What a spot aims at, from what the plan says it points at and its track.
fn aim_of(s: &PlanSpot) -> Aim {
    match (s.aim_target.as_deref(), s.track.as_str()) {
        (Some(t), _) if t.contains("table") => Aim::Floor,
        (Some(_), _) => Aim::Wall,
        (None, "desk") => Aim::Decks,
        (None, _) => Aim::Wash,
    }
}

/// The bearing of `at` from `mid`, degrees clockwise from north (north is
/// toward smaller `y`).
pub fn bearing(mid: (f64, f64), at: (f64, f64)) -> f64 {
    let (dx, dy) = (at.0 - mid.0, at.1 - mid.1);
    (dx.atan2(-dy).to_degrees() + 360.0) % 360.0
}

/// The bulbs, in the loop's order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Fixtures {
    pub bulbs: Vec<Fixture>,
}

impl Fixtures {
    /// The fixtures of the plan `json`, read from `file`.
    pub fn parse(file: &str, json: &str) -> Result<Fixtures, String> {
        let plan: Plan = serde_json::from_str(json).map_err(|e| format!("{file}: {e}"))?;
        let driven: Vec<&PlanSpot> = plan.spots.iter().filter(|s| s.bulb.is_some()).collect();
        let (mut ids, mut bulbs) = (BTreeSet::new(), BTreeSet::new());
        for s in &plan.spots {
            if !ids.insert(s.id.as_str()) {
                return Err(format!("{file}: the spot `{}` is given twice", s.id));
            }
        }
        for s in &driven {
            let bulb = s.bulb.as_deref().unwrap_or_default();
            if !bulbs.insert(bulb) {
                return Err(format!(
                    "{file}: the bulb `{bulb}` is in two spots, `{}` among them",
                    s.id
                ));
            }
        }
        if driven.is_empty() {
            return Ok(Fixtures::default());
        }
        let n = driven.len() as f64;
        let mid = (
            driven.iter().map(|s| s.at[0]).sum::<f64>() / n,
            driven.iter().map(|s| s.at[1]).sum::<f64>() / n,
        );
        let mut out: Vec<Fixture> = driven
            .iter()
            .map(|s| Fixture {
                id: s.id.clone(),
                bulb: s.bulb.clone().unwrap_or_default(),
                pos: 0,
                run: plan
                    .tracks
                    .iter()
                    .position(|t| t.id == s.track)
                    .unwrap_or(plan.tracks.len()) as u32,
                aim: aim_of(s),
                tags: vec![s.track.clone()],
                at: (s.at[0], s.at[1]),
                angle: bearing(mid, (s.at[0], s.at[1])),
            })
            .collect();
        out.sort_by(|a, b| a.angle.total_cmp(&b.angle));
        for (i, f) in out.iter_mut().enumerate() {
            f.pos = i as u32;
        }
        Ok(Fixtures { bulbs: out })
    }

    /// The plan at `path`; none at all when there is no plan — no bulbs.
    pub fn load(path: &Path) -> Result<Fixtures, String> {
        match fs::read_to_string(path) {
            Ok(text) => Fixtures::parse(&path.display().to_string(), &text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Fixtures::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.bulbs.is_empty()
    }

    pub fn len(&self) -> usize {
        self.bulbs.len()
    }

    /// The bulbs `group` names, by index; every bulb with no group.
    pub fn in_group(&self, group: Option<&str>) -> Vec<usize> {
        (0..self.bulbs.len())
            .filter(|&i| group.is_none_or(|g| self.bulbs[i].in_group(g)))
            .collect()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A plan of four spots round a square room — a desk track down the west
    /// side, a lounge track down the east — and a plain bulb by the door.
    pub const PLAN: &str = r#"{
      "tracks": [{"id": "desk"}, {"id": "lounge"}, {"id": "entrance"}],
      "spots": [
        {"id": "1", "track": "lounge", "at": [800, 200], "bearing": 190, "bulb": "wiz_000001"},
        {"id": "2", "track": "lounge", "at": [800, 800], "aim_target": "dining-table", "bulb": "wiz_000002"},
        {"id": "5", "track": "desk", "at": [200, 200], "bulb": "wiz_000005"},
        {"id": "8", "track": "desk", "at": [200, 800], "aim_target": "pillar", "bulb": "wiz_000008"},
        {"id": "9", "track": "entrance", "at": [100, 1000], "plain": true}
      ]
    }"#;

    /// **The plan's bulbs are the fixtures, in the loop's order clockwise
    /// from north**, each with its track, its aim and its bearing; a plain
    /// bulb is not one.
    #[test]
    fn the_plans_bulbs_are_the_fixtures_round_the_loop() {
        let f = Fixtures::parse("room.json", PLAN).unwrap();
        let ids: Vec<&str> = f.bulbs.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(ids, ["1", "2", "8", "5"], "NE, SE, SW, NW");
        let angles: Vec<f64> = f.bulbs.iter().map(|b| b.angle.round()).collect();
        assert_eq!(angles, [45.0, 135.0, 225.0, 315.0]);
        assert_eq!(f.bulbs[0].pos, 0);
        assert_eq!(f.bulbs[3].pos, 3);
        let aims: Vec<Aim> = f.bulbs.iter().map(|b| b.aim).collect();
        assert_eq!(aims, [Aim::Wash, Aim::Floor, Aim::Wall, Aim::Decks]);
        assert_eq!(f.bulbs[0].run, 1, "the lounge is the plan's second track");
        assert_eq!(f.in_group(Some("desk")), [2, 3]);
        assert_eq!(f.in_group(Some("floor")), [1]);
        assert!(f.bulbs[3].is("00:00:00:00:00:05"));
        assert!(!f.bulbs[3].is("00:00:00:00:00:08"));
    }

    /// **An ambiguous plan is refused**, naming what is given twice.
    #[test]
    fn an_ambiguous_plan_is_refused() {
        let twice_bulb = PLAN.replace("wiz_000008", "wiz_000005");
        assert_eq!(
            Fixtures::parse("f", &twice_bulb).unwrap_err(),
            "f: the bulb `wiz_000005` is in two spots, `8` among them"
        );
        let twice_spot = PLAN.replace(r#""id": "8""#, r#""id": "5""#);
        assert_eq!(
            Fixtures::parse("f", &twice_spot).unwrap_err(),
            "f: the spot `5` is given twice"
        );
        assert!(Fixtures::parse("f", "{").is_err());
    }

    /// **No plan is no bulbs.**
    #[test]
    fn no_plan_is_no_bulbs() {
        let dir = tempfile::tempdir().unwrap();
        assert!(Fixtures::load(&dir.path().join("room.json"))
            .unwrap()
            .is_empty());
    }
}
