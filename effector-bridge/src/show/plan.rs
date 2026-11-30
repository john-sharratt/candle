//! The room's plan read for its lights (`docs/house_lights.md` §3): every
//! spot the plan names a bulb for is a light of the show, placed by where it
//! stands — its bearing from the middle of the room's lights, its depth from
//! the glass (the plan's `y`, north being the glass), and its track. A spot
//! with no bulb is not one. A plan is refused when it is ambiguous: a spot or
//! a bulb twice.

use std::collections::BTreeSet;

use serde::Deserialize;

use super::light::Light;

#[derive(Deserialize)]
struct Plan {
    #[serde(default)]
    spots: Vec<Spot>,
}

#[derive(Deserialize)]
struct Spot {
    id: String,
    track: String,
    at: [f64; 2],
    #[serde(default)]
    bulb: Option<String>,
}

/// The bearing of `at` from `mid`, degrees clockwise from north (north is
/// toward smaller `y`).
pub fn bearing(mid: (f64, f64), at: (f64, f64)) -> f64 {
    let (dx, dy) = (at.0 - mid.0, at.1 - mid.1);
    (dx.atan2(-dy).to_degrees() + 360.0) % 360.0
}

/// The lights of the plan `json`, read from `file`, in the plan's order.
pub fn lights(file: &str, json: &str) -> Result<Vec<Light>, String> {
    let plan: Plan = serde_json::from_str(json).map_err(|e| format!("{file}: {e}"))?;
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
        return Ok(Vec::new());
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
    Ok(lit
        .iter()
        .map(|s| Light {
            name: s.bulb.clone().unwrap_or_default(),
            angle: bearing(mid, (s.at[0], s.at[1])),
            depth: (s.at[1] - near) / span,
            run: s.track.clone(),
        })
        .collect())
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
