//! A light as a show places it: the bulb, and where it stands in the room as
//! the patterns read it — its bearing round the room's middle (what a beam
//! turns through), its depth from the glass (what a tide runs along), its
//! track (what call and response takes turns between) and its place on the
//! floor (what laps, halves and waves are laid over). A score carries them,
//! worked out from the room's plan by whoever writes it.

use serde::{Deserialize, Serialize};

/// One light of a show.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    /// The bulb, as the house names it: `wiz_d422c8`.
    pub name: String,
    /// Its bearing from the room's middle, degrees clockwise from north.
    pub angle: f64,
    /// How far it stands from the glass: 0 nearest, 1 farthest.
    pub depth: f64,
    /// The track it hangs on: `desk`, `lounge`.
    pub run: String,
    /// Where it hangs, in centimetres east and south of the lights' middle.
    pub at: [f64; 2],
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::show::plan::bearing;

    /// Four lights round a square room: two on the lounge track down the east
    /// side, two on the desk track down the west, north ones by the glass.
    pub fn square() -> Vec<Light> {
        let at = |name: &str, angle, depth, run: &str, at| Light {
            name: name.into(),
            angle,
            depth,
            run: run.into(),
            at,
        };
        vec![
            at("wiz_000001", 45.0, 0.0, "lounge", [100.0, -100.0]),
            at("wiz_000002", 135.0, 1.0, "lounge", [100.0, 100.0]),
            at("wiz_000008", 225.0, 1.0, "desk", [-100.0, 100.0]),
            at("wiz_000005", 315.0, 0.0, "desk", [-100.0, -100.0]),
        ]
    }

    /// Thirteen lights in a room of parts: four down a lounge in the east,
    /// four down a desk track nearer the middle, three in a kitchen to the
    /// west and two by an entrance in the south.
    pub fn house() -> Vec<Light> {
        let runs: [(&str, &[[f64; 2]]); 4] = [
            (
                "lounge",
                &[
                    [500.0, -400.0],
                    [500.0, -100.0],
                    [500.0, 200.0],
                    [500.0, 500.0],
                ],
            ),
            (
                "desk",
                &[[0.0, -550.0], [0.0, -400.0], [0.0, -250.0], [0.0, -100.0]],
            ),
            (
                "kitchen",
                &[[-500.0, -100.0], [-500.0, 0.0], [-500.0, 100.0]],
            ),
            ("entrance", &[[-200.0, 400.0], [-200.0, 550.0]]),
        ];
        let mut lights = Vec::new();
        for (run, places) in runs {
            for &at in places {
                lights.push(Light {
                    name: format!("wiz_{:06}", lights.len()),
                    angle: bearing((0.0, 0.0), (at[0], at[1])),
                    depth: (at[1] + 550.0) / 1100.0,
                    run: run.into(),
                    at,
                });
            }
        }
        lights
    }

    /// **A light is written as a score writes it**, and nothing else is
    /// taken for one.
    #[test]
    fn a_light_reads_as_a_score_writes_it() {
        let json =
            r#"{"name":"wiz_000001","angle":45.0,"depth":0.0,"run":"lounge","at":[100.0,-100.0]}"#;
        let l: Light = serde_json::from_str(json).unwrap();
        assert_eq!(l, square()[0]);
        assert_eq!(serde_json::to_string(&l).unwrap(), json);
        assert!(serde_json::from_str::<Light>(
            r#"{"name":"x","angle":1,"depth":0,"run":"a","at":[0,0],"aim":2}"#
        )
        .is_err());
    }
}
