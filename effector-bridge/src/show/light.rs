//! A light as a show places it: the bulb, and where it stands in the room as
//! the patterns read it — its bearing round the room's middle (what a beam
//! turns through), its depth from the glass (what a tide runs along) and its
//! track (what call and response takes turns between). A score carries them,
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
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Four lights round a square room: two on the lounge track down the east
    /// side, two on the desk track down the west, north ones by the glass.
    pub fn square() -> Vec<Light> {
        let at = |name: &str, angle, depth, run: &str| Light {
            name: name.into(),
            angle,
            depth,
            run: run.into(),
        };
        vec![
            at("wiz_000001", 45.0, 0.0, "lounge"),
            at("wiz_000002", 135.0, 1.0, "lounge"),
            at("wiz_000008", 225.0, 1.0, "desk"),
            at("wiz_000005", 315.0, 0.0, "desk"),
        ]
    }

    /// **A light is written as a score writes it**, and nothing else is
    /// taken for one.
    #[test]
    fn a_light_reads_as_a_score_writes_it() {
        let json = r#"{"name":"wiz_000001","angle":45.0,"depth":0.0,"run":"lounge"}"#;
        let l: Light = serde_json::from_str(json).unwrap();
        assert_eq!(l, square()[0]);
        assert_eq!(serde_json::to_string(&l).unwrap(), json);
        assert!(serde_json::from_str::<Light>(
            r#"{"name":"x","angle":1,"depth":0,"run":"a","aim":2}"#
        )
        .is_err());
    }
}
