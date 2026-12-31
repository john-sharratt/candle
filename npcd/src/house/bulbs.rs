//! The bulbs shown by their red, green and blue alone: a bulb whose own white
//! LEDs flicker is marked `rgb_only` in its room's plan
//! (`docs/house_lights.md` §3), and every call that works it says so, for the
//! agent to make its whites of colour as it sends them.

use std::collections::BTreeSet;

use effector_bridge::proto::wiz::RGB_ONLY;
use serde_json::{Map, Value};

use super::rooms::house_room;
use crate::engine::runtime::Runtime;
use crate::mind::files::MindFiles;

/// The bulbs of `mind`'s rooms marked `rgb_only`, by name.
pub fn rgb_only(mind: &MindFiles) -> Result<BTreeSet<String>, String> {
    Ok(house_room(mind)?
        .fixtures
        .into_iter()
        .filter(|f| f.rgb_only)
        .map(|f| f.light.name)
        .collect())
}

/// `args` for the device `name`, saying so when it is one of `marked`.
pub fn marked_args(
    mut args: Map<String, Value>,
    name: &str,
    marked: &BTreeSet<String>,
) -> Map<String, Value> {
    if marked.iter().any(|m| m.eq_ignore_ascii_case(name)) {
        args.insert(RGB_ONLY.to_string(), Value::from(true));
    }
    args
}

impl Runtime {
    /// The house's bulbs marked `rgb_only`; none when the rooms cannot be
    /// read, which is said in the log.
    pub(crate) fn rgb_only(&self) -> BTreeSet<String> {
        let Some(mind) = self.mind_files() else {
            return BTreeSet::new();
        };
        rgb_only(&mind).unwrap_or_else(|e| {
            tracing::warn!("the house's rooms cannot be read for their bulbs: {e}");
            BTreeSet::new()
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// **The plan's marked bulbs are the ones a call says it of.**
    #[test]
    fn a_marked_bulb_is_told_by_its_colours() {
        let dir = tempfile::tempdir().unwrap();
        let room = dir.path().join("house/front-room");
        std::fs::create_dir_all(&room).unwrap();
        std::fs::write(
            room.join("room.json"),
            r#"{"spots": [
                {"id": "1", "track": "a", "at": [0, 0], "bulb": "wiz_000001"},
                {"id": "2", "track": "a", "at": [0, 9], "bulb": "wiz_000002", "rgb_only": true}
            ]}"#,
        )
        .unwrap();
        let marked = rgb_only(&MindFiles::folder(dir.path())).unwrap();
        assert_eq!(marked, BTreeSet::from(["wiz_000002".to_string()]));
        let args = json!({"level": 40}).as_object().unwrap().clone();
        assert_eq!(marked_args(args.clone(), "wiz_000001", &marked), args);
        assert_eq!(
            Value::from(marked_args(args, "WIZ_000002", &marked)),
            json!({"level": 40, "rgb_only": true})
        );
    }
}
