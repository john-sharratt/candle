//! The house's rooms as the mind draws them (`docs/house_lights.md` §3):
//! every `house/<room>/room.json` read for its lights, each placed in its
//! room — what a light show is drawn on.

use effector_bridge::show::light::Light;
use effector_bridge::show::plan::{lights, room, Room};

use crate::mind::files::MindFiles;

/// The folder of the mind the rooms stand in.
pub const HOUSE: &str = "house";
/// What a room's plan is called in its folder.
pub const PLAN: &str = "room.json";

/// Every light of every room the mind draws, room by room; refused at the
/// first plan that is wrong, naming it.
pub fn room_lights(mind: &MindFiles) -> Result<Vec<Light>, String> {
    let mut all = Vec::new();
    for entry in mind.list(HOUSE) {
        let Some(room) = entry.strip_suffix('/') else {
            continue;
        };
        let path = format!("{HOUSE}/{room}/{PLAN}");
        if let Some(text) = mind.read(&path) {
            all.extend(lights(&path, &text)?);
        }
    }
    Ok(all)
}

/// Every room the mind draws, as one: every lit spot with its aim, every
/// spot with no bulb (named `room/spot`) and every item's footprint; refused
/// at the first plan that is wrong, naming it.
pub fn house_room(mind: &MindFiles) -> Result<Room, String> {
    let mut all = Room::default();
    for entry in mind.list(HOUSE) {
        let Some(name) = entry.strip_suffix('/') else {
            continue;
        };
        let path = format!("{HOUSE}/{name}/{PLAN}");
        if let Some(text) = mind.read(&path) {
            let r = room(&path, &text)?;
            all.fixtures.extend(r.fixtures);
            all.unlit
                .extend(r.unlit.into_iter().map(|s| format!("{name}/{s}")));
            all.items.extend(r.items);
        }
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every room's plan is read for its lights**; a folder with no plan
    /// and a file beside the rooms are passed over, and a wrong plan refuses
    /// them all, naming it.
    #[test]
    fn every_rooms_plan_is_read_for_its_lights() {
        let dir = tempfile::tempdir().unwrap();
        let house = dir.path().join(HOUSE);
        std::fs::create_dir_all(house.join("front-room")).unwrap();
        std::fs::create_dir_all(house.join("garage")).unwrap();
        std::fs::write(house.join("moon.yaml"), "room: a/b\n").unwrap();
        std::fs::write(
            house.join("front-room").join(PLAN),
            r#"{"spots": [
                {"id": "1", "track": "lounge", "at": [800, 200], "bulb": "wiz_000001"},
                {"id": "2", "track": "desk", "at": [200, 800], "bulb": "wiz_000002"},
                {"id": "3", "track": "desk", "at": [200, 900]}
            ]}"#,
        )
        .unwrap();
        let mind = MindFiles::folder(dir.path());
        let l = room_lights(&mind).unwrap();
        let names: Vec<&str> = l.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, ["wiz_000001", "wiz_000002"]);
        let whole = house_room(&mind).unwrap();
        assert_eq!(whole.fixtures.len(), 2);
        assert_eq!(whole.unlit, ["front-room/3"]);
        std::fs::write(house.join("garage").join(PLAN), "{").unwrap();
        assert!(house_room(&mind)
            .unwrap_err()
            .starts_with("house/garage/room.json: "));
        assert!(room_lights(&mind)
            .unwrap_err()
            .starts_with("house/garage/room.json: "));
    }
}
