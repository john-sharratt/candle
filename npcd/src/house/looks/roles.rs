//! What a look's role names in the room (`docs/house_lights.md` §3): a light
//! by its bulb or its spot's id, the lights aimed at an item, or every light
//! on a track. Where two roles name one light, the narrower wins — a spot
//! over the item it is aimed at, the item over the track.

use std::collections::BTreeMap;

use effector_bridge::show::plan::Fixture;

/// How narrowly `role` names `f`: 3 for its bulb or its spot, 2 for the item
/// it is aimed at, 1 for its track; `None` when it does not.
pub fn names(role: &str, f: &Fixture) -> Option<u8> {
    let is = |s: &str| s.eq_ignore_ascii_case(role);
    if is(&f.light.name) || is(&f.spot) {
        Some(3)
    } else if f.aim_target.as_deref().is_some_and(is) {
        Some(2)
    } else if is(&f.light.run) {
        Some(1)
    } else {
        None
    }
}

/// What `by_role` gives `f`, by the narrowest role that names it.
pub fn pick<'a, T>(f: &Fixture, by_role: &'a BTreeMap<String, T>) -> Option<&'a T> {
    by_role
        .iter()
        .filter_map(|(role, t)| Some((names(role, f)?, t)))
        .max_by_key(|(n, _)| *n)
        .map(|(_, t)| t)
}

/// Whether any of `roles` names `f`.
pub fn any(f: &Fixture, roles: &[String]) -> bool {
    roles.iter().any(|r| names(r, f).is_some())
}

#[cfg(test)]
pub mod tests {
    use effector_bridge::show::light::Light;

    use super::*;

    /// A spot of a made-up room.
    pub fn spot(id: &str, run: &str, at: (f64, f64), bearing: Option<f64>) -> Fixture {
        Fixture {
            light: Light {
                name: format!("wiz_{id}"),
                angle: 0.0,
                depth: 0.0,
                run: run.into(),
                at: [0.0, 0.0],
            },
            spot: id.into(),
            at,
            bearing,
            aim: None,
            aim_target: None,
            down: false,
            rgb_only: false,
        }
    }

    /// **A role names a light by its bulb, its spot, its aim or its track,
    /// and the narrowest role that names it wins.**
    #[test]
    fn the_narrowest_role_wins() {
        let mut table = spot("4", "lounge", (770.0, 1208.0), None);
        table.aim_target = Some("dining-table".into());
        assert_eq!(names("wiz_4", &table), Some(3));
        assert_eq!(names("4", &table), Some(3));
        assert_eq!(names("Dining-Table", &table), Some(2));
        assert_eq!(names("lounge", &table), Some(1));
        assert_eq!(names("kitchen", &table), None);
        let by_role = BTreeMap::from([
            ("lounge".to_string(), "low"),
            ("dining-table".to_string(), "pool"),
        ]);
        assert_eq!(pick(&table, &by_role), Some(&"pool"));
        let other = spot("3", "lounge", (770.0, 872.0), Some(150.0));
        assert_eq!(pick(&other, &by_role), Some(&"low"));
        assert_eq!(
            pick(&spot("9", "entrance", (0.0, 0.0), None), &by_role),
            None
        );
        assert!(any(&table, &["kitchen".into(), "4".into()]));
        assert!(!any(&table, &["desk".into()]));
    }
}
