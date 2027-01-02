//! The lights terminal's schedule and settings (`docs/house_lights.md` §4.7):
//! `lights_schedule`, `lights_schedule_set`, `lights_schedule_remove` and
//! `lights_settings` — how a mind or a person changes what the lights do
//! every day. Each change is written to the world, refused whole when wrong,
//! and taken up by the look's keeping at its next tick.

use serde_json::{Map, Value};

use super::light_show::unix_ms;
use super::looks::Ctx;
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::house::looks::day::Sky;
use crate::house::looks::follows_schedule;
use crate::house::looks::schedule::{Clock, Entry};
use crate::house::looks::settings::NAMES;
use crate::house::Mode;
use crate::world::Hosted;

/// The schedule's and the settings' verbs.
pub const SCHEDULE_ACTS: &[&str] = &[
    "lights_schedule",
    "lights_schedule_set",
    "lights_schedule_remove",
    "lights_settings",
];

/// Whether `tool` is one of them.
pub fn is_schedule(tool: &str) -> bool {
    SCHEDULE_ACTS.contains(&tool)
}

/// What a change answers after what it changed.
const TAKES_EFFECT: &str = "The lights take it up within a few seconds.";

/// The schedule as a list: each entry and its time today, what is in force
/// at `now` and what comes next, and whether the mode follows it.
pub(super) fn listing(ctx: &Ctx, clock: &Clock, now: f64) -> String {
    let today = clock.fires(&ctx.entries, now, 0, 0);
    let place = &ctx.looks.place;
    let mut lines = vec![format!(
        "The lights' schedule, on the house's clock ({}):",
        place.clock(now)
    )];
    if ctx.entries.is_empty() {
        lines.push("- nothing: every light is off while the mode follows it".into());
    }
    for e in &ctx.entries {
        let when = today
            .iter()
            .find(|f| f.entry.id == e.id)
            .map_or("not today".to_string(), |f| match f.begins() < f.at {
                true => format!(
                    "today {} to {}",
                    place.clock(f.begins()),
                    place.clock(f.at)
                ),
                false => format!("today {}", place.clock(f.at)),
            });
        lines.push(format!("- {} ({when})", e.line()));
    }
    let (look, fire) = clock.look(&ctx.entries, &ctx.looks, now);
    lines.push(match fire {
        Some(f) => format!(
            "In force: the {} look, from `{}` at {}.",
            look.name(),
            f.entry.id,
            place.clock(f.at)
        ),
        None => "In force: nothing — every light off.".into(),
    });
    if let Some(r) = clock.ramp(&ctx.entries, &ctx.looks, now) {
        lines.push(format!(
            "Coming in: the {} look, since {}, whole at {}.",
            r.to.name(),
            place.clock(r.start),
            place.clock(r.at)
        ));
    }
    if let Some((f, until)) = clock.playing(&ctx.entries, now) {
        lines.push(format!(
            "Playing: `{}` until {}.",
            f.entry.id,
            place.clock(until)
        ));
    }
    if let Some(f) = clock.next(&ctx.entries, now) {
        lines.push(format!("Next: `{}` at {}.", f.entry.id, place.clock(f.at)));
    }
    let mode = ctx.mode.map_or("no mode yet", Mode::name);
    lines.push(match (follows_schedule(ctx.mode), ctx.mode) {
        (true, Some(Mode::Listening)) => format!(
            "The house is in {mode}: the lights follow the schedule, a step warmer and lower."
        ),
        (true, _) => format!("The house is in {mode}: the lights follow the schedule."),
        (false, Some(Mode::Watching)) => "The television is being watched: the lights follow the \
                                          schedule, dimmed round the screen."
            .to_string(),
        (false, _) => {
            format!("The house is in {mode}: its own look overrides the schedule until it changes.")
        }
    });
    lines.join("\n")
}

/// `entries` with `entry` added, or put in place of the one with its id;
/// the line for what was done.
pub fn put(entries: &mut Vec<Entry>, entry: Entry) -> String {
    let line = entry.line();
    match entries.iter_mut().find(|e| e.id == entry.id) {
        Some(old) => {
            let was = old.line();
            *old = entry;
            format!("Replaced {was}\nwith {line}")
        }
        None => {
            entries.push(entry);
            format!("Added {line}")
        }
    }
}

/// `entries` without the one with id `id`; the line for what was done, or
/// why nothing was.
pub fn remove(entries: &mut Vec<Entry>, id: &str) -> Result<String, String> {
    let at = entries.iter().position(|e| e.id == id).ok_or_else(|| {
        let ids: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
        format!("There is no entry `{id}`: {}.", ids.join(", "))
    })?;
    let gone = entries.remove(at);
    Ok(format!("Removed {}", gone.line()))
}

fn id_of(args: &Map<String, Value>) -> Option<String> {
    let s = args.get("id")?.as_str()?.trim();
    (!s.is_empty()).then(|| s.to_ascii_lowercase())
}

/// The sky the day's look is drawn under, a line; the day's brightness being
/// the daylight's to set.
fn sky_line(sky: Sky) -> String {
    let seen = match (sky.brighter, sky.cloud) {
        (true, _) => "said to be dull until sunset".to_string(),
        (false, Some(c)) => format!("{:.0}% cloud", c * 100.0),
        (false, None) => "its cloud not read".to_string(),
    };
    format!("The day look follows the sun and the sky ({seen}), not the brightness above.")
}

impl Runtime {
    /// One of the schedule's or the settings' verbs, on the lights terminal.
    pub(super) async fn light_schedule(&self, hosted: &Hosted, act: &Act) -> (bool, String) {
        let now = unix_ms();
        let ctx = match self.looks_context(hosted, now) {
            Ok(Some(c)) => c,
            Ok(None) => {
                return (
                    false,
                    "The house has no looks: they are the mind's house/looks.yaml.".into(),
                )
            }
            Err(why) => return (false, why),
        };
        let args = &act.args;
        match act.tool {
            "lights_schedule" => (true, listing(&ctx, &ctx.clock(), now)),
            "lights_schedule_set" => match Entry::from_args(args, &ctx.looks) {
                Ok(entry) => {
                    let line = hosted.with_sim(|s| {
                        let entries = s.lights.schedule.get_or_insert_with(Vec::new);
                        put(entries, entry)
                    });
                    (true, format!("{line}\n{TAKES_EFFECT}"))
                }
                Err(why) => (false, why),
            },
            "lights_schedule_remove" => {
                let Some(id) = id_of(args) else {
                    return (false, "Say which entry: its `id`.".into());
                };
                let done = hosted.with_sim(|s| {
                    let entries = s.lights.schedule.get_or_insert_with(Vec::new);
                    remove(entries, &id)
                });
                match done {
                    Ok(line) => (true, format!("{line}\n{TAKES_EFFECT}")),
                    Err(why) => (false, why),
                }
            }
            "lights_settings" => {
                let given = NAMES
                    .iter()
                    .any(|n| args.get(*n).is_some_and(|v| !v.is_null()));
                if !given {
                    return (
                        true,
                        format!(
                            "The lights' settings:\n{}\n{}",
                            ctx.settings.describe(&ctx.looks),
                            sky_line(ctx.sky)
                        ),
                    );
                }
                let mut next = ctx.settings.clone();
                match next.set(args) {
                    Ok(said) => {
                        hosted.with_sim(|s| s.lights.settings = next.clone());
                        (
                            true,
                            format!(
                                "Set: {}. {TAKES_EFFECT}\n{}",
                                said.join(", "),
                                next.describe(&ctx.looks)
                            ),
                        )
                    }
                    Err(why) => (false, why),
                }
            }
            other => (false, format!("`{other}` is no verb of the schedule.")),
        }
    }
}

#[cfg(test)]
mod tests {
    use effector_bridge::show::plan::Room;
    use serde_json::json;

    use super::*;
    use crate::house::looks::schedule::seed;
    use crate::house::looks::schedule::tests::{darwin, looks};
    use crate::house::looks::settings::Settings;

    fn ctx(mode: Option<Mode>, entries: Vec<Entry>) -> Ctx {
        let l = looks();
        let settings = Settings::default();
        let tuned = settings.tuned(&l);
        Ctx {
            looks: l,
            room: Room::default(),
            entries,
            settings,
            tuned,
            mode,
            sky: Sky::default(),
            fired: None,
            ramp: None,
        }
    }

    /// **The settings say the sky the day is drawn under.**
    #[test]
    fn the_sky_is_said() {
        let said = |cloud, brighter| sky_line(Sky { cloud, brighter });
        assert_eq!(
            said(Some(0.11), false),
            "The day look follows the sun and the sky (11% cloud), not the brightness above."
        );
        assert!(said(None, false).contains("(its cloud not read)"));
        assert!(said(Some(0.0), true).contains("(said to be dull until sunset)"));
    }

    fn entry(v: Value) -> Entry {
        Entry::from_args(v.as_object().unwrap(), &looks()).unwrap()
    }

    /// **The schedule lists each entry with its time today, what is in force,
    /// what comes next, and whether the mode follows it.**
    #[test]
    fn the_schedule_lists() {
        let mut entries = seed();
        entries.push(entry(
            json!({"id": "sat-glow", "at": "20:00", "days": "sat", "script": "glow", "minutes": 30}),
        ));
        let c = ctx(Some(Mode::Home), entries);
        let at = darwin(0, 21, 0);
        let list = listing(&c, &c.clock(), at);
        let lines: Vec<&str> = list.lines().collect();
        assert_eq!(
            lines[0],
            "The lights' schedule, on the house's clock (21:00):"
        );
        assert!(lines[1].starts_with("- `day`: at sunrise, every day — the day look (today 06:"));
        assert!(lines[2].starts_with(
            "- `evening`: at sunset, every day — the evening look, coming in over the 60 minutes \
             before (today 18:"
        ));
        let set = c.clock().fires(&c.entries, at, 0, 0)[1].at;
        let coming = listing(&c, &c.clock(), set - 60_000.0);
        let place = &c.looks.place;
        assert!(coming.contains(&format!(
            "\nComing in: the evening look, since {}, whole at {}.\n",
            place.clock(set - 3_600_000.0),
            place.clock(set)
        )));
        assert_eq!(
            lines[3],
            "- `night`: at night, every day — the night look (today 23:30)"
        );
        assert_eq!(
            lines[4],
            "- `sat-glow`: at 20:00, on sat — the glow script for 30 minutes (not today)"
        );
        assert!(lines[5].starts_with("In force: the evening look, from `evening` at 19:"));
        assert_eq!(lines[6], "Next: `night` at 23:30.");
        assert_eq!(
            lines[7],
            "The house is in home: the lights follow the schedule."
        );
        let watching = ctx(Some(Mode::Watching), seed());
        assert!(listing(&watching, &watching.clock(), at).ends_with(
            "The television is being watched: the lights follow the schedule, dimmed round the \
             screen."
        ));
        let asleep = ctx(Some(Mode::Asleep), seed());
        assert!(listing(&asleep, &asleep.clock(), at).ends_with(
            "The house is in asleep: its own look overrides the schedule until it changes."
        ));
        let empty = ctx(None, Vec::new());
        let list = listing(&empty, &empty.clock(), at);
        assert!(list.contains("- nothing: every light is off while the mode follows it"));
        assert!(list.contains("In force: nothing — every light off."));
        assert!(list.ends_with("The house is in no mode yet: the lights follow the schedule."));
    }

    /// **An entry is added, or replaces the one with its id; one is removed
    /// by its id, or the ids are named.**
    #[test]
    fn entries_are_put_and_removed() {
        let mut entries = seed();
        assert_eq!(
            put(
                &mut entries,
                entry(json!({"id": "reading", "at": "20:00", "look": "reading"}))
            ),
            "Added `reading`: at 20:00, every day — the reading look"
        );
        assert_eq!(
            put(
                &mut entries,
                entry(json!({"id": "evening", "at": "sunset-30", "look": "evening"}))
            ),
            "Replaced `evening`: at sunset, every day — the evening look, coming in over the 60 \
             minutes before\nwith `evening`: at sunset-30, every day — the evening look"
        );
        assert_eq!(entries.len(), 4);
        assert_eq!(
            remove(&mut entries, "reading"),
            Ok("Removed `reading`: at 20:00, every day — the reading look".into())
        );
        assert_eq!(
            remove(&mut entries, "reading"),
            Err("There is no entry `reading`: day, evening, night.".into())
        );
    }
}
