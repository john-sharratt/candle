//! The house's table (`docs/house_modes.md` §3): one file of the mind,
//! `house/<world>.yaml`, naming the room the house's devices stand in and
//! what each mode does with them.
//!
//! ```yaml
//! room: sharratt-apartment/front-room
//! modes:
//!   watching:
//!     - {device: stereo, act: on}
//!     - {device: stereo, act: input, source: tv}
//!   away:
//!     - {device: stereo, act: off}
//! screens:
//!   stream-box: {input: hdmi1, watching: true}
//!   cd: {input: hdmi2}
//!   standby: {input: hdmi2}
//! ```
//!
//! Each step is one act of the device's bridge, as a part linked to it offers
//! it — `on`, `input`, `volume` for an AV receiver; `stop` for a Cast device
//! — with the act's own arguments beside it. A step names one `device`, or
//! `every` part of the room linked to one kind. The lights are not the
//! table's: each mode names a look (`house/looks.yaml`, `super::looks`), so a
//! step for every WiZ bulb is refused. A mode the file does not list has no
//! device steps: it still opens or closes the decks. `screens` says which
//! input of the television goes with each source of the stereo, and whether
//! that is something watched, and under `standby` what it shows once the
//! stereo is off ([`super::screens`]). The file is refused
//! whole when one thing in it is wrong.

use std::collections::{BTreeMap, BTreeSet};

use effector_bridge::profile::receiver::input_name;
use npc_map::schema::Where;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::mode::Mode;
use super::screens::{Screen, STANDBY};
use crate::mind::files::MindFiles;

/// The kind of device the house's lights are: never the table's to work.
pub const LIGHTS: &str = "wiz";

/// Where world `world`'s table stands in the mind.
pub fn path(world: &str) -> String {
    format!("house/{world}.yaml")
}

/// What a step works.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// The part standing for one device, by the name the room calls it.
    Device(String),
    /// Every part of the room linked to a device of this profile: `wiz`.
    Every(String),
}

/// One thing a mode does to one device, or to every device of a kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub target: Target,
    /// Its bridge's act: `on`, `input`, `stop`.
    pub act: String,
    /// The act's arguments.
    pub args: Map<String, Value>,
}

impl Step {
    /// What it works, as its line names it.
    pub fn what(&self) -> String {
        match &self.target {
            Target::Device(d) => d.clone(),
            Target::Every(p) => format!("every {p}"),
        }
    }
}

/// The house as its table says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Table {
    /// The room the devices stand in, `area/node`: where the mode is set from.
    pub room: String,
    pub modes: BTreeMap<Mode, Vec<Step>>,
    /// What goes with each source of the stereo, by the name its status
    /// shows: `Stream Box`; and, under `standby`, with the stereo off.
    pub screens: BTreeMap<String, Screen>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    room: String,
    #[serde(default)]
    modes: BTreeMap<String, Vec<StepFile>>,
    #[serde(default)]
    screens: BTreeMap<String, ScreenFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScreenFile {
    input: String,
    #[serde(default)]
    watching: bool,
}

/// The inputs of a television a screen may name.
const INPUTS: [&str; 4] = ["hdmi1", "hdmi2", "hdmi3", "hdmi4"];

#[derive(Deserialize)]
struct StepFile {
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    every: Option<String>,
    act: String,
    #[serde(flatten)]
    args: Map<String, Value>,
}

/// Parse and check a table, whole.
pub fn parse(file: &str, yaml: &str) -> Result<Table, String> {
    let f: File = serde_yaml::from_str(yaml).map_err(|e| format!("{file}: {e}"))?;
    if Where::parse(f.room.trim()).is_none() {
        return Err(format!("{file}: the room `{}` is not `area/node`", f.room));
    }
    let mut modes = BTreeMap::new();
    for (name, steps) in f.modes {
        let mode = Mode::parse(&name).ok_or_else(|| {
            format!(
                "{file}: `{name}` is no mode: one of {}",
                Mode::ALL.map(Mode::name).join(", ")
            )
        })?;
        let mut out = Vec::new();
        for s in steps {
            let named = |v: &Option<String>| {
                v.as_deref()
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .map(str::to_string)
            };
            let target = match (named(&s.device), named(&s.every)) {
                (Some(d), None) => Target::Device(d),
                (None, Some(p)) if p.eq_ignore_ascii_case(LIGHTS) => {
                    return Err(format!(
                        "{file}: a step of `{name}` works every {p} light: the lights are the \
                         mode's look, in house/looks.yaml"
                    ))
                }
                (None, Some(p)) => Target::Every(p),
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "{file}: a step of `{name}` names a device and every one of a kind: \
                         one or the other"
                    ))
                }
                (None, None) => {
                    return Err(format!(
                        "{file}: a step of `{name}` names no device or no act"
                    ))
                }
            };
            let act = s.act.trim();
            if act.is_empty() {
                return Err(format!(
                    "{file}: a step of `{name}` names no device or no act"
                ));
            }
            out.push(Step {
                target,
                act: act.to_string(),
                args: s.args,
            });
        }
        modes.insert(mode, out);
    }
    let mut screens = BTreeMap::new();
    for (source, s) in f.screens {
        let shown = match source.as_str() {
            STANDBY if s.watching => {
                return Err(format!("{file}: nothing is watched on `{STANDBY}`"));
            }
            STANDBY => STANDBY.to_string(),
            _ => input_name(&source)
                .ok_or_else(|| format!("{file}: the stereo has no source `{source}`"))?,
        };
        if !INPUTS.contains(&s.input.as_str()) {
            return Err(format!(
                "{file}: `{}` is no input of the television: one of {}",
                s.input,
                INPUTS.join(", ")
            ));
        }
        screens.insert(
            shown,
            Screen {
                input: s.input,
                watching: s.watching,
            },
        );
    }
    Ok(Table {
        room: f.room.trim().to_string(),
        modes,
        screens,
    })
}

/// World `world`'s table — `None` for a world with no house.
pub fn load(mind: &MindFiles, world: &str) -> Result<Option<Table>, String> {
    let file = path(world);
    match mind.read(&file) {
        Some(text) => parse(&file, &text).map(Some),
        None if mind.is_file(&file) => Err(format!("{file} is not UTF-8")),
        None => Ok(None),
    }
}

impl Table {
    /// What `mode` does to the devices, in order.
    pub fn steps(&self, mode: Mode) -> &[Step] {
        self.modes.get(&mode).map_or(&[], Vec::as_slice)
    }

    /// Every device a mode names by name.
    pub fn devices(&self) -> BTreeSet<&str> {
        self.modes
            .values()
            .flatten()
            .filter_map(|s| match &s.target {
                Target::Device(d) => Some(d.as_str()),
                Target::Every(_) => None,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const TABLE: &str = "\
room: sharratt-apartment/front-room
modes:
  watching:
    - {device: stereo, act: on}
    - {device: stereo, act: input, source: tv}
  away:
    - {device: stereo, act: off}
    - {device: Chromecast, act: stop}
    - {every: cast, act: stop}
";

    /// **The screens read by the source the stereo shows**; a source or an
    /// input there is not refuses the file.
    #[test]
    fn the_screens_read_by_the_stereos_source() {
        let of = |s: &str| parse("f", &format!("room: home/front-room\nscreens:\n  {s}\n"));
        let t = of("stream-box: {input: hdmi1, watching: true}\n  cd: {input: hdmi2}").unwrap();
        let screen = |input: &str, watching| Screen {
            input: input.into(),
            watching,
        };
        assert_eq!(
            t.screens,
            BTreeMap::from([
                ("CD".to_string(), screen("hdmi2", false)),
                ("Stream Box".to_string(), screen("hdmi1", true)),
            ])
        );
        let t = of("standby: {input: hdmi2}").unwrap();
        assert_eq!(t.screens["standby"], screen("hdmi2", false));
        assert_eq!(
            of("standby: {input: hdmi2, watching: true}").unwrap_err(),
            "f: nothing is watched on `standby`"
        );
        assert!(parse("f", TABLE).unwrap().screens.is_empty());
        assert_eq!(
            of("gramophone: {input: hdmi1}").unwrap_err(),
            "f: the stereo has no source `gramophone`"
        );
        assert_eq!(
            of("cd: {input: scart}").unwrap_err(),
            "f: `scart` is no input of the television: one of hdmi1, hdmi2, hdmi3, hdmi4"
        );
    }

    /// **A table reads as its room and each mode's steps in order**, an
    /// act's arguments beside it; a mode it does not list has none.
    #[test]
    fn a_table_reads_as_its_room_and_its_steps() {
        let t = parse("house/moon.yaml", TABLE).unwrap();
        assert_eq!(t.room, "sharratt-apartment/front-room");
        let watching = t.steps(Mode::Watching);
        assert_eq!(watching.len(), 2);
        assert_eq!(
            (&watching[1].target, watching[1].act.as_str()),
            (&Target::Device("stereo".into()), "input")
        );
        assert_eq!(t.steps(Mode::Away)[2].target, Target::Every("cast".into()));
        assert_eq!(t.steps(Mode::Away)[2].what(), "every cast");
        assert_eq!(
            Value::Object(watching[1].args.clone()),
            json!({"source": "tv"})
        );
        assert!(watching[0].args.is_empty());
        assert!(t.steps(Mode::Party).is_empty());
        assert_eq!(
            t.devices().into_iter().collect::<Vec<_>>(),
            ["Chromecast", "stereo"]
        );
    }

    /// **A table is refused whole**, naming the fault.
    #[test]
    fn a_wrong_table_is_refused() {
        assert_eq!(
            parse("f", "room: nowhere\n").unwrap_err(),
            "f: the room `nowhere` is not `area/node`"
        );
        assert_eq!(
            parse("f", "room: a/b\nmodes:\n  dinner: []\n").unwrap_err(),
            "f: `dinner` is no mode: one of away, asleep, home, listening, watching, party"
        );
        assert_eq!(
            parse(
                "f",
                "room: a/b\nmodes:\n  home:\n    - {device: '', act: on}\n"
            )
            .unwrap_err(),
            "f: a step of `home` names no device or no act"
        );
        assert_eq!(
            parse(
                "f",
                "room: a/b\nmodes:\n  home:\n    - {device: x, every: wiz, act: on}\n"
            )
            .unwrap_err(),
            "f: a step of `home` names a device and every one of a kind: one or the other"
        );
        assert_eq!(
            parse(
                "f",
                "room: a/b\nmodes:\n  home:\n    - {every: wiz, act: white, kelvin: 2700}\n"
            )
            .unwrap_err(),
            "f: a step of `home` works every wiz light: the lights are the mode's look, in \
             house/looks.yaml"
        );
        assert!(
            parse("f", "room: a/b\nrooms: []\n").is_err(),
            "unknown field"
        );
    }
}
