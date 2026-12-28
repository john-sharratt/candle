//! What a connection lets its holder do, as a list a person reads
//! (`docs/zen_everywhere.md` §5.2): the verbs a mind with no body would have
//! in its grammar at that terminal, each with its arguments and the values
//! the world offers for them.
//!
//! **The same verbs Zen has, read from the same place.** The list is the
//! grammar's own reckoning ([`specs_within`] over [`Within::at_terminal`]),
//! filtered to the acts a terminal or the house's bridges bring. A verb Zen
//! could not take there is not listed, and a value Zen could not name is not
//! offered.

use crate::bridge;
use crate::engine::tools::{by_name, specs_within, Mode, Within};
use crate::sim::Sim;

use super::{acts, Machine, Terminal};

/// The terminal acts a person reaches as tools of their own, never as a verb
/// of a connection: listing, connecting and letting go are the
/// `home_terminal_*` tools, and resting is a mind's alone.
const OWN_TOOLS: [&str; 4] = [
    "terminal_list",
    "terminal_connect",
    "terminal_disconnect",
    "rest",
];

/// One argument of a verb.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arg {
    pub name: String,
    /// Its type, as the act's own definition names it.
    pub ty: &'static str,
    pub required: bool,
    /// The values the world offers for it; empty when it is free.
    pub choices: Vec<String>,
    pub description: &'static str,
}

/// One verb a connection brings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verb {
    /// The act's name: what `home_terminal_act` takes as `act`.
    pub name: &'static str,
    pub description: &'static str,
    pub args: Vec<Arg>,
}

/// Every verb a connection to `now` brings, in the catalogue's order.
/// Connected to nothing, that is the survey of the house network alone.
pub fn verbs(
    sim: &Sim,
    machines: &[Machine],
    on_cluster: bool,
    now: Option<Terminal>,
) -> Vec<Verb> {
    let within = Within::default().at_terminal(sim, machines, on_cluster, now);
    specs_within(Mode::InstantMessage, &within)
        .into_iter()
        .filter(|s| acts::is_mine(&s.name) || bridge::is_mine(&s.name))
        .filter(|s| !OWN_TOOLS.contains(&s.name.as_str()))
        .filter_map(|spec| {
            let tool = by_name(&spec.name)?;
            let args = tool
                .params
                .iter()
                .filter_map(|p| {
                    let bound = spec.params.iter().find(|s| s.name == p.name)?;
                    Some(Arg {
                        name: p.name.to_string(),
                        ty: p.ty,
                        required: p.required,
                        choices: bound.enum_values.clone().unwrap_or_default(),
                        description: p.description,
                    })
                })
                .collect();
            Some(Verb {
                name: tool.name,
                description: tool.description,
                args,
            })
        })
        .collect()
}

/// Whether `act` is among `verbs`.
pub fn offers(verbs: &[Verb], act: &str) -> bool {
    verbs.iter().any(|v| v.name == act)
}

/// The verbs as a person reads them: one line each, its arguments under it.
pub fn render(verbs: &[Verb]) -> String {
    let mut lines = vec!["Its verbs, each taken with `home_terminal_act`:".to_string()];
    for v in verbs {
        lines.push(format!("- `{}`: {}", v.name, one_line(v.description)));
        for a in &v.args {
            let need = match a.required {
                true => "needed",
                false => "optional",
            };
            let values = match a.choices.is_empty() {
                true => a.ty.to_string(),
                false => format!("one of {}", quoted(&a.choices)),
            };
            lines.push(format!(
                "    `{}` ({need}, {values}): {}",
                a.name,
                one_line(a.description)
            ));
        }
    }
    lines.join("\n")
}

/// A description authored across lines, as one.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn quoted(values: &[String]) -> String {
    values
        .iter()
        .map(|v| format!("\"{v}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::finding::{Finding, SONOS, WIZ};
    use crate::engine::terminal::{named, ALL_LIGHTS, LIGHTS, NETWORK};

    fn house() -> Sim {
        let finding = |hardware: &str, address: &str, name: &str, profile: &str| Finding {
            address: address.into(),
            hardware: hardware.into(),
            names: vec![name.into()],
            profile: profile.into(),
            ..Finding::default()
        };
        let mut s = Sim::new();
        s.terminals.surveyed(vec![
            finding("a8:bb:50:00:00:01", "192.168.1.21", "kitchen light", WIZ),
            finding("a8:bb:50:00:00:02", "192.168.1.22", "hall light", WIZ),
            finding("f0:f6:c1:a0:79:b4", "192.168.1.89", "SonosZP", SONOS),
        ]);
        s
    }

    fn names(v: &[Verb]) -> Vec<&str> {
        v.iter().map(|v| v.name).collect()
    }

    fn at(s: &Sim, terminal: &str) -> Vec<Verb> {
        verbs(s, &[], false, named(s, &[], false, terminal))
    }

    /// **Unconnected, the one verb is the survey**; connected to the lights,
    /// the light acts, each bound to the bulbs there are and every one at
    /// once; and never a verb that is one of the person's own tools.
    #[test]
    fn a_connection_brings_its_terminals_verbs() {
        let s = house();
        let free = verbs(&s, &[], false, None);
        assert_eq!(names(&free), ["survey_network"]);
        assert_eq!(free[0].args[0].choices, [NETWORK]);

        let lit = at(&s, LIGHTS);
        assert_eq!(
            names(&lit),
            [
                "survey_network",
                "wiz_status",
                "wiz_on",
                "wiz_off",
                "wiz_dim",
                "wiz_colour",
                "wiz_white",
                "lights_key",
                "lights_play",
                "lights_stop",
                "lights_song",
                "lights_mood",
                "lights_follow",
                "lights_library",
                "lights_scenario",
                "lights_day",
                "lights_schedule",
                "lights_schedule_set",
                "lights_schedule_remove",
                "lights_settings"
            ]
        );
        let on = lit.iter().find(|v| v.name == "wiz_on").unwrap();
        let device = on.args.iter().find(|a| a.name == "device").unwrap();
        assert!(device.required);
        assert_eq!(device.choices, [ALL_LIGHTS, "hall light", "kitchen light"]);
        assert!(offers(&lit, "wiz_off"));
        assert!(!offers(&lit, "sonos_play"), "another terminal's verb");
        for own in OWN_TOOLS {
            assert!(!offers(&lit, own), "{own}");
        }

        let playing = at(&s, "SonosZP");
        assert!(offers(&playing, "sonos_play"));
        assert!(!offers(&playing, "wiz_on"), "another terminal's verb");
    }

    /// **The verbs are the connection's, not the world's**: a mind connected
    /// to the lights in the world brings a connection to nothing no light act.
    #[test]
    fn the_verbs_follow_the_connection_given() {
        let mut s = house();
        s.terminals.connect("zen", LIGHTS);
        assert_eq!(names(&verbs(&s, &[], false, None)), ["survey_network"]);
    }

    /// **The list reads as a line a verb, its arguments under it**, the values
    /// the world offers quoted.
    #[test]
    fn the_verbs_read_a_line_each() {
        let v = [Verb {
            name: "wiz_on",
            description: "Turn a light\n     on.",
            args: vec![Arg {
                name: "device".into(),
                ty: "string",
                required: true,
                choices: vec!["all the lights".into(), "hall light".into()],
                description: "The light.",
            }],
        }];
        assert_eq!(
            render(&v),
            "Its verbs, each taken with `home_terminal_act`:\n\
             - `wiz_on`: Turn a light on.\n    \
             `device` (needed, one of \"all the lights\", \"hall light\"): The light."
        );
    }
}
