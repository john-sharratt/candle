//! A character's own hold of its missions in a world with a workspace
//! (`docs/world_workspace.md` §3): begin one, tick off a step, say it anew, end it.
//!
//! **The missions are the world's**, several at a time, and its programs change the same
//! ones. npcd keeps none of them: each of these asks the world
//! ([`Workspace::change_mission`]), and how they stand is read in the prompt's view.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::acts::{Said, CATEGORY};
use super::calls::{Failed, Workspace};
use crate::engine::act::Act;
use crate::engine::tools::{list_arg, Availability, Example, Param, Plane, Tool, LIST};

/// Which mission, where one may be left out.
const WHICH: Param = Param {
    name: "mission",
    ty: "string",
    required: false,
    description: "Its name. Left out, the first.",
};

/// Begin one.
pub const MISSION_ADD: Tool = Tool {
    name: "mission_add",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Set yourself a mission. It stands before you until you end it.",
    params: &[
        Param {
            name: "name",
            ty: "string",
            required: true,
            description: "What it is called, in a few words.",
        },
        Param {
            name: "why",
            ty: "string",
            required: true,
            description: "What it is for, in a line.",
        },
        Param {
            name: "steps",
            ty: LIST,
            required: true,
            description: "The steps to it, in order.",
        },
    ],
    examples: &[Example {
        situation: "Nobody knows how much stands on the shelves, and finding out takes a day.",
        call: r#"{"name": "Count the shelves", "why": "nobody knows what is there", "steps": ["count each shelf", "write the sums down"]}"#,
        because: "It is more than a few turns can hold.",
    }],
};

/// Sign a step off.
pub const MISSION_STEP: Tool = Tool {
    name: "mission_step",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Tick off a step of a mission.",
    params: &[
        Param {
            name: "step",
            ty: "string",
            required: true,
            description: "The step, as the mission has it.",
        },
        WHICH,
    ],
    examples: &[Example {
        situation: "The ninth shelf was a step of the mission, and it is counted.",
        call: r#"{"step": "count each shelf"}"#,
        because: "The list then shows what is still to do.",
    }],
};

/// Say one anew.
pub const MISSION_CHANGE: Tool = Tool {
    name: "mission_change",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Change a mission. What you leave out stays.",
    params: &[
        WHICH,
        Param {
            name: "name",
            ty: "string",
            required: false,
            description: "A new name.",
        },
        Param {
            name: "why",
            ty: "string",
            required: false,
            description: "What it is for now.",
        },
        Param {
            name: "steps",
            ty: LIST,
            required: false,
            description: "All its steps. One that keeps its words stays done.",
        },
    ],
    examples: &[Example {
        situation: "A tenth shelf was found, and it has to be cleared before it is counted.",
        call: r#"{"steps": ["clear the tenth shelf", "count each shelf", "write the sums down"]}"#,
        because: "The way to it is another now.",
    }],
};

/// End one as done.
pub const MISSION_DONE: Tool = Tool {
    name: "mission_done",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "End a mission as done.",
    params: &[
        Param {
            name: "found",
            ty: "string",
            required: true,
            description: "What came of it, in a sentence or two.",
        },
        WHICH,
    ],
    examples: &[Example {
        situation: "All the shelves were to be counted, and they are.",
        call: r#"{"found": "All nine shelves are counted, 212 things in all."}"#,
        because: "Nothing of it is left to do.",
    }],
};

/// Give one up.
pub const MISSION_CANCEL: Tool = Tool {
    name: "mission_cancel",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Give a mission up.",
    params: &[
        Param {
            name: "why",
            ty: "string",
            required: true,
            description: "Why, in a sentence or two.",
        },
        WHICH,
    ],
    examples: &[Example {
        situation: "The shelves to be counted are no longer there.",
        call: r#"{"why": "The shelves were taken down. There is nothing left to count."}"#,
        because: "It can never be done now.",
    }],
};

/// What the prompt says of each beyond its fields.
pub(super) const SAID: &[Said] = &[
    Said {
        tool: MISSION_ADD.name,
        when: "for what you want to reach and will take many turns.",
        when_not: "for what one turn settles.",
        answer: "Count the shelves: 0 of 2 steps done.",
    },
    Said {
        tool: MISSION_STEP.name,
        when: "when a step is done, in the same turn as what you do next.",
        when_not: "for a step that you mean to do.",
        answer: "Count the shelves: 1 of 2 steps done.",
    },
    Said {
        tool: MISSION_CHANGE.name,
        when: "when the way to it, or what it is for, has changed.",
        when_not: "to tick a step off.",
        answer: "Count the shelves: 1 of 3 steps done.",
    },
    Said {
        tool: MISSION_DONE.name,
        when: "as soon as what was asked is reached.",
        when_not: "while something of it is still to be done.",
        answer: "Count the shelves is finished.",
    },
    Said {
        tool: MISSION_CANCEL.name,
        when: "when it cannot be done, or is no longer worth doing.",
        when_not: "because one way to it failed: try another.",
        answer: "Count the shelves is dropped.",
    },
];

/// Whether `tool` is one of these.
pub fn is_mine(tool: &str) -> bool {
    SAID.iter().any(|said| said.tool == tool)
}

/// How a call of one stands in the character's feed: with all that it says.
pub fn row(act: &Act) -> String {
    let said = |name: &str| act.args.get(name).and_then(Value::as_str);
    let of = ["mission", "name", "found", "step", "why"];
    let of = of.into_iter().filter_map(said).map(String::from);
    let steps = list_arg(&act.args, "steps").unwrap_or_default();
    let parts: Vec<String> = of.chain(steps).collect();
    format!("{} — {}", act.tool, parts.join("; "))
}

/// How a mission stands, as the world says it.
#[derive(Deserialize)]
struct Stands {
    said: String,
}

impl Workspace {
    /// Change a mission of the character's as `tool` does, with the fields it was called
    /// with: how it stands then, in the world's words.
    pub async fn change_mission(
        &self,
        tool: &str,
        fields: &Map<String, Value>,
    ) -> Result<String, Failed> {
        let what = tool.trim_start_matches("mission_");
        let fields = Value::Object(fields.clone());
        let stands: Stands = self.ask(&format!("missions/{what}"), fields).await?;
        Ok(stands.said)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::acts::WORKSPACE_ACTS;
    use super::*;

    /// Every tool of the workspace that says `mission` is one of these, and no other.
    #[test]
    fn each_is_known_by_its_name() {
        for t in WORKSPACE_ACTS {
            assert_eq!(
                is_mine(t.name),
                t.name.starts_with("mission_"),
                "{}",
                t.name
            );
        }
    }

    /// The feed has the whole of what was said.
    #[test]
    fn a_row_says_it_whole() {
        let row_of = |tool, args: Value| {
            row(&Act {
                tool,
                args: args.as_object().unwrap().clone(),
            })
        };
        assert_eq!(
            row_of("mission_done", json!({"found": "212 in all."})),
            "mission_done — 212 in all."
        );
        assert_eq!(
            row_of(
                "mission_add",
                json!({"name": "Count", "why": "to know", "steps": ["one", "two"]})
            ),
            "mission_add — Count; to know; one; two"
        );
        let step = json!({"mission": "Count", "step": "one"});
        assert_eq!(row_of("mission_step", step), "mission_step — Count; one");
    }
}
