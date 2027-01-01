//! A character's own hold of its mission in a world with a workspace
//! (`docs/world_workspace.md` §3): end it, tick off a step, give it up, or set itself one.
//!
//! The mission is npcd's to keep, as a note is, so none of these asks the world anything.
//! It carries one at a time, so none names which. Their names are the agenda's
//! ([`crate::engine::agenda`]), whose acts are offered to no character of such a world.

use serde_json::Value;

use super::acts::{Said, CATEGORY};
use crate::engine::act::Act;
use crate::engine::tools::{list_arg, Availability, Example, Param, Plane, Tool, LIST};

/// End the mission as done.
pub const MISSION_DONE: Tool = Tool {
    name: "mission_done",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "End your mission as done. What came of it goes into your journal.",
    params: &[Param {
        name: "found",
        ty: "string",
        required: true,
        description: "What came of it, in a sentence or two.",
    }],
    examples: &[Example {
        situation: "All the shelves were to be counted, and they are.",
        call: r#"{"found": "All nine shelves are counted, 212 things in all."}"#,
        because: "Nothing of it is left to do.",
    }],
};

/// Sign a step off.
pub const MISSION_STEP: Tool = Tool {
    name: "mission_step",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Tick off a step of your mission.",
    params: &[Param {
        name: "step",
        ty: "string",
        required: true,
        description: "The step, as your mission has it.",
    }],
    examples: &[Example {
        situation: "The ninth shelf was a step of the mission, and it is counted.",
        call: r#"{"step": "count the ninth shelf"}"#,
        because: "The list then shows what is still to do.",
    }],
};

/// Give the mission up.
pub const MISSION_CANCEL: Tool = Tool {
    name: "mission_cancel",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Give your mission up. Why goes into your journal.",
    params: &[Param {
        name: "why",
        ty: "string",
        required: true,
        description: "Why, in a sentence or two.",
    }],
    examples: &[Example {
        situation: "The shelves to be counted are no longer there.",
        call: r#"{"why": "The shelves were taken down. There is nothing left to count."}"#,
        because: "It can never be done now.",
    }],
};

/// Set oneself a mission.
pub const MISSION_ADD: Tool = Tool {
    name: "mission_add",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Set yourself a mission. It stands before you until you end it.",
    params: &[
        Param {
            name: "brief",
            ty: "string",
            required: true,
            description: "What is to be reached, in a sentence or two.",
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
        call: r#"{"brief": "Know what stands on every shelf.", "steps": ["count each shelf", "write the sums down"]}"#,
        because: "It is more than a few turns can hold.",
    }],
};

/// What the prompt says of each beyond its fields.
pub(super) const SAID: &[Said] = &[
    Said {
        tool: MISSION_DONE.name,
        when: "as soon as what was asked is reached.",
        when_not: "while something of it is still to be done.",
        answer: ENDED_DONE,
    },
    Said {
        tool: MISSION_STEP.name,
        when: "when a step is done, in the same turn as what you do next.",
        when_not: "for a step that you mean to do.",
        answer: "Ticked off. Next: write the sums down",
    },
    Said {
        tool: MISSION_CANCEL.name,
        when: "when it cannot be done, or is no longer worth doing.",
        when_not: "because one way to it failed: try another.",
        answer: ENDED_NOT_DONE,
    },
    Said {
        tool: MISSION_ADD.name,
        when: "for what you want to reach and will take many turns.",
        when_not: "while you carry a mission: end that one first.",
        answer: "It is your mission now.",
    },
];

/// What ending a mission as done is answered with.
pub const ENDED_DONE: &str = "Your mission has ended, as done.";

/// What giving a mission up is answered with.
pub const ENDED_NOT_DONE: &str = "Your mission has ended, as not done.";

/// Every one of them, by name.
static MINE: [&str; 4] = [
    MISSION_DONE.name,
    MISSION_STEP.name,
    MISSION_CANCEL.name,
    MISSION_ADD.name,
];

/// Whether `tool` is one of these.
pub fn is_mine(tool: &str) -> bool {
    MINE.contains(&tool)
}

/// Those that a turn may call, for a character that is `carrying` a mission or none: one
/// carried is changed and ended, and another is set only when there is none.
pub fn offered(carrying: bool) -> &'static [&'static str] {
    let (of_one, of_none) = MINE.split_at(3);
    match carrying {
        true => of_one,
        false => of_none,
    }
}

/// How a call of one stands in the character's feed: with all that it says.
pub fn row(act: &Act) -> String {
    let said = |name: &str| act.args.get(name).and_then(Value::as_str);
    let of = ["found", "step", "why", "brief"].into_iter().find_map(said);
    let steps = list_arg(&act.args, "steps").unwrap_or_default();
    let parts: Vec<String> = of.map(String::from).into_iter().chain(steps).collect();
    format!("{} — {}", act.tool, parts.join("; "))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::acts::WORKSPACE_ACTS;
    use super::*;

    /// **Each is offered exactly when it can be made**, and every tool of the workspace
    /// that says `mission` is one of them.
    #[test]
    fn a_mission_carried_is_changed_and_none_is_set() {
        assert_eq!(
            offered(true),
            ["mission_done", "mission_step", "mission_cancel"]
        );
        assert_eq!(offered(false), ["mission_add"]);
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
                json!({"brief": "Count.", "steps": ["one", "two"]})
            ),
            "mission_add — Count.; one; two"
        );
    }
}
