//! The acts by which a drone directs its mission's task (`docs/drone_hall.md`
//! §3, §4): every one [`Availability::Granted`] — offered only while a mission
//! that runs a task is carried, wherever its carrier stands. The task itself is
//! started by the engine as the mission is taken, never by an act.

use crate::engine::tools::{Availability, Example, Param, Plane, Tool};

const fn param(name: &'static str, required: bool, description: &'static str) -> Param {
    Param {
        name,
        ty: "string",
        required,
        description,
    }
}

pub const RESEARCH: Tool = Tool {
    name: "research",
    at: &[],
    category: "Work",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Find something out on one of Zen's researchers: a task that reads the code, the \
                  web and the house's records, weighs what it finds, and answers on your handset. \
                  Use it for what your mission's task asks that is a fact — what something is, \
                  how it works, what the code or the web says — and give its answer back with \
                  `task_reply`. Then rest: its answer wakes you.",
    params: &[param(
        "question",
        true,
        "The question in full: what to find out, about what, and what the answer must say — a \
         researcher knows only what you write here.",
    )],
    examples: &[Example {
        situation: "Your coding task asks which version of the Sonos API the house's speakers \
                    speak.",
        call: r#"{"question":"Which version of the Sonos local control API do the Sonos speakers in the house speak? Check the effector bridge's Sonos code in the candle repository and the speakers' model, and say the version and where you found it."}"#,
        because: "It is a fact to be found, not a choice to be made: research finds it, and the \
                  task gets the answer.",
    }],
};

pub const TASK_REPLY: Tool = Tool {
    name: "task_reply",
    at: &[],
    category: "Work",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Answer the question your mission's task asked you on your handset, so it can go \
                  on: with what research found, with what a person said on your mission's group, \
                  or — for a choice between ways of doing it — by telling it to decide and say \
                  what it chose.",
    params: &[param(
        "answer",
        true,
        "The answer itself — what research found, what the person said, or \"decide it \
         yourself and say what you chose\".",
    )],
    examples: &[Example {
        situation: "The task asked whether to keep the old sensor driver or replace it.",
        call: r#"{"answer":"Replace it; nothing else uses the old driver."}"#,
        because: "It waits until it is answered.",
    }],
};

pub const TASK_NUDGE: Tool = Tool {
    name: "task_nudge",
    at: &[],
    category: "Work",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Steer your mission's task while it runs, when its news shows it going the wrong \
                  way.",
    params: &[param(
        "message",
        true,
        "What to change and why, in a sentence or two.",
    )],
    examples: &[Example {
        situation: "The task is reading the lift's code; the fault is the door sensor's.",
        call: r#"{"message":"The fault is in the door sensor's firmware, not the lift: look there."}"#,
        because: "A task heading the wrong way wastes its run.",
    }],
};

/// The acts a mission lends to direct its task.
pub const TASK_ACTS: &[Tool] = &[RESEARCH, TASK_REPLY, TASK_NUDGE];

/// Whether `tool` is one of these acts.
pub fn is_mine(tool: &str) -> bool {
    TASK_ACTS.iter().any(|t| t.name == tool)
}
