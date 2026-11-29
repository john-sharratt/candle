//! The line a merge leaves at the trunk's head (`docs/fork_and_merge.md`
//! §5.2): written by the engine from what the fork did, never by a model.
//!
//! It tells the trunk's next turn that a request was worked beside it and is
//! now in its history, right behind where it is — what was asked, what was
//! done and what came of it, and what was said — so a turn that reads it knows
//! the work is done without doing it again, and recall finds the whole range
//! from it.

/// One act a fork made, and what came of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Done {
    /// The act as it is summarised.
    pub act: String,
    /// The first line of its answer.
    pub answer: String,
    pub landed: bool,
}

/// What a fork did with `name`'s request: `asked` is what they wrote, `done`
/// each act it made apart from its replies, in order, and `told` each reply.
pub fn notice(name: &str, asked: &[String], done: &[Done], told: &[String]) -> String {
    let quoted = |s: &[String]| {
        s.iter()
            .map(|t| format!("\"{}\"", t.trim()))
            .collect::<Vec<_>>()
            .join(" then ")
    };
    let mut parts = vec![format!(
        "{name}'s request was worked beside you, and is now in your history just behind this: \
         they wrote {}.",
        quoted(asked)
    )];
    if !done.is_empty() {
        let acts: Vec<String> = done
            .iter()
            .map(|d| match d.landed {
                true => format!("{} ({})", d.act, d.answer.trim()),
                false => format!("{}, refused ({})", d.act, d.answer.trim()),
            })
            .collect();
        parts.push(format!("You did: {}.", acts.join("; ")));
    }
    parts.push(match told.is_empty() {
        true => format!("You did not answer {name}."),
        false => format!("You told {name}: {}.", quoted(told)),
    });
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_notice_says_what_was_asked_done_and_told() {
        assert_eq!(
            notice(
                "John",
                &["turn the lounge lights on".into()],
                &[
                    Done {
                        act: "terminal_connect — lights".into(),
                        answer: "You are connected to the lights.".into(),
                        landed: true,
                    },
                    Done {
                        act: "wiz_on — lounge".into(),
                        answer: "lounge is on".into(),
                        landed: true,
                    },
                ],
                &["Done, the lounge lights are on.".into()],
            ),
            "John's request was worked beside you, and is now in your history just behind this: \
             they wrote \"turn the lounge lights on\". You did: terminal_connect — lights (You \
             are connected to the lights.); wiz_on — lounge (lounge is on). You told John: \
             \"Done, the lounge lights are on.\"."
        );
    }

    /// **A request left unanswered says so**, and a refused act says it was
    /// refused.
    #[test]
    fn a_notice_says_what_was_refused_and_left_unanswered() {
        assert_eq!(
            notice(
                "Yen",
                &["what's the weather".into(), "tomorrow".into()],
                &[Done {
                    act: "weather_read".into(),
                    answer: "The forecast could not be reached.".into(),
                    landed: false,
                }],
                &[],
            ),
            "Yen's request was worked beside you, and is now in your history just behind this: \
             they wrote \"what's the weather\" then \"tomorrow\". You did: weather_read, refused \
             (The forecast could not be reached.). You did not answer Yen."
        );
    }
}
