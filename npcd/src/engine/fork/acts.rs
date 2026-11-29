//! The acts a fork has in place of the mind's of the same names
//! (`docs/fork_and_merge.md` §3.1).
//!
//! **`reply` carries the words, not a meaning.** The mind's `reply` takes an
//! `intent` that a second decode writes into words, and that second decode is
//! where "I am turning on the lights" became "I have turned on the lights". A
//! fork's `reply` takes `text`, posted exactly as written on the request's
//! thread, by the context that has just read its acts' answers.
//!
//! Never in [`crate::engine::tools::CATALOG`], which is keyed by name: a turn
//! whose `Within` says it is a fork's ([`crate::engine::tools::Within::fork`])
//! takes these in place of the catalog's ([`counterpart`]), and they are
//! installed in the prompt under members of their own ([`member`]).

use crate::engine::tools::{Availability, Example, Param, Plane, Tool};

/// The category these are filed under, which is what tells them from the
/// catalog's acts of the same names.
pub const CATEGORY: &str = "Request";

/// Answer the one whose request the fork is working.
pub const REPLY: Tool = Tool {
    name: "reply",
    at: &[],
    category: CATEGORY,
    plane: Plane::Speech,
    availability: Availability::Always,
    description: "Answer the one whose request you are working, on the conversation they asked \
                  it on, in your own words, exactly as they will read them. Reply when you have \
                  the answer, and say what your acts' answers say: something is done when an \
                  act's answer says it is, and not before. When the work will take a while, a \
                  first line saying what you are doing is fine. Once you have replied and there is \
                  nothing left to do, call nothing more.",
    params: &[Param {
        name: "text",
        ty: "string",
        required: true,
        description: "The message itself, as they will read it.",
    }],
    examples: &[
        Example {
            situation: "John asked you to turn the lounge lights on. You connected to the lights, \
                        and `wiz_on` answered that the lounge is on.",
            call: r#"{"text":"Done, the lounge lights are on."}"#,
            because: "The act's answer says they are on, so you can say so. The words go to him \
                      as you write them.",
        },
        Example {
            situation: "Yen asked what the weather will be tomorrow, and the forecast you read \
                        says rain from noon.",
            call: r#"{"text":"Rain from about noon tomorrow, so take a coat if you're out."}"#,
            because: "You read it before you answered, so the answer is the forecast's, not a \
                      guess.",
        },
        Example {
            situation: "John asked you to find out why a build failed. It will take several reads \
                        of the logs, and you have not read any yet.",
            call: r#"{"text":"Looking into it now, I'll tell you what I find."}"#,
            because: "A first line for work that takes a while says what you are doing, never \
                      what you found: you have found nothing yet.",
        },
    ],
};

/// Every fork act, in the order the prompt lists them.
pub const FORK_ACTS: &[Tool] = &[REPLY];

/// The fork act standing in for the catalog's act `name`, when it has one.
pub fn counterpart(name: &str) -> Option<&'static Tool> {
    FORK_ACTS.iter().find(|t| t.name == name)
}

/// Whether `t` is one of these rather than the catalog's act of its name.
pub fn is_fork_act(t: &Tool) -> bool {
    t.category == CATEGORY
}

/// The prompt member a fork act is installed under, beside the catalog's act
/// of the same name.
pub fn member(name: &str) -> String {
    format!("request/{name}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tools::{by_name, CATALOG};

    #[test]
    fn each_fork_act_stands_in_for_a_catalog_act_of_its_name() {
        for t in FORK_ACTS {
            assert!(is_fork_act(t));
            assert!(
                by_name(t.name).is_some(),
                "`{}` stands in for nothing",
                t.name
            );
            assert!(!CATALOG.iter().any(is_fork_act));
            assert!(!t.examples.is_empty(), "`{}` has no example", t.name);
        }
        assert_eq!(member("reply"), "request/reply");
        assert_eq!(counterpart("reply").map(|t| t.category), Some(CATEGORY));
        assert!(counterpart("message").is_none());
    }

    /// **A fork's reply is the words.** It takes one argument, the text, and
    /// nothing a second decode would write words from.
    #[test]
    fn a_forks_reply_takes_the_text_and_nothing_else() {
        let names: Vec<&str> = REPLY.params.iter().map(|p| p.name).collect();
        assert_eq!(names, ["text"]);
        assert!(REPLY.params[0].required);
        for e in REPLY.examples {
            let call: serde_json::Value = serde_json::from_str(e.call).unwrap();
            assert!(call["text"].is_string(), "{}", e.call);
        }
    }
}
