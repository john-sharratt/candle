//! A channel post nobody asked for (`docs/npc_conversations.md` §8).
//!
//! **The house's channel is not a mind's notebook.** Mirrored to the family's
//! `#home`, Zen's channel filled with what it was about to do — "I need to
//! check the weather conditions in the house", "I am checking if there are
//! any new messages", "There is nothing new to report" — posted on turns where
//! nothing had reached it and nobody had asked it anything. So a mind that
//! takes no orders posts on a channel only while a request stands that it
//! still owes an answer to, or a mission it carries asks for it; otherwise the
//! post is refused and the mind is told to rest. It answers what is said to it
//! with `reply`, and tells one person something with a private message, as
//! ever.

use crate::authority::ops::ActSource;
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;

/// What a mind is told of a channel post nothing asked for.
pub const NOTHING_ASKED: &str = "Nothing asks you to post on a channel: nobody is waiting on an \
     answer from you, and you carry no mission. The channel is the household's — answer what is \
     said to you there with `reply`, and tell one person something with a private message. If \
     nothing calls for you, `rest`.";

/// Whether `act` is a channel post by a mind that takes no orders
/// (`unordered`), nothing `asked` of it and no mission carried (`on_mission`):
/// if so, what refuses it.
pub fn refuses(act: &Act, unordered: bool, asked: bool, on_mission: bool) -> Option<&'static str> {
    let channel = act.tool == "message"
        && act
            .args
            .get("via")
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "channel");
    (channel && unordered && !asked && !on_mission).then_some(NOTHING_ASKED)
}

impl Runtime {
    /// [`refuses`], for an act the mind itself took.
    pub(crate) fn posted_unasked(&self, npc: u64, act: &Act, source: &ActSource) -> Option<String> {
        if !matches!(source, ActSource::Mind) {
            return None;
        }
        let (hosted, body) = self.body_of(npc)?;
        let (unordered, on_mission) = hosted.sim(|s| {
            (
                s.missions.is_unordered(&body),
                s.missions.is_on_mission(&body),
            )
        });
        let asked = self.scheduler.asked(npc, self.world_ms(npc)).is_some();
        refuses(act, unordered, asked, on_mission).map(str::to_string)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn message(via: &str) -> Act {
        Act {
            tool: "message",
            args: json!({"via": via, "to": "the channel", "intent": "I am checking for news"})
                .as_object()
                .unwrap()
                .clone(),
        }
    }

    /// **A channel post by a mind nothing asked is refused**; one owing an
    /// answer, one on a mission, one that takes orders, a private message and
    /// a reply are not.
    #[test]
    fn a_channel_post_nothing_asked_for_is_refused() {
        assert_eq!(
            refuses(&message("channel"), true, false, false),
            Some(NOTHING_ASKED)
        );
        assert_eq!(
            refuses(&message("channel"), true, true, false),
            None,
            "asked"
        );
        assert_eq!(
            refuses(&message("channel"), true, false, true),
            None,
            "a mission"
        );
        assert_eq!(
            refuses(&message("channel"), false, false, false),
            None,
            "a drone"
        );
        assert_eq!(refuses(&message("private"), true, false, false), None);
        let reply = Act {
            tool: "reply",
            args: Default::default(),
        };
        assert_eq!(refuses(&reply, true, false, false), None);
    }
}
