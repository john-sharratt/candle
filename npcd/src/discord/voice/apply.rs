//! A call's world half, made on the world's authority
//! (`docs/npcd_discord_voice.md` §7.1, §8): its thread opened when the call
//! starts, each line the person said heard on it, to the character, and the
//! thread closed when the call ends.
//!
//! A line carries [`Origin::Voice`], so the thread says it was heard, and
//! the character it was said to, so that character is told it urgently, as
//! a DM line is. Its speaker joins the thread at its end on their first line.

use std::slice;

use crate::sim::phone::{call_id, Origin, Said, Who};
use crate::world::Hosted;

/// Open the call thread of `channel` in server `guild`, named `name`, with
/// `character` on it: the thread's id.
pub fn call_opened(
    hosted: &Hosted,
    guild: u64,
    channel: u64,
    name: &str,
    character: &Who,
) -> String {
    hosted.with_sim(|s| {
        s.threads
            .open_call(guild, channel, name, slice::from_ref(character))
    })
}

/// Say `text`, heard from `from`, on the call thread of `channel` in server
/// `guild`, to the member `to` (by id): whether the thread holds it now. A
/// call with no open thread takes nothing.
pub fn call_heard(
    hosted: &Hosted,
    guild: u64,
    channel: u64,
    from: &Who,
    text: &str,
    to: &str,
) -> bool {
    let thread = call_id(guild, channel);
    hosted.with_sim(|s| {
        if !s.threads.get(&thread).is_some_and(|t| t.open) {
            return false;
        }
        s.threads.join(&thread, from);
        let said = Said {
            text: text.to_string(),
            origin: Some(Origin::Voice { guild, channel }),
            to: Some(to.to_string()),
            account: Some(from.id.clone()),
            ..Said::default()
        };
        s.threads.send_on(&thread, &from.id, said).is_ok()
    })
}

/// Close the call thread of `channel` in server `guild`, keeping what was
/// said: whether there was one.
pub fn call_ended(hosted: &Hosted, guild: u64, channel: u64) -> bool {
    hosted.with_sim(|s| s.threads.close(&call_id(guild, channel)))
}

/// What `character` said on the call thread of `channel` in server `guild`
/// after line `after`, each with its seq, in order: the words the call is
/// to say.
pub fn said_after(
    hosted: &Hosted,
    guild: u64,
    channel: u64,
    character: &str,
    after: u64,
) -> Vec<(u64, String)> {
    hosted.sim(|s| {
        s.threads
            .get(&call_id(guild, channel))
            .map(|t| {
                t.messages
                    .iter()
                    .filter(|m| m.seq > after && m.from == character)
                    .map(|m| (m.seq, m.text.clone()))
                    .collect()
            })
            .unwrap_or_default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../npc-map/maps");

    /// **A call's lines are heard on its thread, to the character, and its
    /// replies are read back**: the speaker joins on their first line, each
    /// line carries the call as its origin, the character's lines after a
    /// seq come back in order, and a call with no open thread takes nothing.
    #[test]
    fn a_call_is_heard_on_its_thread_and_answered() {
        let hosted = Hosted::load("creators-vault", ROOMS).unwrap();
        let zen = Who::new("npc-1", "Zen");
        let wren = Who::new("discord:31", "Wren (@wren)");
        assert!(
            !call_heard(&hosted, 600, 610, &wren, "hello?", "npc-1"),
            "no call, no thread"
        );
        let thread = call_opened(&hosted, 600, 610, "Zenworld 🔊 #lounge", &zen);
        assert_eq!(thread, "call:600:610");
        assert!(call_heard(
            &hosted,
            600,
            610,
            &wren,
            "A man said to the universe",
            "npc-1"
        ));
        hosted.with_sim(|s| {
            s.threads
                .send_on(&thread, "npc-1", Said::words("I hear you."))
                .unwrap();
            s.threads
                .send_on(&thread, "npc-1", Said::words("Tell me more."))
                .unwrap();
        });
        let (members, said) = hosted.sim(|s| {
            let t = s.threads.get(&thread).unwrap();
            (
                t.members.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
                t.messages
                    .iter()
                    .map(|m| (m.seq, m.from.clone(), m.origin, m.to.clone()))
                    .collect::<Vec<_>>(),
            )
        });
        assert_eq!(members, ["npc-1", "discord:31"]);
        let voice = Some(Origin::Voice {
            guild: 600,
            channel: 610,
        });
        assert_eq!(
            said,
            [
                (
                    1,
                    "discord:31".to_string(),
                    voice,
                    Some("npc-1".to_string())
                ),
                (2, "npc-1".to_string(), None, None),
                (3, "npc-1".to_string(), None, None),
            ]
        );
        assert_eq!(
            said_after(&hosted, 600, 610, "npc-1", 1),
            [
                (2, "I hear you.".to_string()),
                (3, "Tell me more.".to_string())
            ]
        );
        assert_eq!(said_after(&hosted, 600, 610, "npc-1", 3), []);
        assert!(call_ended(&hosted, 600, 610));
        assert!(!call_heard(
            &hosted,
            600,
            610,
            &wren,
            "still there?",
            "npc-1"
        ));
    }
}
