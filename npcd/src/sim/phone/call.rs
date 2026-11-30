//! A voice call's thread (`docs/npcd_discord_voice.md` §8): a group in the
//! character's world, `call:<guild>:<channel>`, named for its seat, opened
//! when the call starts and closed when it ends, then kept as a closed group
//! is. Its id is its seat's, so a call finds its thread with no record of its
//! own, and the bot leaving and rejoining the channel is the same thread.
//! While its call stands it is never one of the quiet groups a world forgets:
//! a room nobody has spoken in for a while is still a room someone can speak
//! into.

use super::thread::Kind;
use super::{Threads, Who};

/// The thread of the call in voice channel `channel` of server `guild`.
pub fn call_id(guild: u64, channel: u64) -> String {
    format!("call:{guild}:{channel}")
}

/// Whether thread `id` is a call's.
pub fn is_call(id: &str) -> bool {
    id.starts_with("call:")
}

impl Threads {
    /// The call thread of `channel` in server `guild`, open, named `name`,
    /// with `members` on it: opened when there is none, opened again when it
    /// was closed, and joined by any member not on it — so a call starting
    /// again is the same thread.
    pub fn open_call(&mut self, guild: u64, channel: u64, name: &str, members: &[Who]) -> String {
        let id = call_id(guild, channel);
        match self.threads.get_mut(&id) {
            Some(t) if t.kind() == Kind::Group => {
                t.open = true;
                t.name = name.to_string();
                for m in members {
                    t.add(&m.id, &m.name);
                }
            }
            _ => {
                self.insert_group(id.clone(), name, members, false);
                self.forget_quiet_groups();
            }
        }
        id
    }
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::*;
    use crate::sim::phone::{Said, KEEP_GROUPS};

    /// **A call's thread is its seat's**: opened once under its seat's id,
    /// not standing; a member joins at its end; closed and opened again, it is
    /// the same thread with what was said on it.
    #[test]
    fn a_call_thread_is_its_seats_and_opens_again() {
        let mut threads = Threads::new();
        let zen = Who::new("npc-1", "Zen");
        let wren = Who::new("discord:31", "Wren");
        let id = threads.open_call(600, 610, "Zenworld 🔊 #lounge", slice::from_ref(&zen));
        assert_eq!(id, "call:600:610");
        threads.send_on(&id, "npc-1", Said::words("hello")).unwrap();
        assert_eq!(
            threads.open_call(
                600,
                610,
                "Zenworld 🔊 #lounge",
                &[zen.clone(), wren.clone()]
            ),
            id
        );
        let t = threads.get(&id).unwrap();
        assert!(t.open && !t.permanent);
        assert_eq!(
            t.members.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["npc-1", "discord:31"]
        );
        threads.close(&id);
        threads.open_call(600, 610, "Zenworld 🔊 #lounge", &[zen]);
        let t = threads.get(&id).unwrap();
        assert!(
            t.open && !t.permanent,
            "a closed call opens again, not standing"
        );
        assert_eq!(t.messages.len(), 1, "what was said is kept");
        assert_eq!(threads.len(), 1);
    }

    /// **A standing call is never forgotten as a quiet group**: with a world's
    /// fill of groups opened after it, the open call stays and the quietest
    /// other group goes; once closed, it is a group like any other.
    #[test]
    fn an_open_call_outlives_the_quiet_groups() {
        let mut threads = Threads::new();
        let zen = Who::new("npc-1", "Zen");
        let call = threads.open_call(600, 610, "call", slice::from_ref(&zen));
        let first = threads.open_group("g0", slice::from_ref(&zen));
        for i in 1..=KEEP_GROUPS {
            threads.open_group(&format!("g{i}"), slice::from_ref(&zen));
        }
        assert!(threads.get(&call).is_some(), "the open call stays");
        assert!(threads.get(&first).is_none(), "the quietest group went");
        threads.close(&call);
        threads.open_group("one more", slice::from_ref(&zen));
        assert!(threads.get(&call).is_none(), "a closed call is a group");
    }
}
