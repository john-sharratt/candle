//! A character's answers, posted to its DMs (`docs/npcd_discord.md` §5.1, the
//! DM half).
//!
//! Each beat of the bots, for each DM of a bot: every message of the
//! character's direct thread with the person past the DM's
//! `mirrored_through` not written in that DM is posted, in order — the
//! character's as the text it is, the person's own as a quoted line with
//! where they wrote it (`> Wren (console): …`, `> Wren (#zen): …` for a line
//! written in the character's channel, `docs/npcd_discord.md` §3.6), since a
//! bot cannot post as a person — each cut to Discord's 2,000 characters. The cursor moves past a message
//! only once all of it was posted. A `429` waits `retry_after` and tries
//! again; anything else leaves the cursor where it is, so a gap is retried,
//! never skipped — after a hold that doubles with each refusal in a row
//! (`crate::discord::world::hold`), so a refused DM is not asked again on
//! every beat.
//!
//! A linked person the character writes to with no DM yet gets one opened
//! (`POST /users/@me/channels`): what the character has written to them
//! since the bot came online is posted there. Discord opens one only to a
//! person the bot shares a server with; refused that (`50278`), what was
//! written stays unposted, and Discord is not asked again until the
//! character writes again.

use std::collections::HashMap;
use std::sync::Arc;

use super::record::Dm;
use crate::accounts::public_id;
use crate::api::{now_ms, Authored};
use crate::discord::link::index;
use crate::discord::message::snowflake_at;
use crate::discord::online::Online;
use crate::discord::post::split::{split, LIMIT};
use crate::discord::post::{post as send, posted, Post, Target};
use crate::discord::rejected::Rejected;
use crate::discord::trace::note;
use crate::discord::trace::note::{Direction, Note};
use crate::discord::world::dms::channel_name;
use crate::discord::world::hold::{FAILED_FOR, REFUSED_FOR};
use crate::sim::phone::{Message, Origin};
use crate::world::Hosted;

/// For each linked person with no DM yet, the last seq of the character's
/// thread with them that Discord would not open a DM for.
pub type Unreachable = HashMap<String, u64>;

/// Post what is waiting in `bot`'s DMs.
pub async fn post(
    a: &Arc<Authored>,
    bot: &Online,
    unreachable: &mut Unreachable,
) -> Result<(), Rejected> {
    let Some((hosted, body)) = a
        .runtime
        .as_ref()
        .and_then(|rt| rt.body_of(bot.npc))
        .filter(|(hosted, _)| hosted.id() == bot.world)
    else {
        return Ok(());
    };
    if hosted.read(|w| w.actor(&body).is_none()) {
        return Ok(());
    }

    for (account, dm) in hosted.dms(|d| d.of(bot.npc)) {
        let person = public_id(&account);
        let waiting = waiting(&hosted, &person, &body, dm.mirrored_through);
        deliver(a, bot, &hosted, &account, dm, &body, waiting).await?;
    }

    for (discord_id, account) in index::all(&a.npcs.substrate()) {
        if hosted.dms(|d| d.get(bot.npc, &account)).is_some() {
            continue;
        }
        let Ok(user_id) = discord_id.parse::<u64>() else {
            continue;
        };
        let person = public_id(&account);
        let written: Vec<Message> = waiting(&hosted, &person, &body, 0)
            .messages
            .into_iter()
            .map(|(m, _)| m)
            .filter(|m| m.from == body && m.at_ms >= bot.since_ms)
            .collect();
        let (Some(first), Some(last)) = (written.first(), written.last()) else {
            continue;
        };
        // Asked once for what the character has written so far; asked again
        // only once it writes more.
        let tried = unreachable.get(&account).copied().unwrap_or(0);
        if last.seq <= tried {
            continue;
        }
        let channel_id = match a.discord.open_dm(&bot.token, user_id).await {
            Ok(channel_id) => channel_id,
            Err(e) if e.no_shared_server() => {
                note(
                    a,
                    bot.npc,
                    Note::new(now_ms(), Direction::Out, "dm_open", "no_shared_server")
                        .author(user_id)
                        .seq(last.seq),
                );
                unreachable.insert(account, last.seq);
                continue;
            }
            Err(e) => {
                Rejected::or_logged(bot.npc, "a DM's opening", e)?;
                continue;
            }
        };
        unreachable.remove(&account);
        let dm = Dm {
            channel_id,
            user_id,
            mirrored_through: first.seq - 1,
            mirrored_part: 0,
            // Anything the person writes from now is newer than this.
            last_seen_discord: snowflake_at(now_ms()),
        };
        hosted.with_dms(|d| d.put(bot.npc, &account, dm));
        let waiting = waiting(&hosted, &person, &body, dm.mirrored_through);
        deliver(a, bot, &hosted, &account, dm, &body, waiting).await?;
    }
    Ok(())
}

/// What is waiting on a direct thread: its id, and its messages to post,
/// each with the name of who said it.
struct Waiting {
    thread: String,
    messages: Vec<(Message, String)>,
}

/// The messages of `person`'s direct thread with the character's `body` past
/// seq `through`, oldest first.
fn waiting(hosted: &Hosted, person: &str, body: &str, through: u64) -> Waiting {
    hosted.sim(|s| {
        s.threads
            .direct_between(person, body)
            .map(|t| Waiting {
                thread: t.id.clone(),
                messages: t
                    .messages
                    .iter()
                    .filter(|m| m.seq > through)
                    .map(|m| {
                        let by = t.member(&m.from).map_or(m.from.clone(), |w| w.name.clone());
                        (m.clone(), by)
                    })
                    .collect(),
            })
            .unwrap_or(Waiting {
                thread: String::new(),
                messages: Vec::new(),
            })
    })
}

/// Person `by`'s line `m` as a bot posts it to their DM: quoted, with where
/// it was said — the console, the character's channel `#own`, or a call.
fn quoted(by: &str, m: &Message, own: &str) -> String {
    match m.origin {
        Some(Origin::Discord { .. }) => format!("> {by} (#{own}): {}", m.text),
        Some(Origin::Voice { .. }) => format!("> {by} (on a call): {}", m.text),
        None => format!("> {by} (console): {}", m.text),
    }
}

/// Post `waiting` to `dm`'s channel in order, moving its cursor past each
/// message once all of it is posted; stopping at the first that is not.
async fn deliver(
    a: &Authored,
    bot: &Online,
    hosted: &Hosted,
    account: &str,
    mut dm: Dm,
    body: &str,
    waiting: Waiting,
) -> Result<(), Rejected> {
    // A DM Discord refused holds off as a world's mirror does
    // (`crate::discord::world::hold`): asked again on every beat, a person
    // who closed their DMs costs two invalid requests a second.
    let held = format!("dm/{}", dm.channel_id);
    if a.bots.mirror_held(&held) {
        return Ok(());
    }
    let own = hosted
        .read(|w| w.actor(body).map(|x| channel_name(&x.name)))
        .unwrap_or_default();
    for (m, by) in waiting.messages {
        // Written in this DM: it stands here already.
        if m.written_in(dm.channel_id) {
            dm.mirrored_through = m.seq;
            dm.mirrored_part = 0;
            hosted.with_dms(|d| d.put(bot.npc, account, dm));
            continue;
        }
        // The character's line as it was said; the person's own quoted with
        // where they wrote it, since a bot cannot post as a person.
        let text = match m.from == body {
            true => m.text.clone(),
            false => quoted(&by, &m, &own),
        };
        let parts = split(&text, LIMIT);
        let mut last = 0;
        // **Each part is cursored**: `split` is the same over the same text,
        // so a line that failed part-way resumes at the part it stopped at.
        for (i, part) in parts.iter().enumerate().skip(dm.mirrored_part as usize) {
            let to = Target {
                kind: "dm",
                channel: dm.channel_id,
                thread: &waiting.thread,
                seq: m.seq,
                part: i as u32,
            };
            match send(a, bot, to, part).await? {
                Post::Posted(id) => {
                    last = id;
                    dm.mirrored_part = i as u32 + 1;
                    hosted.with_dms(|d| d.put(bot.npc, account, dm));
                }
                Post::Forbidden | Post::Gone => {
                    a.bots.hold_mirror(&held, REFUSED_FOR);
                    return Ok(());
                }
                Post::Unposted => {
                    a.bots.hold_mirror(&held, FAILED_FOR);
                    return Ok(());
                }
            }
        }
        let to = Target {
            kind: "dm",
            channel: dm.channel_id,
            thread: &waiting.thread,
            seq: m.seq,
            part: 0,
        };
        posted(a, bot, to, last, parts.len());
        dm.mirrored_through = m.seq;
        dm.mirrored_part = 0;
        hosted.with_dms(|d| d.put(bot.npc, account, dm));
        a.bots.mirror_cleared(&held);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(origin: Option<Origin>) -> Message {
        Message {
            from: "u_john".into(),
            text: "Turn the lights on.".into(),
            intent: None,
            seq: 4,
            at_ms: 0,
            origin,
            to: None,
            requests: None,
            account: None,
        }
    }

    /// **A person's line is quoted with where they wrote it**: the console,
    /// or the character's own channel.
    #[test]
    fn a_persons_line_is_quoted_with_where_it_was_written() {
        assert_eq!(
            quoted("John", &line(None), "zen"),
            "> John (console): Turn the lights on."
        );
        let in_channel = Some(Origin::Discord {
            message: 9,
            channel: 77,
        });
        assert_eq!(
            quoted("John", &line(in_channel), "zen"),
            "> John (#zen): Turn the lights on."
        );
    }
}
