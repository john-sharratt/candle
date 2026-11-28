//! The server's layout (`docs/npcd_discord.md` §3.6): its categories, every
//! channel the bridge keeps placed under its own, and — once — what the layout
//! has no place for deleted.
//!
//! | Category | Channels |
//! |---|---|
//! | [`CHARACTERS`] | every character's own channel ([`super::dms`]) |
//! | [`HOME`] | `#home`, the world's own channel, and `#alerts`, a room |
//! | [`MISSIONS`] | every posted mission's group ([`super::groups`]) |
//!
//! `#general` stands under none, and is kept. The categories are found by
//! name or made, and recorded; a channel standing under the wrong one, or
//! under none, is moved, and `#home` is renamed to `home` when it is called
//! anything else. The sweep runs once, as the layout is first kept: every text
//! channel that is none of the layout's and not `#general` is deleted, and the
//! mirror forgets it — a room's thread closed and kept in the world, a
//! character's own group left open there, unmirrored.

use std::collections::BTreeSet;

use super::channels::channel_thread;
use super::record::{Guild, Kind, Layout};
use crate::api::{now_ms, Authored};
use crate::discord::client::GuildChannel;
use crate::discord::error::DiscordError;
use crate::discord::online::Online;
use crate::discord::trace::note::{Direction, Note};
use crate::discord::trace::{failed, note};
use crate::world::Hosted;

/// The category every character's own channel stands under.
pub const CHARACTERS: &str = "Characters";

/// The category `#home` and `#alerts` stand under.
pub const HOME: &str = "Home";

/// The category every posted mission's group stands under.
pub const MISSIONS: &str = "Missions";

/// What the world's own channel is called.
pub const HOME_CHANNEL: &str = "home";

/// The channel kept for what must not be missed.
pub const ALERTS: &str = "alerts";

/// What `#alerts` is for, as its description says it.
pub const ALERTS_TOPIC: &str = "What must not be missed: a machine down, the cluster unwell, a \
                                device that stopped answering, somebody home or gone.";

/// The channel kept whatever the layout: the server's own.
pub const GENERAL: &str = "general";

/// `guild`'s layout as `bot`, its listener, keeps it: recorded, or its
/// categories found by name or made, and recorded.
pub async fn ensure(
    a: &Authored,
    bot: &Online,
    hosted: &Hosted,
    guild: &Guild,
) -> Result<Layout, DiscordError> {
    if let Some(layout) = hosted.mirror(|m| m.layout()) {
        return Ok(layout);
    }
    let channels = read(a, bot, guild).await?;
    let mut ids = [0u64; 3];
    for (slot, name) in ids.iter_mut().zip([CHARACTERS, HOME, MISSIONS]) {
        *slot = match channels
            .iter()
            .find(|c| c.is_category() && c.name.eq_ignore_ascii_case(name))
        {
            Some(found) => found.id,
            None => a
                .discord
                .create_category(&bot.token, guild.guild_id, name)
                .await
                .inspect_err(|e| said(a, bot, guild, &format!("category not made: {e}")))?,
        };
    }
    let layout = Layout {
        characters: ids[0],
        home: ids[1],
        missions: ids[2],
        swept: false,
    };
    hosted.with_mirror(|m| m.set_layout(layout));
    note(
        a,
        bot.npc,
        Note::new(now_ms(), Direction::Out, "mirror", "layout_made").guild(guild.guild_id),
    );
    Ok(layout)
}

/// Where each channel the bridge keeps belongs, by channel: its category,
/// and the name it must have, when it must have one.
pub fn placement(hosted: &Hosted, layout: &Layout) -> Vec<(u64, u64, Option<&'static str>)> {
    let mut out = Vec::new();
    let home = channel_thread(hosted).and_then(|t| hosted.mirror(|m| m.thread(&t)));
    if let Some(home) = home {
        out.push((home.channel_id, layout.home, Some(HOME_CHANNEL)));
    }
    for (_, own) in hosted.mirror(|m| m.owns()) {
        out.push((own.channel_id, layout.characters, None));
    }
    for (thread, mirrored) in hosted.mirror(|m| m.threads()) {
        if mirrored.kind == Kind::Group
            && !mirrored.archived
            && hosted.sim(|s| s.missions.is_mission_thread(&thread))
        {
            out.push((mirrored.channel_id, layout.missions, None));
        }
    }
    out
}

/// The text channels of `channels` the layout has no place for: none of
/// `kept`, not `#general`, not `#alerts` under Home.
pub fn unplaced<'a>(
    channels: &'a [GuildChannel],
    kept: &BTreeSet<u64>,
    layout: &Layout,
) -> Vec<&'a GuildChannel> {
    channels
        .iter()
        .filter(|c| c.is_text() && !kept.contains(&c.id))
        .filter(|c| !c.name.eq_ignore_ascii_case(GENERAL))
        .filter(|c| !(c.name.eq_ignore_ascii_case(ALERTS) && c.parent_id == Some(layout.home)))
        .collect()
}

/// Keep `guild`'s channels as `layout` places them: `#alerts` made under
/// Home when it is missing, each kept channel moved under its category and
/// named as it must be, and — once — what has no place deleted.
pub async fn arrange(a: &Authored, bot: &Online, hosted: &Hosted, guild: &Guild, layout: Layout) {
    let Ok(channels) = read(a, bot, guild).await else {
        return;
    };
    let has_alerts = channels.iter().any(|c| {
        c.is_text() && c.name.eq_ignore_ascii_case(ALERTS) && c.parent_id == Some(layout.home)
    });
    if !has_alerts {
        let made = a
            .discord
            .create_channel(&bot.token, guild.guild_id, ALERTS, Some(layout.home), &[])
            .await;
        let described = match made {
            Ok(id) => {
                a.discord
                    .describe_channel(&bot.token, id, ALERTS_TOPIC)
                    .await
            }
            Err(e) => Err(e),
        };
        if let Err(e) = described {
            said(a, bot, guild, &format!("#alerts not made: {e}"));
        }
    }
    let placed = placement(hosted, &layout);
    for (channel_id, parent, name) in &placed {
        let Some(c) = channels.iter().find(|c| c.id == *channel_id) else {
            continue;
        };
        let rename = name.filter(|n| !c.name.eq_ignore_ascii_case(n));
        let reparent = (c.parent_id != Some(*parent)).then_some(*parent);
        if rename.is_none() && reparent.is_none() {
            continue;
        }
        if let Err(e) = a
            .discord
            .edit_channel(&bot.token, c.id, rename, reparent)
            .await
        {
            said(a, bot, guild, &format!("channel not placed: {e}"));
        }
    }
    if layout.swept {
        return;
    }
    let kept: BTreeSet<u64> = placed.iter().map(|(id, _, _)| *id).collect();
    for c in unplaced(&channels, &kept, &layout) {
        if let Err(e) = a.discord.delete_channel(&bot.token, c.id).await {
            said(a, bot, guild, &format!("#{} not deleted: {e}", c.name));
            return;
        }
        forget(hosted, c.id);
        note(
            a,
            bot.npc,
            Note::new(now_ms(), Direction::Out, "mirror", "channel_deleted")
                .guild(guild.guild_id)
                .channel(c.id),
        );
    }
    hosted.with_mirror(|m| {
        m.set_layout(Layout {
            swept: true,
            ..layout
        })
    });
}

/// Forget every mirror of channel `channel_id`, which is deleted, and post
/// nothing more there. A room's thread is closed and kept in the world —
/// the channel was all it was; any other thread (a character's own group)
/// stays open in the world, unmirrored.
fn forget(hosted: &Hosted, channel_id: u64) {
    let gone: Vec<(String, Kind)> = hosted
        .mirror(|m| m.threads())
        .into_iter()
        .filter(|(_, m)| m.channel_id == channel_id)
        .map(|(thread, m)| (thread, m.kind))
        .collect();
    for (thread, kind) in gone {
        hosted.with_mirror(|m| m.remove_thread(&thread));
        if kind == Kind::Room {
            hosted.with_sim(|s| s.threads.close(&thread));
        }
    }
    if let Some((npc, _)) = hosted.mirror(|m| m.own_by_channel(channel_id)) {
        hosted.with_mirror(|m| m.remove_own(npc));
    }
    hosted.with_mirror(|m| m.remove_hook(channel_id));
}

async fn read(
    a: &Authored,
    bot: &Online,
    guild: &Guild,
) -> Result<Vec<GuildChannel>, DiscordError> {
    a.discord
        .guild_channels(&bot.token, guild.guild_id)
        .await
        .inspect_err(|e| said(a, bot, guild, &format!("channels not read: {e}")))
}

fn said(a: &Authored, bot: &Online, guild: &Guild, what: &str) {
    failed(
        a,
        bot.npc,
        Note::new(now_ms(), Direction::Out, "mirror", what).guild(guild.guild_id),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channel(id: u64, kind: u8, name: &str, parent: Option<u64>) -> GuildChannel {
        GuildChannel {
            id,
            kind,
            name: name.into(),
            topic: None,
            parent_id: parent,
        }
    }

    const LAYOUT: Layout = Layout {
        characters: 1,
        home: 2,
        missions: 3,
        swept: false,
    };

    /// **What the layout has no place for is every text channel not kept**:
    /// never a category, `#general`, or `#alerts` under Home — though an
    /// `#alerts` somewhere else is one.
    #[test]
    fn what_has_no_place_is_every_text_channel_not_kept() {
        let channels = [
            channel(1, 4, "Characters", None),
            channel(10, 0, "zen", Some(1)),
            channel(11, 0, "general", None),
            channel(12, 0, "alerts", Some(2)),
            channel(13, 0, "alerts", None),
            channel(14, 0, "backstage", None),
            channel(15, 0, "sharratt-morning-briefing", None),
            channel(16, 2, "voice", None),
        ];
        let kept = BTreeSet::from([10]);
        let gone: Vec<u64> = unplaced(&channels, &kept, &LAYOUT)
            .iter()
            .map(|c| c.id)
            .collect();
        assert_eq!(gone, [13, 14, 15]);
    }
}
