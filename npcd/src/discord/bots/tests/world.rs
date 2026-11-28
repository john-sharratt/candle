//! A world mirrored into its own Discord server (`docs/npcd_discord.md`
//! §3.1, §3.6, §4.4, §5), against the fake gateway and REST API: the layout's
//! categories and `#home` made under Home, and its webhook, what the world says posted by the speaker's own bot
//! or the webhook under the speaker's name, a Creator's post on Discord heard
//! on the channel and not posted back, everyone else's dropped, and the
//! records the world keeps of it.

use std::slice;

use serde_json::{json, Value};

use super::*;
use crate::accounts::public_id;
use crate::discord::fake::{FIRST_CHANNEL, HOOK_OFFSET, HOOK_TOKEN};
use crate::discord::trace::note::Direction;
use crate::discord::world::layout::{CHARACTERS, HOME, HOME_CHANNEL as CHANNEL_NAME, MISSIONS};
use crate::discord::world::record::{hook_name, Guild, Kind};
use crate::engine::speaking_as;
use crate::npcs::npc_id_wire;
use crate::sim::phone::{direct_id, CHANNEL as THE_CHANNEL};

/// The world's server, a channel it already has, the layout's categories the
/// listener makes first, and the channel it makes for the world's open
/// channel under Home.
const GUILD: u64 = 600;
const GENERAL: u64 = 610;
const CHARACTERS_MADE: u64 = FIRST_CHANNEL;
const HOME_MADE: u64 = FIRST_CHANNEL + 1;
const MISSIONS_MADE: u64 = FIRST_CHANNEL + 2;
const MADE: u64 = FIRST_CHANNEL + 3;
/// The Creator's Discord user, and somebody linked to nothing.
const ADA: u64 = 99;
const KIT: u64 = 88;

/// A message in the made channel from `author`.
fn posted_in_world(id: u64, author: u64, content: &str) -> Value {
    json!({
        "id": id.to_string(),
        "channel_id": MADE.to_string(),
        "guild_id": GUILD.to_string(),
        "author": { "id": author.to_string(), "username": "someone" },
        "content": content,
    })
}

/// A Discord message id from a moment after now.
fn later() -> u64 {
    snowflake_at(now_ms() + 1_000)
}

impl Daemon {
    /// The world's server set, with Zen its listener and Zen and Wick on the
    /// world's channel.
    fn serve_world(&self) {
        self.discord.channels(&[(GENERAL, 0, "general")]);
        self.hosted.with_sim(|s| {
            s.enrol(&Who::new("zen", "Zen"));
            s.enrol(&Who::new("wick", "Wick"));
        });
        self.hosted.with_mirror(|m| {
            m.set_guild(Some(Guild {
                guild_id: GUILD,
                name: "Life".into(),
                listener: self.zen,
            }))
        });
    }

    /// The world's channel's thread.
    fn the_channel(&self) -> String {
        self.hosted
            .sim(|s| {
                s.threads
                    .iter()
                    .find(|t| t.permanent && t.name == THE_CHANNEL)
                    .map(|t| t.id.clone())
            })
            .expect("the world's channel")
    }

    /// `who`, by the name they go by, says `text` on the world's channel.
    fn on_channel(&self, who: &str, text: &str) {
        self.hosted.with_sim(|s| {
            let id = s.roster_id(who).expect("on the roster").to_string();
            s.threads.send(&id, THE_CHANNEL, Said::words(text)).unwrap();
        });
    }

    /// What the world's channel carries, as `(who, text, from_discord)`.
    fn channel_said(&self) -> Vec<(String, String, bool)> {
        self.said_on(&self.the_channel())
    }

    /// The webhook posts the fake was sent, as `(username, content)`.
    fn hooked(&self) -> Vec<(String, String)> {
        self.discord
            .seen()
            .into_iter()
            .filter(|s| s.path.starts_with("/webhooks/"))
            .map(|s| {
                (
                    s.body["username"].as_str().unwrap_or_default().into(),
                    s.body["content"].as_str().unwrap_or_default().into(),
                )
            })
            .collect()
    }

    /// Wick, a character of the owner's without a bot, with a body in the
    /// world; its id.
    fn wick(&self) -> u64 {
        let made = self
            .a
            .npcs
            .create(
                &identity(OWNER),
                &user_id_of(&identity(OWNER)),
                &json!({ "name": "Wick", "world_id": WORLD, "personality_id": "drone" }),
                2,
            )
            .unwrap();
        let wick = npcs::npc_id_of_wire(made["npc_id"].as_str().unwrap()).unwrap();
        self.hosted.with(|w| {
            w.enter("wick", "Wick", Where::new("vault-casting", "green-room"))
                .unwrap()
        });
        self.rt.bodies.bind(wick, WORLD, "wick").unwrap();
        wick
    }

    /// The reconcile, at once.
    async fn reconcile_now(&self) {
        self.a.bots.forget_reconciled(WORLD);
        self.a.bots.tick(&self.a).await;
    }

    /// What `thread` carries, as `(who, text, from_discord)`, each by the
    /// name they are shown by.
    fn said_on(&self, thread: &str) -> Vec<(String, String, bool)> {
        self.hosted.sim(|s| {
            s.threads.get(thread).map_or_else(Vec::new, |t| {
                t.messages
                    .iter()
                    .map(|m| {
                        let by = t.member(&m.from).map_or(m.from.clone(), |w| w.name.clone());
                        (by, m.text.clone(), m.origin.is_some())
                    })
                    .collect()
            })
        })
    }

    /// Online, with `#the-channel` made and its webhook.
    async fn mirroring(&self) {
        self.serve_world();
        self.online().await;
        self.until("the channel mirrored", |d| {
            d.hosted.mirror(|m| m.hook(MADE).is_some())
        })
        .await;
    }
}

/// **The listener lays the server out, makes `#home` under Home when the
/// server has none, and a webhook on it**, records the layout and the channel
/// with its cursor at the thread's end — what the world said before is not
/// posted — and keeps the webhook's token only sealed among the world's
/// records.
#[tokio::test]
async fn the_listener_makes_the_channel_and_its_webhook() {
    let d = daemon(vec![Script::Serve]).await;
    d.serve_world();
    d.on_channel("Wick", "said before the server was set");
    d.online().await;
    d.until("the channel mirrored", |d| {
        d.hosted.mirror(|m| m.hook(MADE).is_some())
    })
    .await;
    d.until("the server's channels read", |d| {
        d.hosted.mirror(|m| m.by_channel(GENERAL)).is_some()
    })
    .await;

    let token = |path: &str, body: Value| as_bot_of(path, body);
    let calls: Vec<Seen> = d
        .discord
        .seen()
        .into_iter()
        .filter(|s| !s.path.contains("/messages"))
        .collect();
    let category = |name: &str| {
        token(
            "POST /guilds/600/channels",
            json!({ "name": name, "type": 4 }),
        )
    };
    assert_eq!(
        calls[..8],
        [
            token("GET /guilds/600/channels", Value::Null),
            category(CHARACTERS),
            category(HOME),
            category(MISSIONS),
            token("GET /guilds/600/channels", Value::Null),
            token(
                "POST /guilds/600/channels",
                json!({ "name": CHANNEL_NAME, "type": 0, "parent_id": HOME_MADE.to_string() })
            ),
            token(
                &format!("POST /channels/{MADE}/webhooks"),
                json!({ "name": "Life" })
            ),
            token("GET /guilds/600/channels", Value::Null),
        ]
    );
    assert_eq!(
        d.hosted
            .mirror(|m| m.layout())
            .map(|l| (l.characters, l.home, l.missions)),
        Some((CHARACTERS_MADE, HOME_MADE, MISSIONS_MADE))
    );
    let thread = d.the_channel();
    let mirrored = d.hosted.mirror(|m| m.thread(&thread)).expect("recorded");
    assert_eq!(
        (
            mirrored.channel_id,
            mirrored.kind,
            mirrored.mirrored_through
        ),
        (MADE, Kind::Channel, 1)
    );
    d.settle().await;
    assert_eq!(d.hooked(), [], "what was said before the server was posted");

    d.rt.beat(&d.hosted);
    let records = world_store::read(&d.a.npcs.substrate(), WORLD);
    assert_eq!(
        records.get("discord/guild"),
        Some(&json!({ "guild_id": GUILD, "name": "Life", "listener": d.zen }))
    );
    assert_eq!(
        records.get(&format!("discord/thread/{thread}")),
        Some(&json!({
            "channel_id": MADE,
            "kind": "channel",
            "mirrored_through": 1,
            "last_seen_discord": mirrored.last_seen_discord,
        }))
    );
    let hook = &records[&format!("discord/webhook/{MADE}")];
    assert_eq!(hook["webhook_id"], json!(MADE + HOOK_OFFSET));
    let sealed = hook["token"].as_str().unwrap();
    assert_ne!(sealed, HOOK_TOKEN, "the webhook's token was kept open");
    assert_eq!(
        d.a.discord_tokens.open_for(&hook_name(MADE), sealed),
        Ok(HOOK_TOKEN.to_string())
    );
}

/// **The layout places what it keeps and deletes the rest, once**: a
/// character's channel the server had is found by name and moved under
/// Characters, `#alerts` is made under Home, `#general` is kept, and every
/// other text channel is deleted. A channel a person makes afterwards stays.
#[tokio::test]
async fn the_layout_deletes_what_it_has_no_place_for_once() {
    const BACKSTAGE: u64 = 620;
    const ZEN_CHANNEL: u64 = 630;
    const LATER: u64 = 640;
    let d = daemon(vec![Script::Serve]).await;
    d.serve_world();
    d.discord.channels(&[
        (GENERAL, 0, "general"),
        (BACKSTAGE, 0, "backstage"),
        (ZEN_CHANNEL, 0, "zen"),
    ]);
    d.online().await;
    d.until("swept", |d| {
        d.hosted.mirror(|m| m.layout()).is_some_and(|l| l.swept)
    })
    .await;
    let deleted = |d: &Daemon| -> Vec<String> {
        d.discord
            .seen()
            .into_iter()
            .filter(|s| s.method == "DELETE" && !s.path.contains("/permissions/"))
            .map(|s| s.path)
            .collect()
    };
    assert_eq!(deleted(&d), [format!("/channels/{BACKSTAGE}")]);
    assert_eq!(
        d.hosted.mirror(|m| m.own(d.zen)).map(|o| o.channel_id),
        Some(ZEN_CHANNEL),
        "#zen was not found by name"
    );
    let moved = d.discord.seen().into_iter().any(|s| {
        s.method == "PATCH"
            && s.path == format!("/channels/{ZEN_CHANNEL}")
            && s.body["parent_id"] == json!(CHARACTERS_MADE.to_string())
    });
    assert!(moved, "#zen was not moved under Characters");
    let alerts = d.discord.seen().into_iter().any(|s| {
        s.method == "POST"
            && s.path == "/guilds/600/channels"
            && s.body["name"] == "alerts"
            && s.body["parent_id"] == json!(HOME_MADE.to_string())
    });
    assert!(alerts, "#alerts was not made under Home");

    d.discord.made_by_hand(LATER, "later", None);
    d.reconcile_now().await;
    d.settle().await;
    assert_eq!(
        deleted(&d),
        [format!("/channels/{BACKSTAGE}")],
        "the sweep ran again"
    );
}

/// **A channel the server already has is used, not made again.**
#[tokio::test]
async fn a_channel_the_server_has_is_found_not_made() {
    let d = daemon(vec![Script::Serve]).await;
    d.serve_world();
    d.discord
        .channels(&[(GENERAL, 0, "general"), (650, 0, CHANNEL_NAME)]);
    d.online().await;
    d.until("the channel mirrored", |d| {
        d.hosted.mirror(|m| m.hook(650).is_some())
    })
    .await;
    assert!(
        !d.discord.seen().iter().any(|s| s.method == "POST"
            && s.path == "/guilds/600/channels"
            && s.body["name"] == CHANNEL_NAME),
        "a channel was made beside the one the server has"
    );
}

/// **What the world says is posted by its speaker**: a character without a
/// bot in the server, and Zen before its bot is in it, through the webhook
/// under their own names; Zen, once its bot is in the server, as its bot —
/// each once, in order.
#[tokio::test]
async fn the_world_is_posted_by_its_speakers() {
    let d = daemon(vec![Script::Serve]).await;
    d.mirroring().await;

    d.on_channel("Wick", "the hatchery is warm");
    d.on_channel("Zen", "good");
    d.until("both posted", |d| d.hooked().len() == 2).await;
    assert_eq!(
        d.hooked(),
        [
            ("Wick".to_string(), "the hatchery is warm".to_string()),
            ("Zen".to_string(), "good".to_string()),
        ]
    );

    // Zen's bot learns of the server, which records it there.
    d.gateway.event(
        "GUILD_CREATE",
        json!({ "id": GUILD.to_string(), "name": "Life", "channels": [
            { "id": MADE.to_string(), "type": 0, "name": CHANNEL_NAME },
        ]}),
    );
    d.until("the server recorded", |d| {
        d.hosted.servers(|s| s.server(d.zen, GUILD)).is_some()
    })
    .await;
    assert_eq!(
        d.hosted.servers(|s| s.channels_in(d.zen, GUILD)),
        [],
        "the world's server became a thread of Zen's own"
    );
    d.on_channel("Zen", "I am watching");
    d.until("posted as the bot", |d| {
        d.posts()
            .iter()
            .any(|(path, _)| path == &format!("/channels/{MADE}/messages"))
    })
    .await;
    d.settle().await;
    assert_eq!(
        d.posts(),
        [(
            format!("/channels/{MADE}/messages"),
            "I am watching".to_string()
        )]
    );
    assert_eq!(d.hooked().len(), 2, "something was posted twice");
    let thread = d.the_channel();
    assert_eq!(
        d.hosted
            .mirror(|m| m.thread(&thread))
            .map(|m| m.mirrored_through),
        Some(3)
    );
}

/// **A Creator's post on Discord is heard on the world's channel as them,
/// and not posted back**; an unlinked author's, a linked author's without
/// the role, a webhook's and another bot's are dropped, and none of them
/// is read twice.
#[tokio::test]
async fn a_creators_post_is_heard_and_the_rest_are_dropped() {
    let d = daemon(vec![Script::Serve]).await;
    d.link(CREATOR, ADA).await;
    d.link(OWNER, WREN).await;
    d.mirroring().await;

    let first = later();
    d.gateway
        .dispatch(posted_in_world(first, ADA, "the moon is quiet tonight"));
    d.gateway
        .dispatch(posted_in_world(first + 1, KIT, "let me in"));
    d.gateway
        .dispatch(posted_in_world(first + 2, WREN, "and me"));
    let mut hook = posted_in_world(first + 3, MADE + HOOK_OFFSET, "an echo");
    hook["webhook_id"] = json!((MADE + HOOK_OFFSET).to_string());
    d.gateway.dispatch(hook);
    let mut other = posted_in_world(first + 4, 5, "beep");
    other["author"]["bot"] = json!(true);
    d.gateway.dispatch(other);
    d.gateway
        .dispatch(posted_in_world(first, ADA, "the moon is quiet tonight"));

    let ada = {
        let accounts = d.a.accounts.read().await;
        let id = accounts.identity(&key_of(&identity(CREATOR))).unwrap();
        speaking_as(&id, &public_id(&key_of(&identity(CREATOR))), &d.a.roles)
    };
    d.until("the Creator heard", |d| {
        d.channel_said().iter().any(|(from, _, _)| *from == ada)
    })
    .await;
    d.settle().await;
    assert_eq!(
        d.channel_said(),
        [(ada, "the moon is quiet tonight".to_string(), true)]
    );
    assert_eq!(d.hooked(), [], "a post from Discord was posted back");
    let thread = d.the_channel();
    assert_eq!(
        d.hosted
            .mirror(|m| m.thread(&thread))
            .map(|m| m.last_seen_discord),
        Some(first + 2),
        "the cursor stopped short of what was judged"
    );
    let outcomes: Vec<String> =
        d.a.bots
            .trace()
            .notes(d.zen)
            .into_iter()
            .filter(|n| n.kind == "mirror" && n.direction == Direction::In)
            .map(|n| n.outcome)
            .collect();
    for outcome in [
        "applied",
        "unlinked_dropped",
        "not_creator_dropped",
        "bot_or_webhook_dropped",
        "duplicate",
    ] {
        assert!(
            outcomes.iter().any(|o| o == outcome),
            "{outcome}: {outcomes:?}"
        );
    }
}

/// **Every other bot drops the world's server**: a message there on a shard
/// that is not the listener's is heard by nobody, and stands no thread of
/// the character's own.
#[tokio::test]
async fn a_bot_that_is_not_the_listener_drops_the_worlds_server() {
    let d = daemon(vec![Script::Serve]).await;
    d.link(CREATOR, ADA).await;
    d.serve_world();
    d.hosted.with_mirror(|m| {
        m.set_guild(Some(Guild {
            guild_id: GUILD,
            name: "Life".into(),
            listener: d.zen + 1,
        }))
    });
    d.online().await;
    d.gateway.dispatch(posted_in_world(later(), ADA, "anyone?"));
    d.settle().await;
    assert_eq!(
        d.channel_said(),
        [],
        "a bot that is not the listener heard the world's server"
    );
    assert!(d.hosted.mirror(|m| m.threads().is_empty()));
    assert_eq!(d.hosted.servers(|s| s.channels_of(d.zen)), []);
}

/// The members-only channel a mission's group gets: the first the fake makes
/// after `#home`, the reconcile opening groups before characters' channels.
const GROUP: u64 = MADE + 1;

/// A message in channel or thread `channel` of the world's server.
fn posted_in(channel: u64, id: u64, author: u64, content: &str) -> Value {
    let mut m = posted_in_world(id, author, content);
    m["channel_id"] = json!(channel.to_string());
    m
}

/// **A posted mission's group is a channel only its members see**, under
/// Missions: `@everyone` denied it, the listener let in to mirror it, and
/// each member on Discord — a linked person — let see, read and write; its
/// carrier, a character without a bot, is posted by the webhook. A member's
/// post on Discord is heard on the group's thread, and anyone else's is
/// dropped. A member who leaves is taken out, and the group of a mission
/// called off is archived — read-only, and posted to no more. A group a
/// character opened for itself is not mirrored.
#[tokio::test]
async fn a_missions_group_is_a_channel_only_its_members_see() {
    use crate::discord::world::members::{HISTORY, LISTENER, MEMBER, SEND, VIEW};
    use crate::engine::mission::{Mission, Origin as Lodged, Todo};

    let d = daemon(vec![Script::Serve]).await;
    d.link(OWNER, WREN).await;
    d.link(CREATOR, ADA).await;
    d.wick();
    let wren = d.wren();
    let zen = Who::new("zen", "Zen");
    let name_of = |body: &str| match body {
        "wick" => "Wick".to_string(),
        other => other.to_string(),
    };
    let own = d.hosted.with_sim(|s| {
        s.threads
            .open_group("Just us", &[zen.clone(), Who::new("wick", "Wick")])
    });
    let sweep = d.hosted.with_sim(|s| {
        let brief = Mission::new(
            "Sweep the eastern ward.",
            vec![Todo::new("walk it end to end")],
            Lodged::Lodged {
                by: wren.id.clone(),
            },
        );
        s.missions.post(brief, Some("wick"));
        let taken = s.missions.take_lodged("wick").unwrap();
        s.missions.assign("wick", taken);
        s.keep_mission_threads(&[zen.clone(), wren.clone()], name_of);
        s.missions.posted_open()[0].thread.clone().unwrap()
    });
    d.mirroring().await;
    d.until("the group opened", |d| {
        d.hosted.mirror(|m| m.thread(&sweep)).is_some()
    })
    .await;
    assert!(
        d.hosted.mirror(|m| m.thread(&own)).is_none(),
        "a character's own group was mirrored"
    );

    let made = d
        .discord
        .seen()
        .into_iter()
        .find(|s| {
            s.method == "POST"
                && s.path == "/guilds/600/channels"
                && s.body["name"] == "1-sweep-the-eastern-ward"
        })
        .expect("the group's channel was made");
    assert_eq!(made.body["type"], json!(0));
    assert_eq!(made.body["parent_id"], json!(MISSIONS_MADE.to_string()));
    assert_eq!(
        d.discord.overwrites_of(GROUP),
        [
            (WREN, 1, MEMBER, 0),
            (BOT_USER, 1, LISTENER, 0),
            (GUILD, 0, 0, VIEW),
        ]
    );
    let mirrored = d.hosted.mirror(|m| m.thread(&sweep)).unwrap();
    assert_eq!((mirrored.channel_id, mirrored.kind), (GROUP, Kind::Group));

    d.hosted.with_sim(|s| {
        s.threads
            .send_on(&sweep, "wick", Said::words("the east is clear"))
            .unwrap()
    });
    d.until("posted", |d| {
        d.hooked()
            .contains(&("Wick".to_string(), "the east is clear".to_string()))
    })
    .await;

    let first = later();
    d.gateway
        .dispatch(posted_in(GROUP, first, WREN, "then we move at dawn"));
    d.gateway
        .dispatch(posted_in(GROUP, first + 1, ADA, "I am not on this"));
    d.until("the member heard", |d| d.said_on(&sweep).len() == 2)
        .await;
    d.settle().await;
    assert_eq!(
        d.said_on(&sweep),
        [
            ("Wick".to_string(), "the east is clear".to_string(), false),
            (WREN_S.to_string(), "then we move at dawn".to_string(), true),
        ]
    );

    // Wren is no longer among those every mission's group stands with:
    // taken out of the channel.
    d.hosted
        .with_sim(|s| s.keep_mission_threads(slice::from_ref(&zen), name_of));
    d.reconcile_now().await;
    assert_eq!(
        d.discord.overwrites_of(GROUP),
        [(BOT_USER, 1, LISTENER, 0), (GUILD, 0, 0, VIEW)]
    );

    // Wren is let back in, and then the mission is called off: archived,
    // read-only.
    d.hosted
        .with_sim(|s| s.keep_mission_threads(&[zen.clone(), wren.clone()], name_of));
    d.reconcile_now().await;
    assert!(d
        .discord
        .overwrites_of(GROUP)
        .contains(&(WREN, 1, MEMBER, 0)));
    d.hosted.with_sim(|s| {
        s.missions.cancel("wick");
        s.keep_mission_threads(&[zen.clone(), wren.clone()], name_of);
    });
    d.reconcile_now().await;
    assert!(d.hosted.mirror(|m| m.thread(&sweep)).unwrap().archived);
    assert!(d
        .discord
        .overwrites_of(GROUP)
        .contains(&(WREN, 1, VIEW | HISTORY, SEND)));
}

/// **A character without a bot has a channel of its own that anyone may
/// talk to it in**: `#wick`, made under Characters with everyone let see,
/// read and write in it. A person's DM with it is posted there — the character's lines
/// through the channel's webhook, naming whom they answer — and a post
/// there is a message to the character from whoever wrote it: on their DM
/// with it, opened by the post when they had none.
#[tokio::test]
async fn a_character_without_a_bot_is_talked_to_in_its_own_channel() {
    use crate::discord::world::members::{LISTENER, MEMBER};

    let d = daemon(vec![Script::Serve]).await;
    d.link(OWNER, WREN).await;
    d.link(CREATOR, ADA).await;
    let wick = d.wick();
    let wren = d.wren();
    let dm = d.hosted.with_sim(|s| {
        let id = s.threads.reach(&wren, &Who::new("wick", "Wick"));
        s.threads
            .send_on(&id, &wren.id, Said::words("said before the server"))
            .unwrap();
        id
    });
    d.mirroring().await;
    d.until("the DM in Wick's channel", |d| {
        d.hosted.mirror(|m| m.thread(&dm)).is_some()
    })
    .await;

    let own = d.hosted.mirror(|m| m.own(wick)).expect("#wick recorded");
    let made: Vec<Value> = d
        .discord
        .seen()
        .into_iter()
        .filter(|s| s.method == "POST" && s.path == format!("/guilds/{GUILD}/channels"))
        .map(|s| s.body)
        .collect();
    assert!(
        made.iter()
            .any(|b| b["name"] == "wick" && b["parent_id"] == json!(CHARACTERS_MADE.to_string())),
        "#wick was not made under Characters: {made:?}"
    );
    let overwrites = d.discord.overwrites_of(own.channel_id);
    assert!(
        overwrites.contains(&(BOT_USER, 1, LISTENER, 0)),
        "{overwrites:?}"
    );
    assert!(
        overwrites.contains(&(GUILD, 0, MEMBER, 0)),
        "{overwrites:?}"
    );
    let mirrored = d.hosted.mirror(|m| m.thread(&dm)).unwrap();
    assert_eq!(
        (
            mirrored.kind,
            mirrored.channel_id,
            mirrored.mirrored_through
        ),
        (Kind::Dm, own.channel_id, 1)
    );

    d.hosted.with_sim(|s| {
        s.threads
            .send_on(&dm, "wick", Said::words("hello, Wren"))
            .unwrap()
    });
    let hook_path = format!(
        "/webhooks/{}/{HOOK_TOKEN}?wait=true",
        own.channel_id + HOOK_OFFSET
    );
    d.until("posted in Wick's channel", |d| {
        d.discord.seen().iter().any(|s| s.path == hook_path)
    })
    .await;
    assert_eq!(
        d.hooked(),
        [("Wick".to_string(), format!("<@{WREN}> hello, Wren"))],
        "what was said before the server was posted"
    );

    d.gateway.dispatch(posted_in(
        own.channel_id,
        later(),
        WREN,
        "how are the hatchlings?",
    ));
    d.until("Wren heard", |d| d.said_on(&dm).len() == 3).await;
    assert_eq!(
        d.said_on(&dm).last(),
        Some(&(
            WREN_S.to_string(),
            "how are the hatchlings?".to_string(),
            true
        ))
    );

    // Somebody with no DM with Wick talks to it there: theirs is opened.
    let ada = public_id(&key_of(&identity(CREATOR)));
    d.gateway
        .dispatch(posted_in(own.channel_id, later() + 1, ADA, "Wick, report."));
    let theirs = direct_id(&ada, "wick");
    d.until("Ada heard", |d| d.said_on(&theirs).len() == 1)
        .await;
    assert_eq!(d.said_on(&theirs)[0].1, "Wick, report.");
}

/// **Two characters' DM stays in the world**: private to them, it opens
/// nothing in the server and nothing said on it is posted there.
#[tokio::test]
async fn two_characters_dm_stays_in_the_world() {
    let d = daemon(vec![Script::Serve]).await;
    d.link(OWNER, WREN).await;
    d.wick();
    let dm = d.hosted.with_sim(|s| {
        s.threads
            .reach(&Who::new("zen", "Zen"), &Who::new("wick", "Wick"))
    });
    d.mirroring().await;
    d.hosted.with_sim(|s| {
        s.threads
            .send_on(&dm, "zen", Said::words("report at dusk"))
            .unwrap()
    });
    d.reconcile_now().await;
    d.settle().await;
    assert!(d.hosted.mirror(|m| m.thread(&dm)).is_none());
    assert_eq!(d.hooked(), [], "two characters' DM was posted");
}

/// The channels people made in the world's server: one there before the
/// mirror, and one made while it runs.
const RESEARCH: u64 = 7400;

/// **A channel a person made is a channel of the world**: the one the server
/// had and the one Discord says was made, each a room named for it with the
/// cast on it and the channel's description; a character's line on it posted
/// there, and a linked person's heard on it — brought on, and said to the
/// character it names. A channel's description changed is its room's.
#[tokio::test]
async fn a_channel_a_person_made_is_a_channel_of_the_world() {
    let d = daemon(vec![Script::Serve]).await;
    d.link(OWNER, WREN).await;
    d.mirroring().await;
    d.until("#general a room", |d| {
        d.hosted.mirror(|m| m.by_channel(GENERAL)).is_some()
    })
    .await;
    let (general, mirrored) = d.hosted.mirror(|m| m.by_channel(GENERAL)).unwrap();
    assert_eq!(mirrored.kind, Kind::Room);
    assert_eq!(
        d.hosted
            .sim(|s| s.threads.get(&general).map(|t| t.name.clone())),
        Some("#general".to_string())
    );

    d.discord
        .made_by_hand(RESEARCH, "research", Some("Findings and open questions"));
    d.gateway.event(
        "CHANNEL_CREATE",
        json!({ "id": RESEARCH.to_string(), "type": 0, "name": "research",
                "topic": "Findings and open questions", "guild_id": GUILD.to_string() }),
    );
    d.until("#research a room", |d| {
        d.hosted.mirror(|m| m.by_channel(RESEARCH)).is_some()
    })
    .await;
    let (research, _) = d.hosted.mirror(|m| m.by_channel(RESEARCH)).unwrap();
    let (name, topic, members) = d.hosted.sim(|s| {
        let t = s.threads.get(&research).unwrap();
        let members: Vec<String> = t.members.iter().map(|m| m.name.clone()).collect();
        (t.name.clone(), t.topic.clone(), members)
    });
    assert_eq!(name, "#research");
    assert_eq!(topic.as_deref(), Some("Findings and open questions"));
    assert_eq!(members, ["Zen", "Wick"]);

    d.hosted.with_sim(|s| {
        s.threads
            .send_on(&research, "wick", Said::words("the seam runs east"))
            .unwrap()
    });
    d.until("posted in #research", |d| {
        d.discord.seen().iter().any(|s| {
            s.path
                .starts_with(&format!("/webhooks/{}/", RESEARCH + HOOK_OFFSET))
        })
    })
    .await;

    d.gateway.dispatch(posted_in(
        RESEARCH,
        later(),
        WREN,
        "Zen, what did the survey find?",
    ));
    d.until("the person heard", |d| d.said_on(&research).len() == 2)
        .await;
    let (heard, on) = d.hosted.sim(|s| {
        let t = s.threads.get(&research).unwrap();
        let m = t.messages.last().unwrap();
        (
            (m.from.clone(), m.to.clone(), m.origin.is_some()),
            t.has(&d.wren().id),
        )
    });
    assert_eq!(heard, (d.wren().id, Some("zen".to_string()), true));
    assert!(on, "the person was not brought onto the room");

    d.discord
        .channels(&[(GENERAL, 0, "general"), (MADE, 0, CHANNEL_NAME)]);
    d.discord
        .made_by_hand(RESEARCH, "research", Some("Only what is confirmed"));
    d.gateway.event(
        "CHANNEL_UPDATE",
        json!({ "id": RESEARCH.to_string(), "type": 0, "name": "research",
                "topic": "Only what is confirmed", "guild_id": GUILD.to_string() }),
    );
    d.until("described again", |d| {
        d.hosted
            .sim(|s| s.threads.get(&research).and_then(|t| t.topic.clone()))
            == Some("Only what is confirmed".to_string())
    })
    .await;
}

/// **The cursors go with the world** (§5.4): the member that held it wrote
/// them with the world's records, and the member that takes it next — the
/// records applied, its own listener online — posts on from where they
/// stopped, and what the first posted is not posted again.
#[tokio::test]
async fn the_cursors_carry_over_to_the_next_holder() {
    let first = daemon(vec![Script::Serve]).await;
    first.mirroring().await;
    first.on_channel("Wick", "posted by the first holder");
    first.until("posted", |d| d.hooked().len() == 1).await;
    first.rt.beat(&first.hosted);
    let records = world_store::read(&first.a.npcs.substrate(), WORLD);
    first.a.bots.close_all(&first.a).await;
    let thread = first.the_channel();
    let through = first
        .hosted
        .mirror(|m| m.thread(&thread))
        .unwrap()
        .mirrored_through;

    let next = daemon(vec![Script::Serve]).await;
    crate::world_state::apply(&next.hosted, &records);
    assert_eq!(
        next.hosted
            .mirror(|m| m.thread(&thread))
            .map(|m| m.mirrored_through),
        Some(through),
        "the cursor did not come with the records"
    );
    // The listener is the next member's own character there.
    next.hosted.with_mirror(|m| {
        let mut g = m.guild().cloned().unwrap();
        g.listener = next.zen;
        m.set_guild(Some(g));
    });
    next.online().await;
    next.on_channel("Wick", "posted by the next");
    next.until("posted on", |d| !d.hooked().is_empty()).await;
    next.settle().await;
    assert_eq!(
        next.hooked(),
        [("Wick".to_string(), "posted by the next".to_string())],
        "the next holder posted what the first had"
    );
}

/// **A bot shows typing while a person's DM waits on it**, and stops once
/// the character answers.
#[tokio::test]
async fn a_bot_shows_typing_while_a_dm_waits_on_it() {
    let d = daemon(vec![Script::Serve]).await;
    d.link(OWNER, WREN).await;
    d.online().await;
    let typing = |d: &Daemon| {
        d.discord
            .seen()
            .iter()
            .filter(|s| s.method == "POST" && s.path == format!("/channels/{CHANNEL}/typing"))
            .count()
    };
    d.gateway.dispatch(dm(later(), WREN, "are you there?"));
    d.until("typing", |d| typing(d) == 1).await;
    d.settle().await;
    assert_eq!(typing(&d), 1, "typing was asked again inside eight seconds");

    d.zen_says("I am here");
    d.until("answered", |d| {
        d.posts().iter().any(|(_, text)| text == "I am here")
    })
    .await;
    d.settle().await;
    assert_eq!(typing(&d), 1, "typing went on after the answer");
}

/// **A refusal holds the mirror instead of asking again each beat**: a
/// listener the server will not let read its channels is answered `403`
/// once, and nothing more is asked of Discord for the world on the beats
/// after — every `403` and `429` counts against the host's invalid-request
/// limit.
#[tokio::test]
async fn a_refusal_holds_the_mirror_instead_of_asking_every_beat() {
    let d = daemon(vec![Script::Serve]).await;
    d.online().await;
    d.discord.reply(
        403,
        json!({ "message": "Missing Permissions", "code": 50013 }),
    );
    d.serve_world();
    d.settle().await;
    d.settle().await;
    let asked = d
        .discord
        .seen()
        .iter()
        .filter(|s| s.path == "/guilds/600/channels")
        .count();
    assert_eq!(asked, 1, "the refused call was asked again");
    assert!(d.a.bots.mirror_held(WORLD));
}

/// `method` on `/v1/world/<WORLD>/discord` as `sub`, through the engine's
/// routes and their role check; the status and the body.
async fn world_route(d: &Daemon, method: &str, sub: &str, body: Option<Value>) -> (u16, Value) {
    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use tower::ServiceExt;

    let app = crate::engine::api(d.a.roles.clone())
        .into_routes(d.a.clone())
        .router;
    let req = Request::builder()
        .method(method)
        .uri(format!("/v1/world/{WORLD}/discord"))
        .header("content-type", "application/json")
        .header("x-tokera-user", sub)
        .header("x-tokera-provider", "google")
        .header("x-tokera-email", format!("{sub}@example.com"))
        .header("x-tokera-name", "Ada")
        .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    let status = res.status().as_u16();
    let bytes = to_bytes(res.into_body(), 1 << 20).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// **A Creator sets the world's server, reads it and takes it away**, once
/// the listener is a character with a body in the world and a bot that is in
/// the server — whose name Discord's answer gives. Each check that fails is
/// said by name, and a person without the role is refused before any.
#[tokio::test]
async fn a_creator_sets_reads_and_takes_away_the_worlds_server() {
    let d = daemon(vec![Script::Serve]).await;
    let zen = npc_id_wire(d.zen);
    let set =
        |listener: &str, guild: &str| Some(json!({ "guild_id": guild, "listener": listener }));

    // Zen can listen: a body here and a bot, in the servers its records hold.
    d.hosted.with_servers(|s| {
        s.put_server(
            d.zen,
            GUILD,
            crate::discord::server::record::Server {
                name: "Life".into(),
            },
        )
    });
    let listeners = json!([{
        "listener": zen, "name": "Zen", "bot": "Zen",
        "invite_url": crate::discord::invite::url("111"),
        "servers": [{ "guild_id": "600", "name": "Life" }],
    }]);
    assert_eq!(
        world_route(&d, "GET", CREATOR, None).await,
        (200, json!({ "guild": null, "listeners": listeners }))
    );
    let (status, _) = world_route(&d, "PUT", OWNER, set(&zen, "600")).await;
    assert_eq!(status, 403, "a user set the world's server");

    let nobody = npc_id_wire(d.zen ^ 1);
    let (status, v) = world_route(&d, "PUT", CREATOR, set(&nobody, "600")).await;
    assert_eq!(
        (status, v["error"].clone()),
        (400, json!("listener_not_in_world"))
    );
    let (status, v) = world_route(&d, "PUT", CREATOR, set(&zen, "six hundred")).await;
    assert_eq!(
        (status, v["error"].clone()),
        (400, json!("discord_guild_id_invalid"))
    );
    d.discord
        .reply(403, json!({ "message": "Missing Access", "code": 50001 }));
    let (status, v) = world_route(&d, "PUT", CREATOR, set(&zen, "600")).await;
    assert_eq!(
        (status, v["error"].clone()),
        (400, json!("listener_not_in_server"))
    );
    assert!(
        d.hosted.mirror(|m| m.guild().is_none()),
        "a refused server was set"
    );

    let guild = json!({ "guild": {
        "guild_id": "600", "name": crate::discord::fake::GUILD_NAME,
        "listener": zen,
    }});
    assert_eq!(
        world_route(&d, "PUT", CREATOR, set(&zen, " 600 ")).await,
        (200, guild.clone())
    );
    let mut read = guild.clone();
    read["listeners"] = listeners;
    assert_eq!(world_route(&d, "GET", CREATOR, None).await, (200, read));
    assert_eq!(
        d.hosted.mirror(|m| m.guild().cloned()),
        Some(Guild {
            guild_id: GUILD,
            name: crate::discord::fake::GUILD_NAME.into(),
            listener: d.zen,
        })
    );
    assert_eq!(
        world_route(&d, "DELETE", CREATOR, None).await,
        (200, json!({ "guild": null }))
    );
    assert!(d.hosted.mirror(|m| m.guild().is_none()));
}

/// A request as Zen's bot: `"<METHOD> <path>"` and its body.
fn as_bot_of(call: &str, body: Value) -> Seen {
    let (method, path) = call.split_once(' ').unwrap();
    Seen {
        method: method.into(),
        path: path.into(),
        authorization: format!("Bot {TOKEN}"),
        user_agent: concat!(
            "DiscordBot (https://tokera.com, ",
            env!("CARGO_PKG_VERSION"),
            ")"
        )
        .into(),
        body,
    }
}
