# npcd on Discord

**Discord is where people talk to the characters.** A person talks with the cast in the
world's server, and DMs a character there as they would a friend: a character its owner
has given a Discord bot of its own is DMed as that bot, and every character is
talked to in a channel of its own in the world's server, `#<name>`, open to anyone, where
one without a bot speaks through the persona webhook (§3.1, §3.6). The console and an assistant's `bot_message_send` remain ways in, but
the secondary ones.

**The substrate stays the record.** What is said is kept in the world, where the
characters hear it, answer it and remember it, and Discord mirrors it in both
directions: each posted mission's group is a Discord channel, each direct message
between a person and a character is posted in that character's own channel and, for a
character with a bot, is a Discord DM with it, and a person who writes on Discord is heard in
the world exactly as one who writes in the console. Background jobs keep the two in step through restarts, gaps and authority
moves. §1.1 says why Discord is not the record.

This document is the design. Code: `npcd/src/discord/` — parts one and two of §8: the
bot provisioning of §4.3 (`seal`, `store`, `client`, `profile`, `invite`, `routes`), the
bot runtime of §3.3 and §6 (`gateway/` — `protocol`, `guild`, `shard` — `state`, `online`,
`bots/`), linking (§3.2, `link/`), DMs both ways (§5, `dm/`), a bot in its servers'
channels (§3.4, `server/`), the posting both share (`post/`), and seeing what the bridge
did (§5.5, `trace/`, with `bot_discord_read` and `bot_thread_read` in `npcd/src/mcp/`),
and part three: the world's own server mirrored — its open channel, its missions' groups,
each character's own channel and the channels its people make there — with the layout (§3.6, `world/layout.rs`), the reconcile, the
carry-over of its cursors, and typing (§4.4, §5.3–5.4, `world/`, `discord/dm/typing.rs`); and
how a character knows its channels and chooses where to speak (§3.5,
`engine/channels.rs`). §8 records the order it was built in. It sits on npcd's
messaging (`npcd/src/sim/phone/`, `npcd/src/engine/runtime/messages.rs` `message_npc` /
`say_on_channel`, `npcd/src/engine/enact/messaging.rs` the `message` family of acts) and on the
world authority (`npcd/src/authority/`, `docs/replicated_substrate.md` §9).

---

## 1. What exists, and what it lacks

npcd already has three kinds of conversation, all held in one store, the world's
`Sim.threads` (`sim/phone/`):

| npcd | What it is | Who writes it |
|---|---|---|
| **The channel** (`CHANNEL = "the channel"`, `sim/phone/channel.rs`) | one per world, permanent; every enrolled person and character is a member | a person with the Creator role (`POST /v1/world/:wid/channel`), a character's `message` act to `"the channel"` |
| **A group** (`Kind::Group`: `named`, or more than two members) | opened by a character's `open_group`, or a DM that gained a third member by `invite` | characters' `message` / `invite` / `open_group` acts |
| **A DM** (`Kind::Direct`) | a person and a character, or two characters | `POST /v1/npc/:nid/message` (`bot_message_send`), a character's `message` act |

A message is delivered to a character by `deliver_messages` (`engine/environment.rs`)
as an `EventKind::Message` (or, for a conversation thread, `EventKind::Talk`; see
`docs/npc_conversations.md` §9), urgent for a DM; every write is a `WorldOp`
(`authority/ops.rs`) applied on the world's **authority** (`authority/perform.rs`), the
one member holding the world's lease, and reaches every other member as substrate
records.

What a mirror needs and the store did not have before §4 added it:

- **No message identity.** A message was `{from, intent, seen_by}`: no id, no time, no
  author account, and positions shifted as the window was trimmed. A mirror could not say
  "this one I have posted" or "this one came from Discord". A line now carries `seq`,
  `at_ms`, `origin` and `account` (`sim/phone/line.rs`), and `from` is a member id.
- **No hook when a message is created.** Every message passes through
  `Threads::send` (`sim/phone/mod.rs`) and nothing observes it; the bridge reads the
  threads on the bots' own beat (§5.1) rather than being told.
- **No external identity** on an account or a character: an account now holds
  `discord: Option<DiscordUser>` (`accounts/mod.rs`) and a bot is a record of its own (§4.3).
- **No outbound HTTP** in npcd: `npcd/Cargo.toml` now depends on `reqwest` 0.12 and
  `tokio-tungstenite` 0.24.

§4 adds the first three; the fourth is a dependency. All four are in the code.

### 1.1 Why Discord is not the record

Making Discord the store of the world's messages — reading them back from it rather
than mirroring them — was considered and set aside:

- **Characters could not message each other privately.** A Discord bot cannot open a
  DM with another bot, so every character-to-character DM would have to become a
  hidden channel.
- **The world would stop with Discord.** Characters hear messages as world events each
  500 ms beat (`deliver_messages`); an outage, a revoked token or the per-IP ban (§2)
  would leave every character deaf and mute, where today a world runs on even cut off
  from its cluster.
- **Character traffic is the heavy traffic.** The cast talks among itself far more
  than people talk to it; Discord's rate limits would throttle the world, not a mirror.
- **Not every character has an account.** A team holds 75 applications; Battle
  Cities' cast is larger.
- **It is the characters' memory.** What a character said is its substrate — what
  replication, replay and provenance over memory read. Kept on Discord it would sit
  behind another company's API and retention, and so would the family's conversations.

So people's way in is Discord, and the record is the world's.

---

## 2. Discord's constraints

From Discord's documentation (October 2026; `docs.discord.com/developers`). These are
statements about Discord, not about this repository, and cannot be checked from it; the
code assumes them (the intents in `discord/gateway/protocol.rs`, the 10,000-per-ten-minutes
window in `discord/limit.rs`):

- **A bot account is made by hand.** There is no API to create an application or its
  bot user; each is created in the Developer Portal. A **team holds at most 75
  applications**. A bot's own name and avatar can be set by API (`PATCH /users/@me`).
- **One gateway connection per bot token** for receiving messages; ordinary messages
  arrive only over the gateway (the interactions endpoint carries commands and
  components, never messages). **1,000 IDENTIFYs per token per day.**
- **Intents.** `GUILDS`, `GUILD_MESSAGES`, `DIRECT_MESSAGES`, and the privileged
  `MESSAGE_CONTENT` — toggled on in the portal for an application in fewer than 100
  servers, which every NPC bot here is. Without it a bot reads only its own messages,
  its DMs, and messages that mention it.
- **DMs need a shared server.** A bot can open a DM (`POST /users/@me/channels`), but
  only to a user it shares a server with (error 50278), and Discord asks that DMs start
  from the user.
- **Webhooks** post with a per-message `username` and `avatar_url`, into a channel or a
  thread; 15 per channel. They cannot DM and cannot read.
- **Rate limits.** 50 requests/s per bot; per-route buckets read from headers, never
  hard-coded; **10,000 invalid requests (401/403/429) per 10 minutes per IP**, shared by
  every token on that IP, past which Cloudflare bans the IP.
- **Messages** up to 2,000 characters; attachments up to 20 MiB; only the author edits.
- **Policy.** Self-bots (user tokens) are forbidden; every account here is a bot
  application carrying Discord's BOT badge. Impersonating people or organisations is
  forbidden; fictional characters labelled as bots are not. No unsolicited bulk DMs.

---

## 3. The shape

```
                 Discord                                   npcd (the world's authority)
  ┌──────────────────────────────────┐            ┌──────────────────────────────────────┐
  │ any server the person shares      │            │ discord::Bots (every bot of a cast     │
  │  DM: person ↔ Zen's bot           │──events───►│   in a world this member runs)         │
  │                                   │◄── post ───│  one gateway shard per bot, DMs        │
  ├──────────────────────────────────┤            ├──────────────────────────────────────┤
  │ Guild "Life" (the world's server) │            │ discord::Bridge (a world with a guild) │
  │  #home          ◄──────────────── │◄── post ───│  outbound: per-thread cursor, beat    │
  │  #<mission> (one per mission)     │            │  inbound:  listener events → WorldOp  │
  │  #<character> (one per character  │──events───►│  reconcile: channels, members, gaps   │
  │   of the world; open to anyone)   │            │                                        │
  └──────────────────────────────────┘             └──────────────────────────────────────┘
```

There are two parts, and the first stands without the second and is built first
(§8):

- **Bots** (§3.3). A character with its own bot is online on Discord whenever its world
  is running, and is DMed there, in any server the person and the bot share. This needs
  no server set up for the world.
- **The world's server** (§4.4). A world may also have a Discord server, set in the
  console. Then the world's conversations are mirrored into it: the channel, every
  posted mission's group, and every person's DM with each character (§3.6).

In a world with a server:

- **A world is a Discord server (guild)**, named by the world's `discord/guild` record
  (§4.4).
- **The channel** is `#home` in that guild (§3.6).
- **A posted mission's group** is a text channel of its own, created by the bridge, whose
  permission overwrites admit exactly the thread's members: each member character's bot
  and each member person's Discord account. A group a character opens for itself stays
  in the world (§3.6).
- **A person ↔ character DM** is a Discord DM between that person and that character's
  bot, when its owner has given it one — with or without a world server; in a world with
  a server it is also
  posted in the character's own channel in the world's server, `#<name>`, which everyone
  may read and write in and every person's DM with the character shares. The character
  speaks there as its bot, or through the persona webhook when it has none, each line it says to a person beginning with
  a mention of them (one that pings nobody), and a post there is a message to the
  character from whoever wrote it, on their DM with it (§3.1). In the world each
  person's DM stays their own: its thread, its conversation and its journal.
- **A character ↔ character DM** is private to the two characters and stays in the
  world: nothing of it is mirrored, to their owners or anyone.
- **A channel a person made in the server** — any text channel the bridge did not make
  itself — is a **room**: a standing channel of the world named `#<channel>`, the whole
  cast on it as the cast is on the world's channel, described as Discord describes the
  channel. The server's people set up a room for each thing the world talks about, and
  its description is what tells a character what the room is for (§3.5). A person who
  writes there is brought onto the room on their first message; a message that
  mentions, answers or names a character is said to it, and it is told urgently. A room
  is renamed and described again with its channel, and closed when the channel is
  deleted — kept, as a closed group is, and offered to nobody.

### 3.1 Who speaks on Discord

A real bot is **opt-in, per character**. Discord makes a bot only by hand (§2), so a
character has one when its owner made one in the Developer Portal and connected it in
the console (§4.3); nothing assumes that every character has one, and most need not.

- **A character with its own bot** posts everything — channel, groups, DMs — as that bot,
  under its own name and portrait. The character is a member of the server, appears in
  the member list, and is DMed like a person.
- **A character without a bot** is on Discord only in a world with a server (§4.4).
  There — not provisioned, or past the team's 75 — it speaks in
  channels, groups and its "DMs" through the guild's **persona webhook**, one per
  channel, with its name and portrait per message. A webhook cannot DM (§2), so the
  character is talked to in **a channel of its own**, `#<name>`, which the bridge makes
  open to everyone: anyone who wants to talk to it joins it there. Every person's DM
  with the character is posted in it — the character's lines as webhook posts, each led
  by a mention of the person it answers, the person's as their own — and a post there is
  a message to the character from its author.
- **A person writing on Discord** — the usual case — is already there; the bridge only
  carries the message into the world (§5.2).
- **A person writing through a secondary way in** — the console, or an assistant's
  `bot_message_send` — is mirrored into a group by the persona webhook under the
  person's own name, into a bot's DM by the character's bot as a quoted line
  (`> John (console): …`) — a bot cannot post as a person, and a webhook cannot DM — and
  into a character's own channel by the webhook under the person's name, as in a group.
- **Reading** a guild's channels is done by **one bot per world** — the world's
  *listener*, the character its `discord/guild` record names (§4.4), with
  `MESSAGE_CONTENT` on — so a message is received once, not once per bot in the channel.
  The listener hears the characters' own channels too, so a world with a server needs one
  provisioned bot at least. Every bot also hears the channels of the servers it is in
  (§3.4); in the world's server, the listener's shard takes the mirrored channels and
  every other bot drops them.

### 3.2 People

Because Discord is the way in, linking is the first thing a person does, and the
console's own message pages show a person's threads with the character but point them
to the character's bot to talk.

A person on Discord is a person in npcd only once **linked**: the account record
(`accounts/mod.rs`) holds a `discord` field, a `DiscordUser { id, username, linked_ms }`,
and a replicated index `discord/user/<discord user id>` → the account key, so an
arriving message finds its account without a scan.

**Linking**, on the person's **Profile** page (`web/content/npcd/pages/profile.js`), in a
Discord section:

1. "Link Discord" asks `POST /v1/me/discord/link`, which answers a **code**: twelve
   characters of Crockford's base32 (no I, L, O or U), shown as `ABCD-EFGH-JKMN` and taken
   back with or without the dashes, in either case — 2^60 codes, so a stranger DMing guesses
   at a bot finds none — valid for **ten minutes**, used **once**, one standing code per
   account (asking again replaces it). Codes are the custom object `discord/link/<code>` →
   `{ account, expires_ms }`, so any member's bot can redeem one. The page shows the
   code and the names of the bots it can be sent to — every connected bot of a character
   the person may message.
2. The person DMs the code to any of those bots. The bot that receives it checks the
   code is live, writes the account's `discord` field and the index, tombstones the
   code, and answers "Linked — you are <name> here."
3. The Profile page polls `GET /v1/me/discord` and shows "Linked as @<username>", with
   an Unlink (`DELETE /v1/me/discord`, clearing the field and the index).

A Discord account links to one tokera account; linking it again moves it, and the
previous account's field is cleared; an account that links a second Discord account
lets go of the first. A code is not a secret worth more than its ten minutes: it names
no account and grants only that link. A code-shaped message that is not a live code is
an ordinary message. The three routes are the caller's own, like the rest of `/v1/me`
(`Guest`, the bar of an account route).

**An unlinked author** is not heard in the world. Their first message to a bot is
answered once — "I don't know you yet. Open <console>/#/profile, choose Link Discord,
and send me the code.", `<console>` the console's public host (`npcd::tenant::HOST`,
`https://bot.tokera.com`) — and later ones are dropped without an answer, so a
stranger cannot make a bot talk on a loop. The bot keeps the set of authors it has told
in memory; a restart tells them once more.

A linked person is then the same author in both places: their Discord messages arrive
as `WorldOp::Message { from: <their speaking name> }`, the name `speaking_as`
(`engine/voices.rs`) gives their account, exactly as `post_message`
(`engine/messages.rs`) builds it — so a conversation started in the console goes
on in Discord, one thread. The person's identity is the one their account was made
for, read back from the account record (`Accounts::identity`), so the name and the
role are what their own requests would get. **Who may DM a character** is who may see
it: the `visible_to` check `owned_by` makes (`engine/character_state.rs`), at the `User`
bar `post_message` is registered at. A linked person DMing a character they may not
see is answered once, "I can't talk with you", and nothing enters the world. A channel
post from Discord still needs the Creator role.

### 3.3 Where a bot runs, and how it shows

**A bot is online where its character's world is run.** A character's body is in one
world; that world's authority (`authority::driver`) is the one member that may write
it. So the member holding a world's authority opens a gateway shard for every
provisioned bot of a character with a body in that world, and closes it when it loses
the authority (§5.4). Discord allows one gateway connection per token (§2), and this
is what keeps it at one: two members never hold one world.

- **No world, no bot.** A character with no body in a running world has no shard; its
  bot shows offline on Discord, and a DM to it waits on Discord until the world runs
  again, when the gap fetch (§5.3) picks it up.
- **A record change moves the shard.** The authority watches `discord/bot/<npc_id>`
  for the characters it runs: a new or changed token opens (or reopens) the shard, a
  tombstone closes it.
- **Presence.** An open shard sets the bot online, with an activity line naming the
  world ("in Life"). Discord shows it offline once the shard closes.

**The bot's state** is the replicated custom object `discord/state/<npc_id>`, written by
the member running the shard when it changes (not on every beat):
`{ state, since_ms, world, connected_ms, member }`, where `connected_ms` is the bot record's
(§4.3) — which token the state is of — `member` the cluster member that wrote it, the
one running the shard (`null` outside a cluster), and `state` is

- `online` — a shard is open and Discord answered `READY`;
- `needs_content_intent` — Discord closes the shard with `4014`: the application has
  not turned on the Message Content intent (§3.4). The shard keeps asking, and the
  state is in force as `online` is;
- `refused` — Discord refused the token (close code 4004, or 401), so the shard was
  stopped (§6) and the owner must connect a fresh token. No member opens a shard for a
  token its state says was refused, whichever member takes the world next; a token
  connected since (a newer `connected_ms`) is not refused.

No record, an `online` one older than its world's authority (its `since_ms` below the
highest epoch the world's records carry), or one of a token since replaced, is
**offline**: no member runs the bot, because its character is in no running world or
the world is moving. The member that stops a shard for any other reason than a refusal
tombstones the record. `GET /v1/npc/:nid/discord` (§4.3) answers it as `status`
(`online`, `offline`, `needs_content_intent` or `refused`), with the world's name as
`world` when online, and the Messages-tab panel shows it beside the bot's name: "online
in Life", "offline", "Turn on Message Content Intent under Bot in the Developer
Portal", "Discord refused the token — connect a new one".

### 3.4 A bot in a server's channels

**A character's bot hears and speaks in every text channel of every server it is in**,
whether or not that server is its world's (§4.4): a server is where its members invited
the bot to talk, so it talks there. Each such channel is a group on the character's
handset, and the character uses it as it uses any group.

- **A channel is a group thread** in the character's world, named `<server> #<channel>`
  (`zenworld #general`), with `named` and `permanent` set — permanent so a server of
  forty quiet channels cannot evict the character's own conversations under
  `KEEP_GROUPS`; the server count bounds it instead. Its members are the character and
  everyone who has written in it, each added (as `invite` adds, at the thread's end) on
  their first message. The thread is opened when the bot learns of the channel: every
  text channel (types 0 and 5) in a server's `GUILD_CREATE`, and each `CHANNEL_CREATE`.
  A `CHANNEL_UPDATE` or `GUILD_UPDATE` that renames either renames the thread; a
  `CHANNEL_DELETE` — or a `GUILD_CREATE` that no longer lists a recorded channel —
  closes it (`open = false`) and forgets its record. A closed thread stops being
  permanent, so it is kept as any thread is and goes once it is the quietest. A message
  in a channel with no record — a thread, a voice channel's chat — is not one the
  character talks in, and is dropped.
- **A message in it** wakes the character like any group message (`deliver_messages`).
  One **said to the character** — it mentions the bot, replies to one of the bot's posts,
  or names the character as a word ("Zen, are you there?") — is stored with
  `Message::to` set to the character, and is told it as urgently as a DM; the rest of a
  channel's talk stays at a group's ordinary salience, so a busy server does not preempt
  the character on every line. What reaches the character's mind is a **notice**, never
  the words: who wrote, on which thread, and how much waits unread in all — one per
  thread per moment. The words are read off the phone with `read`, whose choices name each
  conversation with something unread (and `messages` for all of them); reading is what
  marks them read and ends the unread reminder. Each notice is logged
  (`a message is noticed on the character's phone`, with thread, seq and urgency), and
  `bot_thread_read` marks a message said to the character `to <name>`. Its author is
  their speaking name (§3.2) when linked, and otherwise
  `<display name> (@<username>)` — the server's nickname, else the global name, else the
  username — which no character or account's name can be. Anyone the server lets write
  there is heard, linked or not; the server's members chose to invite the bot. Messages
  from any bot or webhook are dropped, so two bots cannot talk each other into a loop.
  A mention is written out by name: `<@id>` becomes `@<name>` from the message's
  `mentions`, the bot's own as `@<character>`.
- **The character answers** with its `reply` act on the thread, and the bots' beat
  posts it (§5.1). `reply.to` offers only the conversations where somebody else spoke
  last (`Choices::Awaiting`): a person on the channel is on a direct thread with the
  character too, under the same name, so `message` to the asker's name answered a
  channel's question in private. The message's line also says to answer it on the
  channel ("Answer it with `reply` on <server> #<channel>…"). A message on the thread from anyone else in the world — a character
  it invited — is posted as a quoted line, `> **Name:** …`, as a person's console line
  is in a DM. A post Discord refuses with 403 (the bot may not write there) closes the
  thread, so the character stops being offered it, and is not retried.
- **Joining and leaving are told to the character.** A `GUILD_CREATE` for a server the
  bot was not in — not one replayed at `READY` — tells it "Someone added you to the
  Discord server <name>. You can talk in its channels: <server> #a, #b, …"; a
  `GUILD_DELETE` without `unavailable` (removed, not an outage) tells it "You were
  removed from the Discord server <name>." and closes that server's threads. The
  servers a bot is in are kept on its record (`discord/server/<npc_id>/<guild_id>`, §4.2),
  so a bot that comes online compares `READY`'s list with them and tells its character
  of the servers it joined and left while it was offline. Told is
  `WorldOp::Notice { npc, text }`, delivered as an `EventKind::Description` that wakes.
  What "was not in" means is the record: **a `GUILD_CREATE` for a server with no
  `discord/server` record is a join** — one the bot was just added to, one it was added
  to while offline, and every server it is in the first time it comes online — and one
  with a record is a replay, or a server back from an outage, and is told nothing.
  `READY`'s list is what tells the leaves: a recorded server it does not name was left
  while the bot was offline. A leave forgets the server's record and keeps its
  channels', so a bot added back takes its threads up again, mirroring on from their
  end.

A channel's description (its Discord `topic`) is its thread's, as a room's is (§3.5):
read from `GUILD_CREATE` and each `CHANNEL_CREATE` and `CHANNEL_UPDATE`.

This needs the privileged **Message Content** intent (§2): a bot IDENTIFYs with
`GUILDS`, `GUILD_MESSAGES`, `DIRECT_MESSAGES` and `MESSAGE_CONTENT`. Discord closes a
shard whose application has not turned it on with `4014`; its state is then
`needs_content_intent`, the panel says "Turn on Message Content Intent under Bot in the
Developer Portal", and the shard tries again every ten minutes (144 IDENTIFYs a day,
well inside 1,000), so turning it on is all the owner does.

### 3.5 A character's channels, and where it speaks

**A character knows its channels the way it knows its journal: in its system prompt.**
Each channel it is on — the world's own channel, each room (§3), and each server
channel of its bot's (§3.4) — is one section of the `channels` collection, submitted to
its own conversation as `channels/<thread id>` and selected under `channels_intro`
("The channels you are on, and what each is for…"); `channels_none` shows for a
character on none. A section is one line, the channel's name as `message` takes it and
its description: `- #research: Findings and open questions`. The sections are
reconciled at the head of every turn (`Minds::prepare`, `engine/channels.rs`), so a
channel made, renamed or described again reseals its own line and nothing else, and one
the character is no longer on leaves the prompt. A character with no handset reads
none, as it can send on none. A schema that declares no `channels` collection carries
none.

**Two acts, and the grammar keeps them apart.**

- **`reply`** answers on the conversation it was asked on: its `to` offers only the
  conversations where somebody else spoke last (`Choices::Awaiting`, §3.4). Every
  message's line says to answer it there.
- **`message`** says first how it goes — `via` is `private`, to one person alone, or
  `channel`, to one of its channels or groups — and `to` is then chosen from that kind
  alone (`Choices::Ways`, brought by its value: `Choices::Private`,
  `Choices::Channels`). A way with nothing to send to is not offered, and a character
  with neither has no `message`. A person on a channel with the character is on a
  direct thread with it too, under the same name; said first, the way is the
  character's choice and the name can only be one of that kind, so the stencil guides
  it to a real conversation without a list in which the two collide.

### 3.6 The server's layout

**The server is laid out by the bridge, in three categories, and nothing else stands
in it but `#general`.** Each category is a Discord category channel (type 4) the
listener makes, found by name, and every channel the bridge keeps is placed under its
own (`parent_id`). The reconcile (§5.3) keeps the layout: it makes what is missing,
moves what is misplaced, and — once — deletes what the layout has no place for.

| Category | Channels | Who sees and writes | What a post there is |
|---|---|---|---|
| **Characters** | `#<name>`, one for **every** character of the world, bot or none | everyone in the server | a message to the character from its author, on their DM with it (§3.1) |
| **Home** | `#home`, `#alerts` | everyone in the server | `#home`: the house's conversation, a standing channel with the whole cast and every person on it. `#alerts`: the same, kept for what must not be missed — a machine down, the cluster unwell, a device that stopped answering, somebody home or gone |
| **Missions** | `#<mission>`, one for every mission posted on the order table and not yet finished | every person; the character carrying it, while it carries it; and every character that takes no orders (Zen) | a message on the mission's thread, which its carrier and Zen read as any group's |
| *(none)* | `#general` | everyone | a room (§3), as before |

- **A character's channel is its DMs, for a character with a bot too.** Every linked
  person's DM with the character is posted in it — a bot character posts there as its
  bot, the rest through the channel's webhook (§3.1). A line is posted to every channel
  a thread is mirrored into **but the one it came from** (`Origin::Discord.channel`): a
  person's DM to Zen's bot is posted in `#zen` under the person's name, and a line
  written in `#zen` is posted to the person's DM with the bot as a quoted line
  (`> John (#zen): …`). A thread is never posted back to the channel its line was
  written in, so nothing echoes.
- **`#home` is the world's own channel**, the one its whole cast and every enrolled
  person are on (§3), mirrored under Home in place of `#the-channel`. **`#alerts`** is
  made by the listener under Home and taken in by the rooms reconcile as a room (§3) —
  the whole cast on it, its description what it is for. A message on either that
  names, mentions or answers a character is said to it, urgently (§3.4); the rest is
  noticed. Zen asks the house for what only a person can give — a television's pairing
  code — on `#home`, and says on `#alerts` what its watch raises.
- **Only a mission's group is mirrored.** A group a character opens for itself stays
  in the world: the layout has no place for it.
- **A mission's channel follows its carrier.** A mission posted on the order table is
  given an id (`Mission::id`, from the table's own counter), and its thread,
  `mission:<id>`, is a group named for its brief. Its members are every person, every
  character that takes no orders, and the character that carries it now: lodged or
  pooled it has no carrier; taken, its carrier is let in; handed back or passed on, the
  last carrier is taken out and the next let in. Finished — reported, rejected or called
  off — the thread is closed and its channel archived (read-only, kept), as a closed
  group's is (§3). A line written there that mentions, answers or names nobody is said
  to the mission's carrier, so the one waiting on an answer there is woken by it.
- **A mission on an agenda has a channel too.** A character that takes no orders keeps
  its own missions on its agenda (`docs/zen_moon_mind.md` §17); each is numbered with
  the table's posts, its group named for its title, and its carrier the agenda's
  keeper. Zen onboarding a television is one: it asks the household for the code the
  screen shows on the mission's channel, and finishes when somebody answers there.
- **What the layout has no place for is deleted, once.** On the first reconcile after
  the layout, every text channel of the server that is not one of the layout's, not
  `#general`, and not a category the bridge made, is deleted (`DELETE /channels/{id}`),
  and the mirror forgets it. A room's thread is closed and kept in the world, so nothing
  said there is lost there; a character's own group stays open in the world, unmirrored.
  A channel a person makes afterwards is a room (§3), as before,
  and is never deleted. The layout's record (`discord/layout`) says it was done.

---

## 4. Changes to messaging

### 4.1 A message has an identity

A `Message` (`sim/phone/line.rs`) carries, besides the words:

```rust
pub struct Message {
    pub from: String,             // a member id: a body id or an account handle
    pub text: String,             // the words as said; what Discord posts
    pub intent: Option<String>,   // what the character meant, for diagnostics
    /// Per-thread, strictly increasing, never reused — survives trimming.
    pub seq: u64,
    /// When it was written, in real milliseconds.
    pub at_ms: u64,
    /// Where it came from, when not from the world: the Discord message it
    /// mirrors, so the bridge never posts it back.
    pub origin: Option<Origin>,
    pub to: Option<String>,
    pub requests: Option<String>,
    pub account: Option<String>,
}
```

Every message is said through `Threads::send` / `send_on` (`sim/phone/mod.rs`), which
stamps `at_ms`; `Thread::say` (`sim/phone/thread.rs`) gives it the thread's `seq`, and
the trimming in `Thread::say` does not change what a message is called. `Origin` is
`Discord { message: u64, channel: u64 }`, or `Voice { guild: u64, channel: u64 }` for a
line heard on a call (`docs/npcd_discord_voice.md`). A person's message reaches the thread as a
`WorldOp::Message` carrying its account and origin → `Runtime::message_npc` →
`Threads::send`; the console's carries no origin.

### 4.2 The bridge's own store

What maps npcd to Discord is the bridge's, not the sim's, in the world's records
(`world/<wid>/discord/...`, written by the authority, replicated like every world
record):

| Record | Holds |
|---|---|
| `discord/guild` | `{ guild_id, name, listener: <npc_id> }` — the world's server (§4.4), and its name as Discord last gave it |
| `discord/layout` | `{ characters, home, missions, swept }` — the server's three categories, and whether what the layout has no place for was deleted (§3.6) |
| `discord/thread/<thid>` | `{ channel_id, kind, mirrored_through: seq, last_seen_discord: message_id, archived? }` — a thread of the world mirrored into its server; `kind` is `channel` for `#home`, `group` for a posted mission's, `dm` for a person's DM with a character, posted in that character's own channel, or `room` for a channel a person made (§3); `archived` a group nobody remains on. A `dm`'s `last_seen_discord` is unused: its channel is its character's, read by the character's record |
| `discord/character/<npc_id>` | `{ channel_id, last_seen_discord }` — a character's own channel, `#<name>`, open to everyone, which every person's DM with it shares; forgotten when the server no longer has it, so the next reconcile makes it again |
| `discord/webhook/<channel_id>` | `{ webhook_id, token }` — a mirrored channel's persona webhook (§3.1), its token sealed for this record as a bot token is (§4.3) |
| `discord/dm/<npc_id>/<account>` | `{ channel_id, user_id, mirrored_through, last_seen_discord }` — a bot's DM with a linked person, keyed by the person's account key, not their display name |
| `discord/channel/<npc_id>/<channel_id>` | `{ guild_id, thread, mirrored_through, last_seen_discord }` — a server channel the bot is in, and its thread (§3.4) |
| `discord/server/<npc_id>/<guild_id>` | `{ name }` — a server the bot is in, so joins and leaves while it was offline are told (§3.4) |

The hosted world holds the bridge's records beside its sim, under their own lock
(`Hosted::dms`), and they go out and come in with the world's other records:
`records_of` writes them each beat, `apply` takes them in on a replica, a reload and a
takeover (`npcd/src/discord/dm/record.rs`).

A character's bot is not a world record: it belongs to the character, whichever world
it is in, and is kept beside it (§4.3). Nor are a person's link (§3.2) and a bot's
state (§3.3): those are custom objects outside any world, `discord/user/…`,
`discord/link/…` and `discord/state/…`.

### 4.3 Bot tokens

A character's bot is the replicated custom object **`discord/bot/<npc_id>`**
(`npcd/src/discord/store.rs`, the pattern of `accounts/mod.rs`), not a world record:

```json
{ "application_id": "<id>", "user_id": "<id>", "username": "<name>",
  "token": "<sealed>", "connected_ms": 1793000000000 }
```

The token is sealed with **ChaCha20-Poly1305** under a key the cluster derives
(`join.derive_key("npcd discord tokens")`, the pattern of `image_links.rs`; a daemon
with no cluster mints its own at start, so a token it sealed must be connected again
after a restart). A sealed token is `base64(nonce(12) ‖ ciphertext ‖ tag(16))`, a fresh
nonce per seal, with the record's key as associated data, so a sealed token copied onto
another character's record does not open (`npcd/src/discord/seal.rs`). Every member can
therefore take over a world and its bots. The token is never in the character record
(which `/v1/npcs/export` hands out whole), never in git, never logged, and never in any
route's answer, sealed or not.

Three routes, the owner's like every route on a character (`User`, then ownership; a
character that is somebody else's is the same 404 as one that does not exist):

| Route | Does |
|---|---|
| `GET /v1/npc/:nid/discord` | `{"connected": false}`, or `{"connected": true, application_id, user_id, username, connected_ms, invite_url, status}` — `status` the bot's state (§3.3), and `world`, the world's name, when it is `online` |
| `PUT /v1/npc/:nid/discord` `{"token"}` | checks the token (`GET /users/@me`, refusing a user's token; `GET /applications/@me`), names the bot as the character (2–32 characters, cut to fit) and pictures it with the portrait if there is one (`PATCH /users/@me`, sending only what differs — Discord allows few renames an hour), seals the token, writes the record, and answers as `GET` |
| `DELETE /v1/npc/:nid/discord` | writes the record's tombstone; `{"connected": false}`. The bot stays the owner's in the portal |

A token Discord refuses is `400 {"error": "discord_token_rejected"}` (a user's token,
`discord_not_a_bot`); a rate limit is `429 discord_rate_limited` with `retry_after` and a
`Retry-After` header; any other failure is `502`. None is retried, for the per-IP limit
(§2), and nothing is written unless every call succeeded. `invite_url` is
`https://discord.com/oauth2/authorize?client_id=<application_id>&scope=bot&permissions=805424208`:
View Channels, Send Messages, Read Message History, Embed Links, Attach Files, Add
Reactions, Manage Webhooks, and — for a listener mirroring a world (§4.4) — Manage
Channels and Manage Roles
(`npcd/src/discord/invite.rs`).

In the console it is the **Discord** panel at the top of the character's Messages tab.
Unconnected, it offers "Set up Discord", which opens the steps: open the Developer
Portal and make a New Application named as the character; open Bot, Reset Token and
copy it; paste it into the panel and Connect. A refusal is shown under the field.
Connected, it says which bot is the character and its status (§3.3), links the invite,
and has a Disconnect that asks first. Beside the invite it says what the invite is for:
"Discord opens a DM with a bot only when you share a server with it. Invite <name> to
any server of yours — the world's, or your own — then DM it there." The invite page lists
only servers where the person has Manage Server, so the panel adds "No server listed?
Create one in Discord with + → Create My Own."

### 4.4 The world's server

A world's Discord server is set in the console, by a person with the Creator role, on
the world's page (`web/content/npcd/pages/worlds.js`), in a Discord section:

| Route | Does |
|---|---|
| `GET /v1/world/:wid/discord` | `{"guild": null}`, or `{"guild": {guild_id, name, listener}}` |
| `PUT /v1/world/:wid/discord` `{guild_id, listener}` | checks that `listener` is a character with a body in the world and a connected bot, then asks Discord as that bot (`GET /guilds/{guild_id}`) — the bot must already be in the server, and Discord's answer gives the server's name; writes the world's `discord/guild` record through the authority (a `WorldOp`), and answers as `GET` |
| `DELETE /v1/world/:wid/discord` | tombstones the record; the mirror stops, and the bots' DMs (§3.3) go on |

The section lists the world's characters that have bots, to pick the listener from,
and says what the listener needs: `MESSAGE_CONTENT` turned on under Bot in the portal,
and the invite link used once to add it to the server. A refused `PUT` says which of the
three checks failed. The record is the world's, replicated with it, so a world moved to
another member keeps its server.

---

## 5. Keeping it in sync

Everything runs on the **world's authority**: every message is written there first, so
the outbound side sees it in the same beat, and an inbound message becomes a `WorldOp`
without a hop. The bots and the bridge are started and stopped with authority:
`authority::driver` already decides when a member takes or loses a world, and both
follow it.

### 5.1 Outbound — npcd to Discord

Each beat of the bots — their own, at the world beat's 500 ms (`engine::driver::EVERY`),
on the member that is the world's authority (`npcd/src/discord/bots/`) — the world's
bots and bridge walk the threads and, for each mapped thread or DM, post every message
with `seq > mirrored_through` and no `origin`. The beat is the bots' own rather than a
step of the world's beat (`authority/beat.rs`) because a post waits on Discord and a
world's beat waits on nothing; what the world's beat writes is what the bots' next beat
reads, and the cursors the bots move are written with the world's records on its next
beat (§4.2).

1. **The text is the message's own.** A message holds what was said, `text`
   (`sim/phone/line.rs`), and the console shows exactly that: `get_messages` reads it
   off the thread (`engine/runtime/messages.rs` `messages_with`) with no model call. Discord is sent the
   same text, so the two never disagree and a post costs nothing to render.
2. Posted by the right sender (§3.1), split at 2,000 characters on a sentence boundary.
3. `mirrored_through` advances only on Discord's `200` with the message id it returned.

**A DM is posted to the person's DM channel with the bot.** Its channel id is the
`discord/dm` record's. What the person wrote in the console is posted as a quoted line,
`> Wren S (console): …`, since a bot cannot post as a person (§3.1). A DM first recorded
from the person's own message starts its cursor at the thread's end: what was said in
the console before is not posted. A person who has linked but never DMed this bot gets
one opened (`POST /users/@me/channels {recipient_id}`) the first time the character
writes to them, and what the character wrote to them since the bot came online is
posted there. Discord allows that only if they share a server (50278: the message
stays unposted, and Discord is not asked again until the character writes again). The
record is then written with `last_seen_discord` the lowest snowflake of that moment, so
the gap fetch reads only what the person writes from then on.

A post that fails with 429 waits `retry_after` (at most 30 s, three tries a beat). The
client itself honours every 429 for as long as it asks: until its `retry_after` is up,
a call with that bot's token, or to that webhook, is refused locally with the time
still to wait and never reaches Discord. One
that fails otherwise leaves the cursor where it was, and the next beat tries again — so
a gap is retried, never skipped. Posting is per channel and in order. Every post sends
`allowed_mentions: {parse: []}`: what a character says pings nobody.

### 5.2 Inbound — Discord to npcd

The listener (for channels) and each character's bot (for its DMs) receive
`MESSAGE_CREATE`. The bridge drops:

- a message any of the world's own bots or webhooks wrote (by author id and
  `webhook_id`) — the echo of an outbound post — and, on a bot's shard, any bot's;
- one from an unlinked person (§3.2), after answering them once;
- one already applied (its id at or below the record's `last_seen_discord`, or a
  recorded `origin` in the thread).

**A server channel's message** (one with a `guild_id`) arrives on the bot's own shard
and goes into that channel's thread (§3.4) as `WorldOp::ChannelMessage { npc, channel,
from, text, origin }`, advancing the `discord/channel` record's `last_seen_discord`. The
record and its thread are written when the bot learns of the channel (§3.4), with
`last_seen_discord` the lowest snowflake of that moment, so what was written there
before is the channel's and is never read back into the world. When the bot comes
online the gap fetch reads each recorded channel with an open thread after its
`last_seen_discord`, one page (100) per channel, oldest first; a message read back over
REST names no server, so it is heard as the record's.

**A DM** arrives on one bot's shard, so it names its character: the bot's
`discord/bot/<npc_id>` record. Its author's `discord/user/<id>` index names their
account. Then, in order:

1. A message that is exactly a live link code (§3.2) links the account, and goes no
   further.
2. A person who may not see the character (`visible_to`) is answered once and dropped.
3. Otherwise it is `WorldOp::Message { npc, from: speaking_as(account), text }`, the op
   `post_message` writes, with `origin`, and the `discord/dm/<npc_id>/<account>`
   record is written or advanced.

**The channel, groups and rooms** arrive on the listener's shard and apply as the
console's routes would: the channel as `WorldOp::Channel`; a group or a room as
`WorldOp::Mirrored { thread, from, text, origin, to }`, a send into that thread that
brings its author on at its end on their first message (on a group, only a member is
heard at all), `to` the character the message mentions, answers or names; each carrying
`origin` so it is never posted back. `last_seen_discord` advances with each.

Attachments become a link line (`[image: <url>]`) until npcd threads carry images.
Edits and deletions on Discord are not replayed into the world: a world's past is not
rewritten by an edit.

### 5.3 Reconcile — the background job

Every five minutes, and once when a member takes a world:

- **Channels.** Every posted mission's group and every character has its channel, each
  under its category (§3.6), every channel's permission
  overwrites match the thread's members (a member who left is removed, a new one
  added), and a group a character signed off from that nobody remains in is archived
  (made read-only), not deleted.
- **Rooms.** One read of the server's channels (`GET /guilds/{id}/channels`): a text
  channel nobody recorded is opened as a room, posted from its end and read from now;
  every mirrored thread is described as its channel now is; a room is named as its
  channel is and has the cast on it, a character new to the world brought on at its
  end; a room whose channel is gone is closed and forgotten; and a parent whose channel
  is gone is forgotten. The same read runs on the first beat after the listener's shard
  hears a channel of the server made, changed or deleted — the mirror's own beat, so a
  channel it has just made for a group is already recorded when it is read
  (`discord/world/rooms.rs`).
- **Gaps.** For each mapped channel and DM, `GET /channels/{id}/messages?after=
  <last_seen_discord>` fetches what arrived while no member held the world — a restart,
  a move — and applies it through §5.2, oldest first.
- **Bots.** Every provisioned character's bot is connected, in the guild when the world
  has one, and named and pictured as the character currently is; its state (§3.3) is
  what it says.
- **DMs.** The gap fetch covers every `discord/dm` record too, so a DM sent while the
  world was not running is answered once it is.

### 5.4 Authority moves

When the authority moves, the old holder closes its gateway connections — every bot of
the world's cast, and the listener — and tombstones each bot's state; the new
holder opens them; IDENTIFY's 1,000 a day per token is far above any move rate. The
records the old holder wrote — `mirrored_through`, `last_seen_discord` — arrive with
replication before the new holder's first beat as its authority (§9.3), so it resumes
where the old one stopped. A message the old holder posted but did not record is posted
again at most once; the reconcile's gap fetch recognises its own echo by author and
drops it.

### 5.5 Seeing what the bridge did

Whether a DM reached the character's handset, or the character just did not answer,
is answered from outside without reading the world (`npcd/src/discord/trace/`):

- **The log.** Every message heard is said at INFO with the character, the Discord
  message, channel and author ids, and its outcome — `applied` (with the thread and seq
  it became), `unlinked_told`, `unlinked_dropped`, `refused_visibility_told`,
  `refused_visibility_dropped`, `echo`, `duplicate`, `bot_or_webhook_dropped`,
  `link_code`, `no_thread` or `unapplied`; every message posted with its channel,
  thread, seq, the id Discord gave it and how many posts it took; every failed post at
  WARN with Discord's status and code (`failed 403/50013`). Never a message's text,
  never a token. The shard says `READY`, a resume, a reconnect and a close (with its
  code).
- **The ring.** The same events, the last 100 per bot, kept in memory on the member
  running the shard, beside how the shard's connection stands: connected, its session,
  since when, when the gateway last dispatched, when it last acknowledged a heartbeat.
- **`GET /v1/npc/:nid/discord/trace`** (Admin): `{state, shard {connected, session,
  since_ms, last_event_ms, last_heartbeat_ack_ms, member}, dms [{account, channel_id,
  user_id, mirrored_through, last_seen_discord, thread_id, thread_last_seq, unposted}],
  channels [{guild_id, channel_id, thread, name, mirrored_through, last_seen_discord,
  thread_last_seq, unposted, open}], servers [{guild_id, name}], events}`, the events
  newest first. The member running the shard answers all of it; any other answers the
  replicated records, with `member` the bot state's when it is in force (§3.3) — where
  the shard runs — and `null` otherwise.
- **`bot_discord_read {bot}`** — the trace, as text; **`bot_thread_read {bot, thread?,
  limit?}`** — the bot's threads (id, name, kind, members, last seq, unread, the
  Discord DM or channel each mirrors), or one thread's last messages (20 by default)
  oldest first, each with its seq, its time in UTC, its sender, its origin, and whether
  it has been delivered to the character's mind. Both for the bot's owner or an admin
  (the `bot-discord` guide).

---

## 6. Running many bots

One process holds every bot's gateway connection: a small gateway client of npcd's
own on **`tokio-tungstenite`** 0.24 (rustls, webpki roots — the version `host` and
`web` build with), one shard task per token in one tokio runtime, and the REST calls
on the `reqwest` client npcd already carries (`npcd/src/discord/client.rs`).
`twilight-gateway` was the first choice; a bot that hears only its DMs needs only
`HELLO`, `IDENTIFY`, heartbeats, `READY`, `MESSAGE_CREATE`, `RESUME` and the close
codes, and a client of its own points at a fake gateway in a test with nothing in the
way (`npcd/src/discord/gateway/fake.rs`). `serenity` builds a whole client per token
and is the heavier fit.

The **per-IP invalid-request limit is shared by every token**, so the bridge keeps one
counter for the process (`npcd/src/discord/limit.rs`): a rolling window of the 401/403/429
answers of the last ten minutes. From `--discord-invalid-throttle` (5,000) every request is
spaced one per `600 s / (ceiling − throttle)` — 200 ms — so even a window of nothing but
refusals cannot reach `--discord-invalid-ceiling` (8,000), at which nothing is sent until the
oldest answer leaves the window. Each crossing is logged once. The two lines are the
**public address's**, not a member's: members of one group may sit behind one NAT, and
Discord counts them all against one 10,000, so each of the group's `n` npcd members holds
`throttle / n` and `ceiling / n` (two members: 2,500 and 4,000, 400 ms apart), re-read
from the membership every beat. Members on separate addresses are held to less than their
own address allows, which costs nothing until Discord is refusing. And no caller asks again
on the next beat after a refusal: a world's mirror and a bot's DM hold off for the 429's
`retry_after`, thirty seconds after a 403 or a 401, five seconds otherwise, each doubled
for every refusal in a row up to a quarter of an hour (`npcd/src/discord/world/hold.rs`):
a permission granted in the server is used within a minute of the grant, and even the
first rung spends 20 of Discord's 10,000 in ten minutes. Setting the world's server in
the console (`PUT /v1/world/:wid/discord`) ends the world's hold, so the mirror asks again
on its next beat. A 401 (a token
revoked in the portal) marks that bot `refused` (§3.3) and stops its shard rather than
retrying; a new token connected in the panel reopens it.

**A shard is a task of the authority**, one per bot, in `npcd/src/discord/gateway/`:
it IDENTIFYs with `GUILDS`, `GUILD_MESSAGES`, `DIRECT_MESSAGES` and `MESSAGE_CONTENT`
(§3.4), heartbeats at the interval `HELLO` asks for,
resumes its session at `READY`'s `resume_gateway_url` on a dropped connection, a
`RECONNECT`, a resumable `INVALID_SESSION` or an unanswered heartbeat — waiting 1 s,
doubling to 60 s, between tries — and starts afresh on `4007`/`4009` or a session
Discord says is gone. `4004` ends it as refused; `4014` (Message Content not turned on) waits ten minutes
and tries again (§3.4); `4010`–`4013` (a shard, version or intent value not spoken) end
it for good, until another token is connected. It hands each `MESSAGE_CREATE`, and the
server and channel events of §3.4, to the bots' inbound queue (§5.2), which their beat drains on the
authority (`npcd/src/discord/bots/`). It never writes the world itself.

---

## 7. What it costs a person to set up

**To DM one character** — the first thing, and enough on its own:

1. Its owner follows **Set up Discord** on the character's Messages tab (§4.3): a New
   Application named as the character, Bot → Reset Token, the token pasted in and
   connected. npcd names the bot and pictures it.
2. The panel's "Invite to a server" adds the bot to a server the people who will DM it
   are in — the owner's own is fine.
3. Each person links once, on their Profile page (§3.2): a code from the console, sent
   to the bot in a DM. From then on they DM the character as they would anyone.

**To mirror a whole world** — the channel, the groups, the other characters:

1. Create a Discord server for it, and a Discord **team** that will own the world's
   bots (so they are not one person's).
2. Choose the listener — a character with its own bot — and turn `MESSAGE_CONTENT` on
   under its Bot page; invite it to the server.
3. On the world's page, set the server and the listener (§4.4). Every character without
   a bot needs nothing: it speaks through the persona webhook.

---

## 8. Build order

In two parts. **Part one is talking to a character**: a person DMs a character's bot
and the character answers there. It needs no world server and none of §4.4 or the
channel, group and webhook halves of §5, and it is built first and alone.

**Part one — DMs with a character's own bot**

1. **Built:** sealed bot tokens and `GET`/`PUT`/`DELETE /v1/npc/:nid/discord`, with the
   Messages-tab panel (§4.3).
2. **Built:** `Message.seq` / `at_ms` / `origin` and `Thread.next_seq` (§4.1), with tests
   that a trimmed thread keeps every surviving message's `seq`.
3. **Built:** the bot runtime (§3.3, §6): a shard per bot with `DIRECT_MESSAGES` on the
   authority of its character's world, opened and closed as the authority and the
   `discord/bot` record change; presence; the `discord/state` record and the panel's
   status. A fake Discord gateway in tests drives `HELLO`/`READY`, a 4004 close
   (refused), and a lost authority closing the shard.
4. **Built:** account linking (§3.2): the Profile section, the code routes, redeeming a
   code over a DM, and the unlinked author's one answer.
5. **Built:** DMs both ways (§5.1–5.2, the DM halves): a linked person DMs a character's
   bot, the message enters the world as `post_message` writes it, and the character's
   answer is posted back; the visibility refusal; the DM gap fetch when a bot comes
   online (§5.3, DMs). A fake Discord HTTP server in tests asserts the exact requests,
   echo suppression, `origin`, and that a 429 and a 500 are retried in order.

**Part two — a bot in a server's channels** (§3.4)

6. **Built:** the intents and `4014` (`needs_content_intent`, the panel's line);
   `GUILD_CREATE`, `GUILD_UPDATE`, `GUILD_DELETE`, `CHANNEL_CREATE`/`UPDATE`/`DELETE` on
   the shard.
7. **Built:** channels as permanent group threads, both ways, with the
   `discord/channel` records, the gap fetch, mention rewriting and the 403 close;
   `WorldOp::ChannelMessage`.
8. **Built:** joins and leaves told (`WorldOp::Notice`, the `discord/server` records,
   the `READY` comparison). A fake gateway and HTTP server in tests drive a join, a
   message in, the character's answer out, and a removal.
   And seeing what the bridge did (§5.5): the INFO log, the per-bot ring, the trace
   route, `bot_discord_read` and `bot_thread_read`.

**Part three — mirroring a world into its server**

9. **Built:** the world's server (§4.4) and the channel both ways
   (`npcd/src/discord/world/`). The listener finds `#home` by name or
   makes it, with its cursor at the thread's end, and makes the channel's persona
   webhook; what the world says there is posted by the speaker's own bot when it
   is online and in the server, and otherwise through the webhook under the
   speaker's name, with a character's portrait through a signed image link
   (`/v1/image/link/…`). A post on Discord by a linked person with the Creator
   role is said on the channel (`WorldOp::Channel` with its `origin`); anyone
   else's, and any bot's or webhook's, is dropped and said in the trace. Every
   other bot in the world's server keeps its server record — what lets it post
   there as itself — and stands no channel threads of its own: a server set while its
   bots are connected closes the threads they had for its channels at once
   (`server::guild::became_the_worlds`), not on their next connection. A webhook Discord
   no longer has (`404`) is forgotten and made again. The listener's `READY`
   reads what the mirrored channels missed. Tests against the fake gateway and
   REST API: the channel made or found, its webhook sealed, each speaker,
   inbound from each kind of author, a bot that is not the listener, and the
   routes' three checks.
10. **Built:** groups as channels, persona webhooks, characters' own channels, and the
   reconcile (§5.3). A group's channel is always made, never found by name, with
   `@everyone` denied it, the listener let in with Manage Webhooks, and each member on
   Discord — a character's bot, a linked person — let see, read and write; the reconcile
   lets in a new member, takes out one who left, and archives a group nobody remains on
   (its members keep reading it, may not write, and nothing more is posted). Every
   character of the world has a channel of its own, `#<name>`, found or
   made with everyone let see, read and write; every linked person's DM with it is
   posted there, the character's lines by its bot or, when it has none, through the channel's webhook, each led by a
   mention of the person it answers, and a post there from anyone linked is a message to
   the character (`WorldOp::Message`), on their DM with it. The channel keeps its own
   `last_seen_discord`, which its DMs share. A per-person private thread under `#dms`
   was built first and replaced: it left the server a list of "Wick & Johnathan"
   threads nobody else could join. On a group a linked member's post is
   said on the thread (`WorldOp::Mirrored`). The reconcile runs on the first beat after
   a member takes the world and every five minutes, and also reads every mirrored
   channel's gap and renames or repictures a bot whose character changed — a bot's
   record keeps the portrait it was `pictured` with, so an avatar is sent only when it
   differs.
11. **Built:** authority moves for the listener and the channel cursors (§5.4). The
   mirror's records go with the world's; the member that takes the world reconciles on
   its first beat (a member that loses it forgets when it last did), and a test hands
   one member's records to another and checks the next holder posts on from the cursor
   and nothing twice. A webhook whose sealed token does not open on the new holder — a
   member with no cluster key in common — is made again.
12. **Built:** rooms — every channel a person made in the world's server a standing
   channel of the world with the cast on it, described as Discord describes it, read on
   the reconcile and on the beat after a channel event (§3, §5.3); a person's message
   there brings them on and is said to the character it names (`WorldOp::Mirrored`'s
   `to`).
   Character-to-character DMs are not mirrored (§3).
13. **Built:** typing. While a person's DM from Discord is the last thing said to the
   character and under two minutes old, its bot shows typing in that DM
   (`POST /channels/{id}/typing`, renewed every 8 s); the character's answer, being
   the last thing said then, ends it (`npcd/src/discord/dm/typing.rs`). A turn that ends
   without an answer is not seen from the bots' beat, so the two minutes are the
   bound.
14. **Built:** a character's channels in its system prompt, each with its description
   (§3.5, `engine/channels.rs`, the mind's `channels` collection), and `message` split by
   `via` into `private` and `channel`, each bringing its own `to`.
15. **Built:** the server's layout (§3.6, `npcd/src/discord/world/layout.rs`): the
   Characters, Home and Missions categories, `#home` and `#alerts`, a channel for every
   character and every posted mission, and the one sweep of what has no place.

---

## 9. Decided

What this design settled, and where:

- **Rendering.** A message is stored as what was said, and the console shows that
  text without a model call; Discord gets the same text (§5.1).
- **Where a bot runs.** On the authority of its character's world, independent of any
  world server (§3.3).
- **A DM needs a shared server**, any server; the panel says so (§4.3).
- **Who may DM a character** is who may see it (§3.2).
- **The first world** is `life`: Zen and its Drones, and the family. Battle Cities'
  cast is larger than one team's 75 and comes after, with most of its characters on the
  persona webhook.
- **People without Discord** keep the console, which stays a full way in: it reads and
  writes the same threads.
- **Voice channels** are `docs/npcd_discord_voice.md`'s: a character with its own bot
  joins a call by its own act and speaks there in real time.
- **Out of scope:** slash commands, and replaying Discord edits and deletions into the
  world (§5.2).
