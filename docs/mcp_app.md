# MCP: an aggregator over the apps' own servers

The remote MCP endpoint Claude reaches at `https://code.tokera.com/mcp` is an
**aggregator**. Beside its guides (§3) it holds no tools of its own. zend and npcd each serve their
own tools as an ordinary MCP server — zend at `/v1/mcp`, npcd at
`/v1/npc/mcp`, apart because one motherd may host both tenants and their
routes must not meet. A third backend, the DJ's (`zenj`, `/v1/zenj/mcp`,
`docs/zenj.md`), is served alike. The aggregator lists all of
those tools as one server and passes each call to the backend that lists its
tool, as the signed-in caller.

- **zend** serves the engineering tools: `thread_*`, `repo_task_*`,
  `repo_job_start`, `job_*`, `journal_*`, `layer_*`, `timeline_*`, `zen_chat_*`,
  `file_*`, `log_*`, `group_*`, `diary_*`, `memory_*`, `approval_grant`,
  `get_user_context`, and the operations tools
  (`cluster_*`, `gateway_command`, `member_*`, `service_*`). They are zend's
  own. A task's turn streams in zend's process, a task's `repo_task_start`
  calls back into the worker lifecycle, and the operations tools ride zend's
  cluster socket (§3).
- **npcd** serves the `bot_*` tools (§4). A **bot** is what Claude is shown
  of an npcd character: an autonomous agent, living in a world, to be
  managed. Each tool lists bots, gives or manages a mission, messages a bot,
  or reads or posts on a world's channel. Each tool is the route for the same
  act, called in-process.

**Naming.** A tool's name says what it acts on and what it does to it —
`repo_task_start`, `service_status`, `bot_message_send` — never the process that
serves it. Its description opens with what it does and glosses the system's
own words where it uses them: a worker, a member, a build agent, keep.

There is no interface between the aggregator and the backends except MCP
itself. The protocol is written once, in the **`mcp-server`** crate: JSON-RPC,
both protocol eras, sessions, the sign-in challenge, and progress on an event
stream. zend, npcd and the aggregator each implement its `Server` trait, which
asks four things of an app: who it is, who is calling, where its sessions are
kept, and what its tools are.

The OAuth authorization server stays in the gateway
(`docs/claude_zend_gateway.md` §12). The aggregator is the protected resource
it names.

## 1. The request path

```
claude.ai / Claude Code
   │  POST /mcp  (Authorization: Bearer <gateway token>)
   ▼
web gateway (BlackWorld)  ── token → identity (auth::mcp) ── X-Tokera-* ──┐
   ▼  `cluster: mcp` — each request to the next joined member             │
aggregator (BlackWorld or WhiteWorld), over the socket it dialled        │
   │                                                                      │
   │  POST http://<gateway>/v1/mcp      Host: code.tokera.com
   │  POST http://<gateway>/v1/npc/mcp  Host: bot.tokera.com
   │  POST http://<gateway>/v1/zenj/mcp Host: code.tokera.com
   │       Authorization: Bearer <the same token>                         │
   ▼                                                                      │
web gateway  ── the token names the caller, from a trusted backend (§2) ──┘
   ▼
zend / npcd members (cluster dispatch, as for any request)
```

The aggregator never reaches a member directly. Every request it makes goes
through the gateway's routing (stickiness, ownership, member choice) under
the caller's identity, exactly as a browser's request would. So each backend
checks the caller's role and ownership itself, and the aggregator decides
nothing about access.

## 2. Trust

- **gateway → aggregator.** Each aggregator is a member of the app `mcp`: it
  dials the gateway and proves the group key, and the gateway sends `/mcp`
  down that socket. A request off the socket is believed — the gateway at the
  other end set its identity headers itself — exactly as motherd's host
  believes one. BlackWorld's also listens on loopback, the route's upstream
  while no member is joined, and believes the identity headers there only
  from a peer in `trusted_gateways` (`127.0.0.1`) whose request carries the
  gateway's mark, `Sec-Tokera-Gateway`, which no page in a browser on that
  machine can set (`docs/web_gateway_design.md` §5). From anywhere else they
  are dropped before anything reads them (`believed`), and they name
  someone only when the client's bearer token came with them. Without both,
  nobody is calling, and the client is sent to sign in.
- **aggregator → gateway.** The gateway's `server.trusted_backends` lists
  each aggregator's address: `127.0.0.1` for BlackWorld's, which calls back
  over loopback, and `192.168.1.3` for WhiteWorld's, which calls back across
  the LAN (`web/web.yaml`). From a listed backend, a request that carries a person's MCP
  access token is read as that person, on any path (`Auth::mcp_delegated`). A
  backend's own `X-Tokera-*` headers are still stripped on ingress. The
  address alone names nobody, so a process on a listed machine can act only
  for a person whose token it was handed.

Listing loopback is safe only because no public request arrives from it.
Cloudflare reaches the `:80` entrance from its own addresses, and the TLS
entrance records the client's. A tunnel or local proxy that delivered public
traffic from loopback would make every public request a trusted backend; if
one is ever put in front of the gateway, the aggregator's loop-back must move
to an address that proxy never uses.

The loop-back is plain HTTP to the gateway's `:80` entrance, with the site
named in `Host`.

## 3. The aggregator

**Its card** comes from configuration: the name, title, description,
instructions and icon a client shows. The backends' own cards are never shown.

**`tools/list`** asks every backend for its tools, in parallel and as the
caller, and lists them in backend order. It also learns which backend
lists which tool (`mcp/src/routes.rs`): each listing adds to the routes, and
they are kept in a file beside the node's, so a restart routes at once what it
routed before. A name an earlier backend already listed is left out. A
backend that cannot be listed — restarting, still loading its model — is
listed as it last was for that caller, and a call to one of its tools
meanwhile answers that it is down and to try again. claude.ai does not list
again for each conversation: a list missing npcd's tools, taken during a
restart, still had no image tools half an hour later (2026-10-27). A backend
never listed for the caller costs only its own tools. Only when nothing can be
listed is the list refused, since claude.ai shows a refused list as no tools at
all.

**Its own tools are the guides** (`docs/mcp_guides.md` §2): `guide_list` and
`guide_read`, listed first and answered locally, never sent to a backend. Each
backend tool some guide names gets a generated "Guides:" line on its
description.

**It serves the user's context** (`docs/mcp_user_context.md` §2): it puts the
client's guide in front of zend's `get_user_context`, adds the same context
after the answer of a conversation's first call, records each call that did
something — a backend call whose tool its listing does not mark
`readOnlyHint` — with zend's `user_episode_note`, which is in no listing, and
passes on a Grok client as `grok`.

**Every listing and call is logged**: one line each, naming the backend, the
tool and how long it took, at `WARN` with the reason when it failed.

**`tools/call`** goes to the backend that listed the tool. If the routes hold
no such name, the tools are listed again first. A call goes to the backend's
own path, except that a diary call goes to its `diaries` path, a call that
reads or writes the memory to its `memory` path, and a call that starts a model
turn (`zen_chat_send`, `repo_task_start`, `repo_task_reply`;
`context::starts_model_turn`) to its `model` path, which the gateway places by
the machine table (`Backend::path_for`). The call
asks the backend for progress. Each `notifications/progress` the backend
streams becomes a step of the aggregator's own call, which the client sees as
a progress notification. The backend's result is the answer.

**Sessions.** Every backend is spoken to in the 2026-07-28 protocol, which
keeps no handshake session to lose. Each request carries in its `_meta` the
caller's client, in `io.modelcontextprotocol/clientInfo`, the aggregator's own
session id, in `com.tokera/session`, and — for every call but a listing — the
conversation's ref, in `com.tokera/ref` (`docs/private_mode.md` §3.3), which
is what a conversation is kept by. The backend keys what it
holds by person, client and that session (`mcp_server::stateless_key`), and
what it holds per conversation — the attached thread, the conversation's
journal — by the ref: claude.ai carries all of a person's chats on one MCP
session, and each chat is its own conversation all the same. The aggregator holds
nothing on a session of its own, so it keeps none: each is carried whole in
its id (`mcp_server::SealedStore`), as npcd's are. Any member reads a session
another member opened, a restart loses none, and nothing sticks a caller to
one member.

**Every member is the same.** Beside the sessions, an aggregator keeps only
what it relearns: which backend lists each tool (kept in a file across
restarts, listed again on a miss) and each caller's last listing of a backend that is down. So the gateway deals
`/mcp` to its members in turn (`Dispatch::Any`), and one member leaving costs
the calls it was running and nothing else.

**What a delivered answer changes is the backend's.** zend marks the journal
entries an answer handed over once that answer has left on its stream. When
the client goes before its answer, the aggregator drops its call to the
backend (`Call::abandoned`). zend then sees its own client gone, and leaves
the entries for the next call.

**A backend silent for a minute is gone.** A server on `mcp_server` says
something on a call's stream at least every 15 s. After 60 s with nothing, the
aggregator gives the call up and answers an error, rather than holding the
client on keep-alives of its own.

**A call not yet answered at all is queued, not silent.** The server answers a
call's headers the moment it has the call. Until then the gateway holds it: a
draw and a conversation turn wait there for as long as their caller does while
every card is full (`static_placement.md` §3.4), and a draw takes its card only
after `RESERVE_FOR`, 60 s. So the aggregator waits ten minutes to be answered
(`PLACED_WITHIN`), and tells the client every 15 s that the call waits for room
on the card. Given up after the same 60 s, a draw on a busy card would be left
just as the gateway placed it, every time.

**One backend down costs none of its tools it was ever listed with.**
`tools/list` keeps them, as above. A call to a tool whose backend is known goes straight there,
and a relisting keeps the routes of any backend that did not answer.

### 3.1 A changed list is told

A client keeps the tools it was given, across chats and across our releases.
On 2026-11-08 a claude.ai session still held `cluster_logs` and none of the
`file_*` or `log_*` tools two days after a release replaced the one with the
others: calling `cluster_logs` reached a backend that no longer had it, and
the new tools were never offered. Nothing between zend and claude.ai dropped
them; the client was never told.

So the aggregator declares `tools: {listChanged: true}` and tells:

- **Every answer names its listing.** Each backend stamps
  `x-mcp-tools-version` on every answer: a 16-hex-digit FNV-1a of the
  listing it would give (`mcp_server::listing::version`), computed once, as
  zend and npcd list every caller the same tools.
- **The aggregator remembers what it served** each session, one version per
  backend, when it answers that session's `tools/list` (`mcp/src/served.rs`),
  in memory, bounded at 4,096 sessions with the idlest let go.
- **A call answered on another listing owes the notice.** So does a call of a
  session this process never served: one opened before a restart, or served
  by the other aggregator, whose list is unknown here.
- **It is told on the call's stream**: `notifications/tools/list_changed`
  after the call's progress and before its result, once. The client lists
  again, and that listing is what the session is owed against from then on.
  A call answered in its response, not on a stream, carries no notification,
  and the debt waits for the session's next streamed call.

The backends declare `listChanged: false` and never notify: their client is
the aggregator, which lists them whenever its own client does.

## 4. The backends

### zend (`/v1/mcp` on code.tokera.com)

zend's tools are the ones it always served (`zend/src/mcp/tools/`). Its
sessions are records in its substrate (`zend/src/mcp/state.rs`,
`RecordStore`), so any member answers. The thread `thread_attach` binds a
conversation to is a record of its own, `mcp/attached/<owner>/<conversation>`
(`zend/src/mcp/attached.rs`), which is what `"self"` names; it goes when the
conversation's ref has been idle four hours. The route is
`Dispatch::Any`. The route a call that starts a model turn goes to, `/v1/mcp/model`
(the same server), is `Dispatch::Best` (`docs/claude_zend_gateway.md` §6.3).

### npcd (`/v1/npc/mcp` on bot.tokera.com)

Each tool calls the handler of the route for the same act in-process, with the
caller's headers. It reads the handler's answer back as that route's body type
(`npcd/src/engine/bodies.rs`). So ownership and the wording of a refusal are
the route's: a character the caller does not own is one npcd does not show
them. A route's role is checked by its guard, not its handler. The one tool
whose route asks more than `User`, `bot_channel_post`, checks the Creator role
itself. `bot_discord_read` and `bot_thread_read` read the bot's insides rather
than calling a route, and check its owner or the Admin role themselves.

| Tool | Route | Does |
|---|---|---|
| `bot_list {state?, world?, q?}` | `GET /v1/npc` | The caller's bots: id, name, world, state, mood |
| `bot_mission_read {bot}` | `GET /v1/npc/:nid/mission` | What the bot carries or last finished: brief, steps and how each went, its answer and report, how many more are queued |
| `bot_mission_give {bot, brief, steps?, start?}` | `POST /v1/npc/:nid/mission` | Lodge a mission. `start` (true by default) carries it at once and rouses the bot; false queues it for the command table |
| `bot_mission_step {bot, done?, outcome?, add?}` | `POST /v1/npc/:nid/mission/step` | Sign off the first open step (achieved or thwarted), or add one |
| `bot_mission_cancel {bot}` | `POST /v1/npc/:nid/mission/cancel` | Call off the open mission; the bot is told |
| `bot_message_send {bot, text}` | `POST /v1/npc/:nid/message` | Message the bot on its handset, as the caller |
| `bot_message_read {bot}` | `GET /v1/npc/:nid/message` | The caller's thread with the bot |
| `bot_channel_read {world}` | `GET /v1/world/:wid/channel` | The world's channel, as the caller has heard it |
| `bot_channel_post {world, text}` | `POST /v1/world/:wid/channel` | Post on the world's channel (the Creator only) |
| `bot_discord_read {bot}` | — (the report `GET /v1/npc/:nid/discord/trace` answers) | What the bot's Discord bot has done, as text: state, shard, DMs, channels, servers, last events (`docs/npcd_discord.md` §5.5). The bot's owner or an admin, checked by the tool |
| `bot_thread_read {bot, thread?, limit?}` | — | The bot's handset threads, or one thread's last messages with seq, time, origin and whether each reached the bot's mind. The bot's owner or an admin, checked by the tool |
| `image_generate {prompt, width?, height?, steps?, seed?, shift?, format?}` | `POST /v1/image/generate` | Draw a picture on the image guest, through the route's compliance gate. Sides are capped at 1024. The JPEG (or PNG with `format: png`) comes back as an MCP `image` content block after the text block, and the text carries a signed link to the stored file |
| `image_edit {image, mode?, …}` | by `mode`: `prompt` — `POST /v1/image/generate` with `reference`; `remove_background` — `POST /v1/image/cutout`; `resize`, `crop`, `adjust`, `rotate` — in npcd (`npcd::image_ops`) | Change a picture; each mode takes only its own arguments, one it does not take refused naming those it does (`npcd::mcp::edit_mode`). The pixel modes are instant and never wait for room; `remove_background` answers a PNG with transparency. `prompt`: redraw a picture by a prompt, starting from it: `image` names one this server stored (a link or id from a draw, an edit or an upload), read from the image store so no picture crosses the conversation. `hold` (default 0.5, at most 0.95) is how much survives. The size defaults to the picture's shape within 1024. Answered like `image_generate`, with its own link. A picture not in the store is answered "not available — store it again" at once |
| `image_upload {}` | — | A link signed for 10 minutes, `<origin>/v1/image/upload?exp=…&sig=…`, and the `curl` that sends a file to it from the client's sandbox. `PUT` there (open; the signature is checked before the body is read) takes any JPEG, PNG, WebP, GIF, BMP or TIFF up to 32 MB, keeps it upright, within 2048 px and as a JPEG, for an hour, and answers `{image, width, height, kept_s}` |

| `home_terminal_list {world}` | — (`Runtime::home_terminal_list`) | The house's terminals as Zen reaches them, and what the caller is connected to (`docs/zen_everywhere.md` §5.2). Admins only, checked by the tool, as are the three below |
| `home_terminal_connect {world, terminal}` | — (`Runtime::home_terminal_connect`) | Connect, under the caller's own holder; answers the terminal's welcome and its verbs, each with its arguments and the values offered |
| `home_terminal_act {world, act, args?}` | — (`Runtime::home_terminal_act`) | One verb on the connection, through Zen's own terminal code; `survey_network` connected or not. A verb the connection does not bring is refused with those it does |
| `home_terminal_disconnect {world}` | — (`Runtime::home_terminal_disconnect`) | Let the connection go |

`image_generate` reads the route's NDJSON stream to its end and answers with
the last line. A draw runs 10–60 s; the transport's progress notifications
(`mcp_server::http::PROGRESS_EVERY`) keep the call alive meanwhile. The tool
acts on no bot or world, so it names no subject and goes wherever the fallback
sends it, like `bot_list`.

The image block reaches the model, not the person — a client may show nothing
from a tool's result — so the draw is also stored in the image store
(`npcd::images`, a substrate blob named by its SHA-256) and the text carries
`<origin>/v1/image/link/<id>?exp=…&sig=…`. That route is open: the link is its
own permission, an HMAC-SHA256 over the id and the expiry under a key every
member derives from the group key (`GroupKey::derive("npcd image links")`),
good for 24 hours (`npcd::image_links`). The model downloads it and sends the
user the file. `GET /v1/image/:iid`, by id alone, still needs a signed-in
caller.

A drawn picture is kept as long as its link works, an uploaded one an hour,
and an edit an hour or until two more edits follow it: an edit is always a
new image, its note (`image/edited/<id>`) names the picture it came from, and
making C from B, made from A, retires A at once — B stays, so editing from it
undoes a step, and repeated edits do not pile up. Each is noted as the custom
object `image/drawn/<id>`, `image/uploaded/<id>` or `image/edited/<id>` with
the moment it arrived; every member looks the notes over every ten
minutes, and a picture whose every note has run its time has its blob
retired — unless a character's or personality's portrait names the same
image — and its notes ended (`npcd::images::kept`). Retiring a blob is a
tombstone (`docs/replicated_substrate.md` §10.3), so the bytes leave every
member's log at its next compaction.

**An edit is placed among the members that hold its picture, a draw on the
best member anywhere.** A draw (`image_generate`) and an upload name nothing
stored, so they go `Best`: the idle or least-used member. An edit names its
picture as `image`, one of the subjects the gateway routes by
(`cluster::dispatch::MCP_SUBJECTS`, a link reduced to its id). The member that
stores a picture — a draw, an edit's result, an upload — takes the picture's
key and lets it go at once, at its own records as they stand
(`Authored::hand_over_image`), so the gateway places an edit naming it as it
places a conversation's next turn (`docs/cooperative_admission.md` §2.2): on
the best member that has applied those records, never one that would wait,
with the storing member the fallback. Being immutable and named by its hash, a
picture is present or absent, never stale; absent means it expired or the
member that stored it failed before its records left, which no wait mends, so
`image_edit` answers at once and the caller stores it again.

**A call reaches the member holding what it acts on.** Character and world
routes are dispatched to the member holding that character's or world's lease
(`Dispatch::Owner`). The MCP route goes the same way: its key is derived from
the body (`Derived::McpSubject`). That key is a `tools/call`'s `bot`
argument — the character's `npc_id` — or failing that its `world` argument,
or failing that its `image` (`cluster::dispatch::MCP_SUBJECTS`). A call naming
none of them, and any other message, goes wherever the gateway's fallback sends it. Every npcd tool that
acts on a bot or a world names it under one of those two arguments. A test
holds them to it.

npcd's tools hold nothing on a session, so its sessions are carried whole in
their ids (`mcp_server::SealedStore`). A handshake one member answered is
read the same way by the member a later call reaches.

**Missions as npcd keeps them.** A character holds one open mission, a queue,
and its last finished one. Missions have no ids, and only the open one can be
cancelled (`npcd/src/sim/missions/close.rs`). So a tool names a mission by its
character. Giving one with `start` replaces whatever the character was
carrying.

### zenj (`/v1/zenj/mcp` on code.tokera.com)

The DJ's tools (`docs/zenj.md` §13) are served by the `zenj` process itself,
which mounts `mcp_server` at that path (`zenj/src/http.rs`, `MCP_PATH`) and
joins the cluster as its own app. The gateway's `/v1/zenj` route sends them to
that member, on the machine the decks are cabled to (§6). The aggregator lists
them as the `dj` backend.

## 5. The aggregator app

`mcp/` builds a binary, `mcp`, configured by one file per machine —
`mcp/mcp.yaml` on BlackWorld, `mcp/mcp.whiteworld.yaml` on WhiteWorld:

| Key | Meaning |
|---|---|
| `bind` | Where it listens (`127.0.0.1:8095`) |
| `trusted_gateways` | The peers on that listener whose `X-Tokera-*` it believes (`127.0.0.1`) |
| `gateway` | The gateway entrance every backend is reached through (`http://127.0.0.1` on BlackWorld, `http://192.168.1.2` — BlackWorld's address on the 10 GbE LAN — on WhiteWorld) |
| `cluster` | The gateway it joins as `mcp`: `urls` (space-separated, best first), `name` (the certificate's), `group_key`, and `host`, its name on the status page |
| `state` | The folder its node is kept in |

What every machine serves alike is `mcp/served.yaml`, **built into the
binary**, never read from the machine's working tree. A deploy ships a build
and nothing else, so a file read at run time from the checkout keep starts
the binary in lags the build: on 2026-11-11 the release that routed diary
calls to `/v1/mcp/diaries` ran against a checkout whose `served.yaml` had no
`diaries` path, and every diary call went to the round-robin memory path
instead. It holds:

| Key | Meaning |
|---|---|
| `server` | Its card: `name`, `title`, `description`, `instructions`, `icon` |
| `backends` | The servers whose tools it serves, in list order: `{name, host, path, memory?, diaries?, model?}` each — the path is the app's own MCP route on that site; `memory` the route only the members holding the journals declare; `diaries` the route sticky on a conversation's diary key (`docs/private_mode.md` §5.4); `model` the route a call that starts a model turn goes to, placed by the machine table. The name is what a failed listing tells the client — `coding` (zend), `bot` (npcd) and `dj` (zenj), never the app's own name |

| Module | What |
|---|---|
| `app` | The aggregated server: the card, the merged list, each call routed |
| `backend` | One backend, called through the gateway as the caller; its progress read off the stream |
| `sse` | Reading an event stream across chunks |
| `believed` | Whose identity headers are kept: the socket's, and a listed gateway's |
| `caller` | Who is calling, from the believed headers, and the token that names them |
| `presence` | The cluster socket: joining as `mcp`, declaring `/mcp`, serving the gateway's streams |
| `config` | Each machine's file, and the `served` card and backends built in |
| `guides` | The guide library: the embedded `.md` files, `guide_list` / `guide_read`, the "Guides:" lines |
| `context` | The user's context: the client's guide in front of `get_user_context`, episodes, which calls start a model turn |
| `conversation` | A call's `ref`: taken from its arguments, required by every tool's schema |
| `liveness` | Each conversation ref's last use as this process saw it |
| `counters` | How much private mode and diaries are used, as counts alone |
| `routes` | Which backend runs each tool, learned from every listing and kept across restarts |
| `last_listed` | What each backend last listed for each caller |
| `listing` | Whether this process has listed, and the record a call leaves behind it |
| `served` | Which listing each session was served (§3.1) |

## 6. Deployment

The aggregator runs on BlackWorld and WhiteWorld, each as a keep service
(`mcp`, `--config mcp/mcp.yaml` or `mcp/mcp.whiteworld.yaml`, from the
repository root). Each joins the gateway as a member of the app `mcp`, one of
the gateway's services (`SERVICES` in `cluster/src/gateway/hub/constants.rs`):
admitted on whatever build it runs, with no floor, no model lock, no
certification and no rollout.

The services are four apps, none of them a replication group:

- **`keep`**, the failsafe on each machine (`docs/replicated_substrate.md`
  §3.9), listed on the status page and reached by an Admin's operations tools.
- **`mcp`**, this aggregator.
- **`zenj`**, the DJ (`docs/zenj.md`): its own process on BlackWorld, the
  machine the decks are cabled to, serving `/v1/zenj/*` (its tools at
  `/v1/zenj/mcp`, which the aggregator lists as the `dj` backend). keep holds
  its stable file and its trials and never starts it (`launched_by: zenj-watch`
  in `keep/keep.yaml`): it is started at the user's logon in the console session, and says
  `refuse` on its status while rekordbox is open, which keep and motherd read
  as a guard (`guards:` in `keep/keep.yaml` and `motherd/motherd.yaml`). The
  gateway's `/v1/zenj` route on `code.tokera.com` goes to its member, with
  `127.0.0.1:8097` as the upstream while it is between sockets (`web/web.yaml`).
- **`battlecities`**, the Battle Cities game server
  (`docs/battlecities_app.md`): the members that `battlecities.net`'s requests
  and the game's UDP datagrams go to. It serves no MCP tools. keep runs it on
  BlackWorld from `keep/stable/battle-cities-server.exe` (`keep/keep.yaml`).

Two more of keep's processes are not cluster services: `motherd`, which hosts
the zend and npcd apps, and `yenbot` (`yenbot.com.au`), which sits behind the
gateway on loopback and acts with a service key (`service_keys` in
`web/web.yaml`). `service_deploy`
names six of keep's services: `motherd`, `web`, `mcp`, `yenbot`,
`battlecities` and `zenj` (`docs/claude_zend_gateway.md` §8.4).
Each machine's is released there like `web`: build
`cargo build --release -p mcp`, stage `keep/stage/mcp.exe`, and POST its path
to keep. Once its listener is bound and its socket dialling it prints keep's
proof line, `INFO serving`, on stderr, and keep's trial waits for it.

The gateway's `/mcp` route on `code.tokera.com` is `cluster: mcp`: each
request goes to the next joined member, over that member's socket, so no
member opens a port to the gateway. Its `upstream`,
`http://127.0.0.1:8095`, is BlackWorld's listener, which answers while no
member is joined — after a gateway restart, before the members dial again.

**Resilience.** One member down, the other takes every request, and the
calls the first was running fail with it. Both down, the route goes to the
upstream; with BlackWorld's process down too, `/mcp` answers that it is
down. A member back joins and takes its share at once, since it loads
nothing.

Measured on 2026-10-28, each case from claude.ai:

| Case | What the client saw |
|---|---|
| Both members up | Calls dealt to each in turn |
| One member stopped | Every call served by the other, none failed |
| A member killed mid-draw | That call failed — "MCP server connection lost" — and the next, 4 s later, was served by the other |
| Both stopped | `503 upstream_unavailable`, then `upstream_backoff`, each with "may be restarting or briefly offline" |
| One started again | Joined at once and served within ~6 s; the first call after succeeded |

A call lost with its member does not cancel the work behind it: the killed
draw ran to the end in npcd and its picture was stored, with no answer to
carry its link.

**Why not AlienWorld.** It ran there first, on a laptop on Wi-Fi, and every
MCP answer crossed that LAN leg twice: the backend's answer into the
aggregator, then the aggregator's answer back to the gateway. On 2026-10-27
the leg ran at 4–11 KB/s, while the gateway itself answered over the internet
at ~650 KB/s. An image edit that finished in npcd in 12 ms reached claude.ai
28 s later, because its ~127 KB of base64 crossed the slow leg twice. A member
belongs only on a machine whose link to the gateway is fast: BlackWorld's is
loopback, and WhiteWorld's is wired, to BlackWorld's wired address `192.168.1.2`
on the 10 GbE LAN (§5). *History:* the measurement below was taken on the older
`192.168.0.x` LAN, where `192.168.0.4` was the wired side and `192.168.0.5`
BlackWorld's Wi-Fi; BlackWorld and WhiteWorld moved to `192.168.1.x` on
2026-11-12 (`docs/deployment.md`). The same
109 KB file took 4–18 ms from `192.168.0.4` to WhiteWorld, and 9.7 s
(11 KB/s) from `192.168.0.5`, BlackWorld's Wi-Fi, which answers its first
byte at once and then sends at that rate to every machine on the LAN
(2026-10-28). That, not AlienWorld's own Wi-Fi, was most of AlienWorld's
leg; a member calls the gateway at the wired address.

Deploy in this order:

1. **The gateway first.** The cluster's route table names `mcp_subject` by
   name, and a gateway older than it cannot read npcd's table.
2. **The members.** `motherd` carries zend and npcd in one process, so one
   `service_deploy {host, service: "motherd"}` per machine releases both, and
   `service_deploy {host, service: "mcp"}` releases each aggregator
   (`docs/claude_zend_gateway.md` §8.4).

## 7. Decisions

- **Who may manage a character's missions** is npcd's existing rule: the
  character's owner. Through these tools, an admin reaches only their own
  characters, exactly as through npcd's routes.
- **A mission is npcd's own**: a brief and steps, lodged as a person lodges
  one (`Origin::Lodged`), not a new kind.
- **Watching a bot work** means calling `bot_mission_read` and
  `bot_message_read` again. Waits with progress stay zend's pattern.
- **One card for every backend.** The client sees the aggregator's card. Each
  backend's card describes it as a server of its own, which is what it is when
  called directly.
