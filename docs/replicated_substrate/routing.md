*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 5. Routing API traffic

### 5.1 Virtual connections under hyper

The socket multiplexes byte streams. Each stream is an `AsyncRead + AsyncWrite` that both
ends hand to the HTTP machinery they already run:

- **Member side.** `cluster::Member` yields an incoming `VirtualConn` for each `OPEN`,
  from whichever of its sockets the stream was opened on.
  `host::server` serves it exactly as the TLS entrance serves a TCP connection —
  `hyper_util::server::conn::auto::Builder::serve_connection_with_upgrades` over the
  same router (`host/src/cluster/serve.rs`, as `web/src/tls/tcp.rs` does) — inserting `ConnectInfo` with a synthetic
  peer and a `ClusterPeer { session }` extension. `Gateways` gains a variant that trusts
  `ClusterPeer` (`web/src/auth/gateways.rs`), so `x-tokera-*` headers are believed on
  connections carried by an admitted socket and nowhere new. The outer `web::Builder::router()` is what
  is served, so Host-based site dispatch, UI files, `/auth/*` and compression behave as
  on the TCP entrance.
- **Gateway side.** A `Route` keeps its configured `upstream` URL and gains an optional
  `cluster: <app>` (`web/src/config/site_routes.rs`). It is in clustered mode while that app
  has a ready member (§5.7). Then `proxy::forward` (`web/src/proxy.rs`) keeps its header
  rewriting, streaming and upgrade splice and swaps only its transport. Instead of the
  pooled TCP client (`web/src/upstream_tls.rs`), it:
  1. picks a member (§5.2);
  2. opens a stream to it;
  3. runs `hyper::client::conn::http1::handshake(...).with_upgrades()` over that stream.

  One request per stream. The stream lives on that gateway's socket to that member, so
  the response returns through the gateway that took the request.
- **Member-originated streams.** A member may `OPEN` towards the gateway (target: an
  app). The gateway serves that stream with its own router, which proxies it to
  `group:<target>` — the same path as a browser request. This is how zend reaches an
  agent (§11).

No handler, guard or extractor changes. SSE and NDJSON are response bodies; uploads are
request bodies; `/ws/logs` and `/ws/events` are upgrades on a stream — all carried by
the same frames.

The proxy stops forwarding `x-tokera-assertion` and the `Cookie` header to members: no
daemon reads the assertion (`npcd/src/identity.rs`), and it is a replayable
30-day session token (`docs/web_gateway_design.md` §5).

### 5.2 Every route declares its dispatch

`Api::route(path, min, method)` becomes `Api::route(path, min, dispatch, methods)`
(`host/src/guard.rs`), and `Guarded` gains `dispatch` and the methods it answers.
The handlers are built with `host::guard`'s `get`, `post`, `put`, `delete` and `patch`,
which record each method beside the handler — a `GET` answers `HEAD` too, as axum does —
so a read and a write of one path are two registrations, each with its own dispatch:
`GET /v1/world/:wid` goes `Any` and `PUT` `Best`. A mount (`nest_self_authenticating`)
names one dispatch for its path and everything under it.

A route also declares its **mirror mode** for certifying a new build: `Exact` with its
volatile fields, `Shape`, or `None` (§3.8). It defaults to `None`, so a route that writes
is never mirrored by omission.

And its **reach** (`Api::reach`, protocol 6): `Any`, the default, or `Draw` for a route
that draws a picture. The gateway reads a `Draw` route's body for the draw's
`width × height` (`cluster::dispatch::draw_area`) and places it only among the members
whose card reaches that many pixels (§5.3). A side the body leaves out is the draw's
default, 512. A JSON-RPC body is sized only when it calls `image_generate`, or
`image_edit` drawing with both sides named — an edit missing a side takes its picture's
shape, which only the member holding the picture knows.

The table a member sends in `ROUTES` is `declared(roles)` with these columns. The gateway
matches request paths against it with the same matcher axum uses (`matchit`).

| Dispatch | Picks |
|---|---|
| `Best` | the member with the most power per request in flight (§5.3) |
| `Sticky(key)` | the member holding `key`'s affinity; a key with none goes `Best` and takes it (§5.4) |
| `Owner(key)` | the member holding the lease for `key`: the world's authority for a world, the NPC-lease holder for a character (§9.6) |
| `Aggregate(merge)` | every admitted, ready member; responses combined (§5.5) |
| `Any` | round robin |
| `Ui` | the member that served the page this request belongs to (below) |

`key` is one of the following:

- `Path(param)`;
- `Header(name)`;
- `Body(field)`, a top-level JSON field read from a buffered request body of at most
  8 MiB;
- `Derived(name)`, a named key function in the `cluster` crate, computed from the
  buffered body.

**UI files come from one member per page load** — for a site that forwards its pages to
its members. The consoles' sites do not: the gateway serves their pages from its own
disk and forwards only `/v1` and `/ws` (`web/web.yaml`), so this rule never fires for
them. It governs a site whose `/` route is clustered. Members at the same build count
serve the same compiled-in pages, but two members of different builds do not, and a
page whose HTML came from one member and whose script came from another could break.
So:

- The member that serves a page's HTML is chosen round robin among ready members. The
  gateway answers with a cookie, `tokera_ui_<app> = <node>`, scoped to the site and to
  the life of the browser session.
- Every UI request carrying that cookie goes to that member while it is ready.
- If the member has left or is in fault mode, the request goes to a new member and the
  cookie is replaced. The page's existing build check (`checkBuild`,
  `zend/web/index/content.js`; `web/content/common/lib/build.js`) sees a
  different build id and reloads the page whole, from the new member.
- API requests ignore the cookie and route by their own dispatch.

A request may also carry `x-tokera-node: <node>` (admin only): it goes to that member
whatever the route declares. This is how the status page and the per-machine
instruments address one machine. A request that would only rather run on one machine
says so with `x-tokera-prefer-host: <host>`, which anyone may send
(`docs/static_placement.md` §3.2).

Routes by group (the full table is in each crate's `declared`):

| Routes | Dispatch |
|---|---|
| UI files (`/`, `/common/*`, `/brand/*`, every page and asset) | `Ui`: one member per page load (below) |
| `GET /v1/models`, `/v1/tools`, `/v1/schema/layers`, `/v1/me` | `Any` |
| zend `POST /v1/chat/completions` | `Sticky(Body("conv_id"))`, with `Header("x-tokera-conversation")` taking precedence — the zend GUI sends it so the gateway never buffers a chat body. A passthrough request carries no `conv_id`: its key is `Derived(passthrough)`, the conversation's opening — every system message, the client's tools, and each message before the first reply, length-prefixed under SHA-256 (`cluster::dispatch::conversation_key`). It is implemented once in the `cluster` crate, which the gateway links to route by it and zend links to name the conversation by it (`Transcript::key`), so the two cannot disagree |
| zend `/v1/conversations/:id*` | `Sticky(Path("id"))` |
| zend `/v1/conversations` (list), `/v1/repo_map`, `/v1/substrate/zend/*` reads | `Any` — replicated state |
| zend `/v1/substrate/zend/*` writes (retiring the system prompt, tombstoning a timeline, a projection probe) | `Best` |
| zend `/v1/substrate/zend/timeline/:tl/selection` | `Aggregate(FirstFound)` — in memory on whichever member last projected it |
| zend `/v1/substrate/zend/layer/:name/toggle` | `Aggregate(Envelope)` — each member's own kill switch. A maintenance pass is the `maintain` command (§12.4) |
| npcd `/v1/npc/:nid/*` | `Owner(Path("nid"))` |
| npcd `/v1/interaction/:ix*` | `Owner(Path("ix"))` — interaction ids are minted as `<nid>-<n>`, so the owner is in the id |
| npcd `/v1/world/:wid/*` live state (channel, posting, the internal `act` route), `/v1/pulse/operations*`, `/v1/pulse/missions*` | `Owner(Path("wid"))`, the world's authority (§9.2); a route among them that names no world goes `Best` |
| npcd `/v1/life/:who/*` | `Sticky(Path("who"))` — a generation and the job reporting on it stay on one member |
| npcd `/v1/simulate`, `/v1/generate/*`, `/v1/image/*`, `/v1/guest/image`, the effector mount `/v1/local/*` | `Best`; `/v1/image/generate` and `/v1/guest/image` reach `Draw` |
| npcd `/v1/npc/mcp` | `Owner(Derived(mcp_subject))`, reach `Draw`: a tool call goes to the holder of the bot, world or picture it names, and a draw among the members whose card reaches it |
| npcd authored reads (`/v1/world`, `/v1/personality`, `/v1/mind/*`, `/v1/npc` list, `/v1/me/profile*`, `/v1/life/catalog`) | `Any` |
| npcd authored writes | `Best` — they become VFS events (§10.3) |
| `/v1/status`, `/v1/telemetry`, `/v1/memory`, `/v1/phases`, `/v1/projections`, `/v1/layers`, `/v1/profile`, `/v1/substrate`, `/v1/tools/calibrate`, npcd `/v1/pulse`, `/v1/pulse/census`, `/v1/pulse/world`, `/v1/pulse/broadcast`, `/v1/pulse/announce`, `/v1/pulse/command-table`, `/v1/pulse/guardian`, `/v1/guest` | `Aggregate(Envelope)` — what each member holds or does for the characters it runs |
| `/ws/logs` | `Aggregate(Lines)` — one browser socket, every member's lines interleaved, each tagged with its node and host |
| `POST /v1/cluster/command/:name`, `GET /v1/cluster/command/job/:id`, `PUT /v1/cluster/quorum` | admin only; sent with `x-tokera-node` to one member, or once per member for "all" (§12.4) |
| npcd `/ws/events`, `/v1/commands` | `Any` |

### 5.3 Power and idle capacity

`CAPACITY` carries:

- **`power`**: the member's sustained aggregate decode rate — the peak of the last
  hour's `decode_tps` series the telemetry ring already keeps
  (`host/src/telemetry/ring.rs`). Until the member has decoded, its power is its
  VRAM total in MiB divided by 100: a ranking of last resort that a single measurement
  replaces.
- **`idle`**: the scheduler can admit now — a free slot and a prefill backlog under its
  budget (`slots`, `budget`, `used` in the wave rows, `host/src/endpoints/waves.rs`).
- **`guest_reach`** (protocol 6): the side of the largest square its card draws, as its
  engine states it from the card's size (`candle_conversation::guest::reach`: 16 GB
  draws 512², 24 GB 1024², 32 GB and up 2048²) — an area, so any shape of as many pixels.
  Zero until its engine has stated it.

**A draw is placed only where it is reached.** For a route of reach `Draw` (§5.2), every
choice below — `Best`, a sticky or owner key nobody holds, a canary's share — is made
among the members whose `guest_reach²` holds the draw's pixels. When none does, it is
made among those that reach furthest: the member's own refusal (`beyond_reach`, naming
its reach) then tells the caller the largest draw the app serves, in the shape that
route answers in. A key's holder keeps the key whatever its reach, and refuses a draw
its card cannot hold the same way.

The gateway adds what no `CAPACITY` can say in time: **`in_flight`**, the requests it
has handed each member and the member is still answering. A request routed `Best`,
sticky or owner is counted at the pick — in the same hold of the registry, so two picks
at once each see the other — and until the last byte of its answer: a chat streams for
as long as it decodes. An upgraded connection is a session, not a request, and is not
counted. A member's draws are counted the same way.

**`Best` places by the machine table, not by these figures** (`docs/static_placement.md`):
a unit of the model's apps fills each machine to its `min` in rank order, then goes
round to each one's `max`, then waits at the gateway; a draw goes to a card that is
not drawing, one with nothing in flight first, then by the machine's picture
preference; a unit of an app that runs no model goes to the member with the fewest
requests in flight. `power`, `idle` and the learned rates `CAPACITY` also carries
(`prefill_tok_s`, `decode_step_next_us`, `decode_step_wide_us`, `prefill_tok_s_wide`)
are shown on the status page, and a member's own admission uses its rates; placement
reads none of them. Agents rank by idle cores (§11.3).

### 5.4 Affinity is a claim the member holds

Active-active gateways cannot each keep a private affinity table, because two of them
would send one conversation to two writers. So affinity is held by members, as
**claims**, and every gateway routes by what it is told.

**Taking a claim.**

1. A gateway that knows no claim for a sticky key routes the request `Best` (§5.3).
2. The member checks its own view of claims. If no live claim exists for the key, it
   takes one before serving: `CLAIM { key, epoch }`.
3. It announces the claim on every cluster it has joined.
4. Each gateway keeps the claims it hears and relays them to the app's other members,
   like events. A member admitted later is sent the gateway's claim table in `ADMIT`,
   so every member holds the full table.

**The epoch is `(ms, node)`.**

- `ms` is `max(now_ms, the highest ms this member has seen in any epoch for the key + 1)`.
  So a successor's epoch is above its predecessor's whatever the two machines' clocks
  say. A clock that runs slow cannot make a legitimate takeover sort before the holder
  it replaced.
- `node` breaks the last tie.

What a cut-off member wrote is ordered by its generation (§6.7), which comes before the
epoch in the stamp, so the epoch does not need to say whether a claim was taken cut off.

**Routing by a claim.**

- A gateway routes a key to its claim holder whenever that member is connected to it.
- When the holder is not connected to this gateway, the request goes `Best`. The member
  it reaches knows the claim from its relayed copy and answers `409` naming the holder
  in `x-tokera-holder`.
  The gateway answers the browser `503` with `Retry-After`, because the holder is
  reachable only through another cluster and the next attempt may land on one.

**When a claim ends.** A claim lives while its holder is a member of at least one
cluster, as seen in `MEMBERS`, and either:

- has served the key within the idle timeout (10 minutes, `--cluster-affinity-idle`) —
  npcd and the agent, whose work outlives the request that started it; or
- **is still in use**, for an app whose claims follow use (zend,
  `docs/cooperative_admission.md` §2.2): a request uses its claim until its response
  ends, a turn until its last record is written, and the claim goes with its last use,
  so a conversation's next turn is placed afresh.

Either way the holder releases it with `UNCLAIM { key, through }`, where `through` is
its own `oseq` at release. A gateway sends the key's next request only to a member that
already holds those records (§2.2 there), and the member that releases forgets what it
kept of the key in memory.

**A member holds every record it wrote itself.** The next holder may be the member
that released — drained for an install and back under the same node — and its wait for
`through` is then on its own origin. That is answered from what it has written
(`Replicator::applied_through`), never from the applied set's unbroken run, which stops
at the first gap a purge left (§7.8) and would hold the wait below `through` for ever:
on 2026-11-01 WhiteWorld's npcd, the only one in its group, came back from an install
and ran no world for as long as it was up.

**Only the holder releases a claim, and a gateway keeps one until it does** — through
the holder's sessions ending, reconnecting, or being replaced. A gateway never makes up
an `UNCLAIM` on a member's behalf: it does not know the key's last record, it cannot tell
a member that reconnected still holding its claims from one that restarted, and a release
it sent between a reconnect and the member's re-announced `CLAIM` would let a peer take
the key at a higher epoch from a holder still serving it. These rules keep the table true
instead:

- **A session is replaced in one step** (`Hub::decide`). Under the guard its `ADMIT`'s
  claim table is read under, the node's standing session is marked replaced, and from then
  what brings that table up to date — a relayed `CLAIM` or `UNCLAIM`, a `PLAN` — is kept
  for the new session as well as sent to the standing one (`Pending`), and handed to the
  new socket under the guard that puts it in place, before anything relayed after. So
  nothing falls between the table the new session was sent and the socket it is reached
  on, and no claim of the node's own lands after the table was built. A request or a
  one-time reply is not kept: it goes to whichever socket is the node's current one when
  it is sent, and a request to a replaced process fails over by its requester's own retry.
  The `ADMIT` must be sent within `ADMIT_SEND`, 10 s, and the relays kept are bounded at
  `PENDING_CAP`; past it the admission fails, and the member dials again.
- **One admission of a node is pending at a time, and it completes first.** A `HELLO` of
  the node while one is pending — past its proof, and bounded by `ADMIT_SEND` — is refused
  `4429` rather than taking its place, so two overlapping dials cannot unseat each other in
  turn and neither ever land: the pending one is taken or undone in moments, and the other
  dials again into a node with none pending. Only the pending session's own `run` or
  failure touches the replacement — its failure through a guard armed from the moment the
  admission is decided, which undoes it however the serve task ends before `run` takes it,
  a panic or a dropped task included. Undone, the node's admitted session is the one it
  would have replaced again, while that one's socket still stands, so a group of one keeps
  its model lock through a redial that failed; a floor the admission set is lifted, so a
  member never admitted holds no one below it out; and a lock that clears because the app
  is left with no session is logged as one cleared at a session's end is. A breach of the
  invariant met while undoing is logged, never a second panic in a guard already
  unwinding one. A pending still standing past
  `PENDING_OVERDUE` (`ADMIT_SEND` and 5 s) breaks that invariant — only a task never polled
  again leaves one — and each `HELLO` refused for it says so in the log; it is never taken
  over. An admission not taken — refused so, or overflowed — is closed `4429`, and its
  member dials again: never `4409`, which would stop that dial loop for good though nothing
  displaced it. A member's one dial loop per cluster tries that
  cluster's URLs in turn (`gateway.tokera.local`, then `gateway.tokera.com`), so it never
  dials one gateway twice at once.
- **A replaced session reports nothing of its node's state.** What it sends that is
  written into the node's own entries — `CLAIM`, `UNCLAIM`, `CAPACITY`, `ROUTES`,
  `COMPLETE`, `COORD`, `ACK`, `BUILD_OFFER`, `BUILD_HAVE` — is not applied, checked against
  a flag on the session itself, under the guard each is applied under: a process still
  running says it again on its new session, and one that restarted holds nothing it said.
  While the replacement is pending such a report is held back, each kind kept to what it
  last said — the latest `CAPACITY`, `ROUTES`, `COORD` and `ACK`, each build's offer and
  holding with every artifact they named, every key reported complete, each key's net
  claim — so however long the handshake none of what it ended at is lost. If the handshake
  fails it is applied after all, in the order each kept report arrived (a key's `UNCLAIM`
  before the `COMPLETE` that followed it, still when the same release is sent again after;
  a `CAPACITY` before a later `ACK`), under the very
  guard that undoes the replacement, before anything the session sends after — unless the
  standing session has left meanwhile, which takes what it reported with it. A report is
  checked and decoded as it arrives, held back or not, and kept decoded: a claim naming another node, or a `ROUTES` or
  `COORD` that does not decode, closes the socket `4400` then. Requests routed on and
  one-time replies and offers — catch-ups and their answers, a resync's `HAVE`, votes,
  build chunks — still pass: a process still running sends each once, and a peer awaits
  it.
- **A member takes in no claim of its own node at an epoch it does not hold**
  (`MemberClaims::of_own_node`), **and releases none for a key it holds.** `ADMIT`'s table
  may name this node for a key its process holds nothing of — its previous process's
  claim, after a restart, or one it let go on a socket that died before the gateway heard.
  The member is that claim's holder, so it releases it, at that epoch, with `UNCLAIM { key,
  epoch, through }` on the new socket, through the key's own last record as any release is.
  For a key it holds at another epoch, nothing is released — a release of a key it still
  serves would let a peer take it — and its re-announce corrects the table: an epoch below
  the held one is superseded by it, and above it the key is claimed again here, above that
  epoch, and that claim is announced on every gateway the member has joined, each of which
  still names the epoch before — at once; the gateway that sent the `ADMIT` hears it with
  the member's re-announce. A member upgrading claims nothing again: it keeps the key at the
  epoch it holds, and sends no re-announce, so a gateway may go on naming it at another.
- **A node's release ends that node's claim at whatever epoch the table names it**
  (`Claims::unclaim`, at the gateway and at every member alike). The node is the one that
  knows it no longer holds the key; its claims' epochs only rise, and each socket carries
  its releases ahead of any later claim, so no release can end a claim it made after. A
  table naming an epoch of the node's other than the one it releases at — one it claimed
  again above, or one below that its re-announce never superseded there, as when it was
  upgrading — would otherwise keep the claim for good, routing the key to a member that
  serves nothing of it. Another node's claim is left as it is. The gateway relays an
  `UNCLAIM` only when it let a claim go, so a release that matched nothing reaches no
  peer's hooks.
- **Only a node's own claims come from it.** A `CLAIM` or `UNCLAIM` whose epoch names
  another node is a protocol violation, closed `4400`. No gateway relays a node its own
  claims.

A gateway's table names a holder that has left — every one of its sessions over — until
that holder returns and releases or re-announces it, and the Claims block marks it
`(left)`. Routing and the plan consult only members present, so such an entry sends no
request to the departed holder and makes no card busy. **Each key it held is placed as
released by it meanwhile** (`Registry::leave`): its next request goes among the members
holding the holder's records through the highest of its own the gateway heard
(`docs/cooperative_admission.md` §2.4), as after a release, not to whichever member places
first. That is a hint for this gateway's placement alone: nothing is relayed and no claim
changes. As the key's current holder, its hint replaces any earlier release of the key but
this same one — by it, through these records — which keeps the members known to hold it
complete; the holder's own release, when it comes, replaces it in turn.

A holder that left every cluster loses it without an `UNCLAIM`:

- "Every cluster" is as the member taking over sees it, through the gateways it is
  joined to.
- The gateways are independent, so two members joined to different gateways can
  disagree. The former holder then keeps writing while its successor writes too, and
  the cost when they meet is a reload on the members whose turn order moves (§6.6).

**The epoch is written into the turns.** The member stamps its claim's epoch on the
turns it writes for that timeline (§6.6). A later claim has a later epoch, so the turns
of a former holder that was partitioned and kept writing are ordered before its
successor's.

**Taking over is placed among the members that hold the previous holder's records.**

- The gateway keeps each key's last release (who, through which `oseq`) and the members
  that reported the key `COMPLETE` since, and sends the key's next request only among the
  members holding the releaser's records through `through`
  (`docs/cooperative_admission.md` §2.2). The member that takes over is therefore
  already current; a request is never held on a catch-up.
- A member serves a request behind the records the gateway relayed ahead of it: it
  waits for those to be applied, at most `APPLY_WAIT` (10 s, `cluster/src/member/app.rs`),
  and then serves it, logging that the records were not yet applied.
- When the holder vanished without releasing, the gateway places the key as released
  by it through the highest `oseq` it heard (`Registry::leave`). What the holder's
  sender-side retransmit had not yet delivered arrives when the holder returns (§6.3),
  and takes its place by stamp (§6.6).

*Replaced design:* a member that took over held the request until a catch-up's `DONE`
arrived, bounded at 30 s, then answered `503` with `Retry-After`. Placement among the
members that already hold the records replaced the hold, so no request waits on a
catch-up.

**Two first claims made at the same moment through two gateways** can only happen if one
client sends a conversation's first message to both. Both claims are then live, and the
higher epoch keeps the key. The other member sees the winning `CLAIM` relayed to it and
releases its own. Both first turns stay in the conversation, ordered by stamp (§6.6).

### 5.5 Aggregates

`Aggregate(Envelope)` fans the request out to every ready member with a 3 s deadline
each and answers:

```json
{ "members": [ { "node": "3f…", "host": ".5", "build": 4815, "status": 200, "body": { … } },
               { "node": "a0…", "host": ".6", "build": 4815, "status": 504, "error": "deadline" } ] }
```

with `x-tokera-aggregate: 1`. The consoles read it through
`web/content/common/lib/aggregate.js`, which takes a process's own answer as it is:

- **the loading screens and build checks** (`memberStatus`) — the status of a member
  ready for the tenant, since the gateway sends the console's requests to ready members;
  until one is, the first member that answered; with none, "connecting";
- **zend's telemetry page** (`pick`) — the cluster as a whole from the fused `cluster`
  body, or one member, chosen from a member picker shown when more than one answered;
- **the substrate overview** (`memberWith`) — the first member that holds the tenant's
  line;
- **the npcd console's instruments** — the one member's answer, as npcd's group has one
  member (§16, item 19).

`/v1/status` aggregated also carries a `group` block — floor, model lock, member count —
that the gateway adds. An answer that declares how it adds up across members (`fuse`:
`/v1/telemetry`, `/v1/phases`) is also answered fused, as `cluster`, so a console draws
the cluster as it draws one member (`docs/performance_series.md` §3). `FirstFound`
returns the first `2xx` body unwrapped.

An aggregate covers the members connected to the gateway that took the request. With
every member joined to every cluster, that is all of them. The envelope lists the
members it reached, so a partial view reads as partial.

### 5.6 When a member's socket drops

A gateway that loses a member's socket fails every HTTP exchange riding on it at once.
It never leaves one hanging, never completes one as if it had succeeded, and never
replays one on another member.

- **No response head yet:** the browser gets the gateway's `503 upstream_unavailable`
  with `Retry-After` (`web/src/errors.rs`), the same retryable page or JSON as a
  dead upstream today.
- **Response in progress** (SSE, NDJSON, a download): the gateway aborts the response
  body with an error rather than ending it. Over HTTP/1.1 the connection closes without
  the terminating chunk; over HTTP/2 and HTTP/3 the stream is reset. The client sees a
  truncated response, never a short one that looks complete. zend's GUI already treats
  that as a cue to reattach to `/live` (`zend/web/index/actions.js`). The reattach is
  routed by the claim, which outlives the socket because the member is still joined to
  its other clusters.
- **A tunnelled WebSocket** (`/ws/logs`, `/ws/events`): closed with `1011`, and the
  browser's own reconnect loop takes over (`web/content/common/lib/ws.js`).
- **Member-originated streams** (an agent job, §11) fail the same way in the other
  direction. The calling tool reports the job as failed with the reason, and does not
  retry it.

When the dropped socket was the app's last ready member on this gateway, the app falls
back to its configured upstream (§5.7). Requests that arrive after that go there.
Requests that were in flight on the socket still fail as above; they are never moved
across.

On the member, the dropped socket resets every virtual connection it carried. Handlers
see a disconnected client, which they already handle: a zend turn runs on to completion
(`zend/src/session/inference_stream/stream_turn.rs`). The member reconnects that socket alone (§3.2). Its
other clusters carry on.

### 5.7 Dumb mode and clustered mode

The gateway keeps its configured upstreams. Each app is in one of three modes, on each
gateway independently:

| Mode | When | Routes to |
|---|---|---|
| **Dumb** | the app has no member admitted on this gateway | the route's configured `upstream` URL, exactly as today (§1.1): one fixed daemon, passive backoff, IP-trusted identity headers |
| **Loading** | members are admitted and none is ready | the member that joined first, as below |
| **Clustered** | the app has at least one ready member here (§7.2) | members only, by each route's dispatch (§5.2); the configured URL is ignored |

```yaml
# web.yaml — the zend site's route keeps its upstream and names its app
api:
  - { prefix: /, upstream: "https://192.168.1.2:8444", self_signed: true, cluster: zend }
```

**Switching to clustered** happens when the first member of the app becomes ready.
Requests already in flight to the configured upstream finish there. New requests go to
members. A route with no `cluster:` key never switches.

**Reverting to dumb** happens when the app's last ready member on this gateway leaves:
its sockets close, it is closed 4410, or it falls behind and stops being ready. New
requests go to the configured upstream again. In-flight requests on the lost sockets
fail as §5.6 says.

**While every member is loading, the first of them to join answers.** With members
admitted and none ready, every request for the app goes to the member that joined
this gateway first — the lowest admission session among those not ready
(`Registry::standing_by`) — and that member serves it itself. Its loading page shows
where the app's page would, and its own endpoints answer what the app's pages read
while it is down: `/v1/telemetry` and the other performance readings, `/v1/agents`.
The gateway's reconnecting page (`503` with `Retry-After`, `route::restarting`) is
the answer only when no admitted member is left to take a request. One member is
chosen, not each in turn, so a page and the calls it makes all see the same startup:
a reader watches one member's progress rather than cards from several. The status
page names that state **loading** rather than dumb (`status::mode_name`). The
configured upstream serves only while no member is admitted at all.

**The configured upstream gets nothing special in clustered mode.** It is often the
same daemon as one of the members, for example zend on `.5`. While the app is
clustered, the gateway sends it traffic only through its socket, if it has one. Its
direct listener stays up and behaves as §5.8 says.

**A gateway with no members at all** is today's gateway, with the same table, the same
backoff and the same error pages. Adding clustering to a deployment changes nothing
until a member joins. Removing every member puts it back.

Mode is per app and per gateway. One gateway can run zend clustered and npcd dumb.
Two active-active gateways agree on an app's mode whenever every member is joined to
both.

### 5.8 The member's own listener: forward up when joined, serve when cut off

A member keeps its own HTTP server: the `--host`/`--port` listener and the
`--tls-port` entrance (`host/src/server.rs`). What it does with a request
depends, per app, on whether the member is joined:

| Member state for the app | A request arriving on the member's own listener |
|---|---|
| **Joined**: at least one of the app's sockets is admitted and ready (§7.2) | is **forwarded up** to a gateway and answered from wherever the cluster routes it |
| **Rejoining** or **reloading**: admitted, catching up and taking its generation (§6.7), or rebuilding its substrate (§6.6) | is answered **`503` with `Retry-After`**; the member serves nothing while its turn order may still move. A rejoin that cannot reach a quorum stays cut off instead (§6.7) |
| **Upgrading** (§3.5) | is answered `503` with `Retry-After`, naming the build it is installing |
| **A local build**, joined or not (§3.10) | is **served locally**, so whoever reaches the machine directly tests its work-in-progress |
| **Cut off**: no admitted socket for the app | is **served locally**, exactly as a standalone daemon serves it today |
| **Any state, for a request the gateway sent here in dumb mode** | is **served locally**, never forwarded (below) |

**A request a gateway routed here in dumb mode is never forwarded back up.** In dumb
mode a gateway proxies to the route's configured URL (§5.7), which is often this very
listener. Forwarding that request up would send it back to the same gateway, which would
send it here again, without end.

- So a gateway marks every request it proxies to a configured upstream with
  `x-tokera-hop: dumb`.
- A listener serves a marked request itself, whatever its state.
- The listener believes the mark only from an allowlisted gateway IP, as it believes
  every `x-tokera-*` header (§1.2). A client cannot set it to bypass the cluster.

**A daemon started without a reachable cluster serves locally.** At startup it dials
every `--cluster` (§7.6). It does not wait on the loading page for one to answer:

- once every cluster has failed one attempt, or has been dialling for 10 s, it is cut
  off and serves locally;
- it keeps dialling in the background, and its first ready socket makes it rejoin
  (§6.7).

A laptop started off the network therefore works at once. A refusal that stops
reconnecting (4410, 4426) still leaves it on its loading
page with the reason, because those say the build itself is wrong.

**Forwarding up.**

- The member opens a stream to a gateway, target = its own app (§5.1). It deals these
  round robin across its admitted sockets, as it deals events (§6.3).
- It writes the request onto the stream with the identity it resolved on its own
  listener, from IP-trusted `x-tokera-*` headers or `--local-signin`.
- The gateway believes identity headers on a member-originated stream, because the
  socket is authenticated (§13.2). It routes the request by dispatch and claims (§5.2,
  §5.4), exactly like a browser request.
- The response streams back down the same stream and out of the member's listener.
  SSE, NDJSON, uploads and WebSocket upgrades work as on any stream.
- The cluster may route the request straight back to this member, for example because
  it holds the conversation's claim. It then arrives on the socket and is served there.
  A request that arrived on a socket is always served, never forwarded, so nothing loops.

**One route never forwards: `GET /v1/status`.** It always answers for this machine,
`cluster` block included (§7.6), so a health check keeps meaning "is this daemon up".
The gateway's aggregate is where the group's status lives.

**The switch is per request, at arrival.**

- A request already being served locally when the member joins finishes locally.
- A request already forwarded when the member's last socket drops fails, as §5.6 says
  for the gateway side, and the client retries locally.
- The app's state flips the moment its first socket becomes ready, and again the moment
  its last one drops.

**What this buys.** A member cut off from every cluster carries on working, for whoever
can reach it directly. That includes a laptop off the LAN, or a LAN machine whose
internet link is down. It writes to its own substrate as it always has, and its own
events wait as *detached* and unsent (§6.3, §6.7). When a socket comes back, §6.7's
rejoin runs:

1. Its catch-up runs first (§7.2), so it gets what the group did, all of it placed
   before what it did itself.
2. Its detached events take their fixed generation and go up, so the group gets what it
   did while away, placed after the group's own.
3. Once ready, its listener forwards up again, and the bigger cluster carries its load
   with it.

**Claims and leases while cut off.**

- **zend.** A cut-off member serves every request locally, including conversations
  whose claim another member held when it lost contact. Before writing, it takes a
  local claim on each key it serves (§5.4), and announces those claims when it rejoins.
  If the group wrote to the same conversation meanwhile, both sides' turns stay: the
  group's first, the cut-off member's after (§6.6–§6.7).
- **npcd.** A cut-off member switches its worlds to disconnected mode (§9.4). Its own
  characters, those whose NPC lease it holds, carry on in a local world that is never
  persisted and is scrapped on reconnect. Their memories persist as detached events.
  Characters leased elsewhere are not run here. Their routes answer `503` while cut
  off.

### 5.9 Consensus: Paxos among the members

Some decisions must be made **once, by the group**: which member is a world's authority
(§9.2), and group-wide values every member must agree on. They are decided by Paxos
among the members of the app.

**Who does what.**

- **The members are the acceptors and the proposers.** Each keeps its acceptor state in
  its own substrate, so these are durable acceptors in the classic sense.
- **The gateways carry the vote, and one of them breaks a tie.** They relay Paxos
  frames between the members of the app, as they relay events. The gateway with the
  lowest node id is also an acceptor: a `PREPARE` or `PROPOSE` that arrives on a
  member's socket is answered on that socket, with the tie-break flag. Its journal is
  `gateway-votes` beside the group key, the same layout as a member's `substrate/VOTES`,
  and a restart resumes it, a lease it accepted counting for what is left of its
  recorded end and never a fresh term (see *Leases add a term*). A promise so flagged counts as one vote, and only when the
  group size is two — one member plus the gateway is a quorum of two, so zend and npcd
  keep deciding with one of two members down. It does not count in a larger group: a
  quorum of two is also three members' majority, and one member plus a gateway must not
  decide while the other two can. A gateway with peers does not vote until it has seen
  every configured peer's node id, and it remembers a peer after the link drops, so a
  higher id never votes while a lower one exists. A gateway with no peers is the voter
  at once. The gateway writes no decision record; the members do.

**The quorum is a majority of the largest group the app has had: `max_members`.**

- **Persisted in the substrate, not configured.** `max_members` is a keyed record,
  `cluster/max_members`, that replicates like any record. A member that sees more
  distinct ready members at once than the stored value, counted across every cluster it
  has joined, writes the higher number. No configuration file names the group's size,
  and every member, even one that has just restarted alone, knows the quorum from its
  own substrate.
- **The quorum is `⌊max_members / 2⌋ + 1`.** A member cut off from its peers cannot
  reach it on its own. That is what stops a partition's minority from deciding anything.
- **A proposer counts every ready member it sees as well.** Its quorum is a majority of
  `max_members` or of the ready members visible now, whichever is greater. The stored
  value rises only on the next once-a-second read, and a member arriving in a group
  still counted as one would otherwise make a majority of one with itself, in that
  second, and take a lease another member holds.
- **Raises and lowers resolve in any order.**
  - The value is the latest *set* by version stamp (§6.2), raised to the greatest raise
    stamped after it.
  - A raise is a max, so raises commute. A set is a stamped override, so the last set
    wins.
  - The result is the same in any arrival order (§6.5).
- **It can be lowered** by writing a smaller *set*:
  - `--cluster-quorum-max <n>` on the command line, written at startup;
  - `PUT /v1/cluster/quorum { max_members }`, admin only, from the status page or any
    member.

  Lowering is for retiring machines for good, and for a deployment that knowingly
  accepts less safety: for example two members that should keep electing when either
  is down.
- **It is lowered by itself when the group stays short**
  (`cluster/src/replicate/quorum_governor.rs`). A member left with fewer ready members
  than `max_members` — a laptop gone off the network, a machine retired without a
  *set* — would otherwise leave the rest unable to decide anything: no generation for a
  member that wrote cut off, no verdict, no rollout, no lease. Each member watches the
  ready members its gateways report:
  - after **5 minutes** short it **proposes** the lower value — `max(ready, 2)` — in its
    log and in `/v1/status` (`cluster.apps.<app>.replication.quorum.downgrade`, with how
    long the group has been short and how long until the write);
  - it **executes** — writes the *set* — as soon as no lease can be granted twice:
    - **down to two, through the voting gateway** (one cluster, and a reply flagged as
      the tie-break seen on its socket in the last 10 minutes): once the leases its own
      acceptor holds for members not ready have lapsed — at once with none, within a
      world lease's 30 s with one. The gateway answered every round, so it accepted
      every lease and decision the old group was asked for, and every quorum of the
      lowered group — two members, or one and the gateway — holds an acceptor that
      reports such a lease for its whole term;
    - **otherwise after 20 minutes** short, the longest term any lease is taken for
      (the upgrade install's, `READY_WITHIN` + 5 min). An absent member cannot renew
      without a quorum, so by then every lease it held has run out on every acceptor;
  - **never below two**, where the voting gateway's tie-break completes a majority,
    so one member and the gateway decide but a lone member never does;
  - **only from a member that sees the whole group**: joined, in no fault, not drained,
    and admitted and ready on every cluster it is configured for. A member cut off from
    a gateway sees part of the group, and lowering from a partial view would let both
    sides of a partition decide;
  - a member's return withdraws a proposal, and once it is seen ready again the usual
    *raise* puts the value back.

  A value the absent members accepted and never relayed to the rest can be lost by the
  lowering. With one gateway that is the tie-break acceptor for every round, every
  proposal reaches it, and a later round adopts what it accepted.

**Two primitives, one implementation** in the `cluster` crate, on the substrate:

| Primitive | Decides | Used for |
|---|---|---|
| **Lease** `(key, ttl)` | who holds `key` for a term, renewable and releasable | world authority (§9.2); installing a build, `upgrade/<app>` or a forced rollout's `upgrade/<app>/<i>` (§3.9, §3.11); any role exactly one member must play at a time |
| **Decide** `(key, value)` | one value for `key`, once; a later decision needs a new key, such as `key/2` | values the group must agree on: the generations minted at rejoins, `gen/<k>` (§6.7); certification verdicts, `certify/<app>/<count>-<hash>/<i>`, the latest `i` holding (§3.8); forced rollouts, `rollout/<app>/<n>` (§3.11); an app's rollout paused or resumed, `pause/<app>/<n>` (§12.4) |

Claims (§5.4) are *not* decided by Paxos. A sticky key is served by whoever routing sends
it to, and its races already resolve by stamp (§6.6), so it never pays a consensus
round.

**One round**, for one key, by a proposer:

1. **Prepare.** It sends `PREPARE { key, ballot }` to every member, through every cluster
   it has joined. A ballot is `(counter, node)`. A process's counter starts at the
   wall clock in milliseconds when it opened, and climbs one a retry from there, so
   no ballot a restarted member sends was sent by an earlier process of it.
   - An acceptor promises if the ballot is above every ballot it has promised for that
     key, and replies `PROMISE { key, ballot, accepted }`.
   - Otherwise it replies `NACK { key, promised }`.
   - A promise is durable before it is sent: the acceptor writes it and syncs it.
     Acceptor state is this member's own vote, so it is never replicated.
   - **It lives in a vote journal, not the redo log.** `substrate/VOTES` is preallocated
     at first open, 64 MiB of fixed-size slots, one per Paxos key, each holding the
     promised ballot and the accepted ballot and value. Each write is in place, and the
     file never grows, so a member can always vote, **even with its volume full**
     (§7.7).
     - A slot carries a checksum and a sequence number, and is written to alternate
       halves. A write torn by a crash leaves the previous vote readable, never a
       half-written one.
     - A key that has not been touched for one `ttl` past its last lease frees its slot.
     - A key whose decision has been written as a replicated record frees its slot
       too. The acceptor then answers for that key from the decision: a `PROMISE`
       carrying it as accepted at a ballot above every other, so every proposer
       adopts it, and a `NACK` for a proposal of anything else.
     - The layout (`cluster/src/consensus/votes/file.rs`): a slot is two 1 KiB halves,
       so 64 MiB holds 32,768 keys at once. A half is `magic "VOTE" · u64 seq · u16
       key_len · [128] key · promised ballot · u8 accepted · accepted ballot · u16
       value_len · [800] value · u64 lease_ends`, zero-padded, ending in a CRC-32 of
       the rest. A key is at most 128 bytes and a value at most 800. `lease_ends`, at
       byte 977, is the wall-clock time in Unix milliseconds at which this acceptor
       counts the accepted lease to end — zero when what is accepted is not a lease.
       It sits where the padding began, so every earlier field keeps its offset: a
       journal written before it existed opens with every promise and acceptance it
       holds, and its accepted leases read as having no recorded end, which re-arms
       them for their full term (below).
     - A value is `u8` tag then, for a decision, its bytes, or for a lease `u64
       holder · u64 ttl_ms`.
2. **Propose.** With promises from a quorum, it proposes the value of the highest-ballot
   accepted value among them, or its own if there is none, as `PROPOSE { key, ballot,
   value }`. Acceptors accept, durably, unless they have promised higher, and reply
   `ACCEPTED`.
3. **Decided.** With `ACCEPTED` from a quorum, the value is decided. The proposer writes it
   as a replicated record, so every member reads the decision from its substrate. The
   record is a `CustomObject` keyed `cluster/<key>` (`persistence/record/metadata.rs`), so it needs
   no new record type. Paxos guarantees one value per key, so two members that both
   write the decision write the same value; the key holds the greater stamp, which every
   member agrees on (§6.5).

**Leases add a term.** A lease value is `(holder, ttl)`.

- An acceptor treats an accepted lease as present only while its `ttl` runs, counted on
  its own monotonic clock from when it accepted. Its vote also records when that term
  ends by the wall clock, `lease_ends`: the wall clock at the acceptance plus `ttl`,
  rewritten by every acceptance, renewals included, and kept by every promise.
- The holder counts from when it sent `PREPARE`, and stops 2 s before the end, so it
  always stops before any acceptor would let another proposer in.
- A `PROMISE` carrying another member's unexpired lease stops a proposer, which routes
  to that holder instead. One carrying the proposer's *own* lease does not stop it, and
  that is renewal.
- `RELEASE { key, ballot, through }` makes acceptors drop the lease at once. Every
  member hears it, with the releasing member and how far its writes reach, so the next
  holder can wait for them (§9.6).
- **A lease is asked for again when the group grows.** One granted under a smaller
  quorum was accepted by a majority of the smaller group, and the members that joined
  since never saw it: a majority of the larger group made of them could grant it a
  second time. So a holder whose quorum rises above the one a held lease was last
  granted under renews that lease at once, and a majority of the group as it stands
  knows it (`replicate/lease.rs`, `reaffirm_leases`).
- Because the acceptors are durable, a restarting member resumes its promises from its
  substrate, and needs no sit-out period for decisions. **A lease it had accepted before
  the restart counts for what is left of it by the wall clock**
  (`cluster/src/consensus/rearm.rs`). Its monotonic clock began again and cannot say how
  much of the term had run, so the acceptor reads the wall clock at the restart and
  arms the lease for `lease_ends − now`, clamped to `[0, ttl]`:
  - **some left**: armed for exactly that. Every restart counts against the same
    recorded end, so restarts never extend a lease;
  - **none left**: not armed, so the key is free at once, and its slot is freed one
    `ttl` after the recorded end, as it would have been without the restart;
  - **the wall clock reads earlier than the acceptance** (`lease_ends − ttl`): it went
    back, the record says nothing of how long the lease has run, and the lease is armed
    for its full `ttl` from the restart, erring on the side of the holder;
  - **no end recorded** (`lease_ends = 0`, a vote written before votes carried one): the
    same full `ttl`. Dropping it would free, at this acceptor, a lease its holder may
    still count, and a restarted member and a restarted gateway are together a quorum
    of a group of two.

  A full `ttl` from every restart was the rule before, and it kept a dead lease alive:
  the gateway's tie-break acceptor restarts on every web deploy, each deploy re-armed
  `upgrade/zend` for its 20-minute term, and on 2026-10-31 a member asking for it was
  refused by the gateway's promise from 09:52 to ~10:02 after web restarted at
  09:42:09Z.

  **What this assumes.** Across a restart the wall clock moves forward by no more than
  the time that really passed, give or take the 2 s a holder stops before its
  acceptors (`HOLDER_MARGIN`). A forward step larger than that while an acceptor is
  down ends the lease early at that one acceptor; with a quorum of acceptors so
  stepped, another proposer could take a lease its holder still counts. A backward
  step is safe — it re-arms for at least what was left. Members and gateways keep NTP
  time, and the gateway measures each member's clock offset at admission (§3.4). While
  an acceptor runs, terms are counted on its monotonic clock alone; the wall clock is
  read only to record an end and to re-arm at a restart.
- **Every armed lease is on a status page.** A member's `/v1/status` lists the leases
  its acceptor counts in `cluster.apps.<app>.replication.leases`, and the gateway's
  `/gateway/status.json` those of its tie-break acceptor in `tiebreak_leases`: each as
  `{key, holder, remaining_s}` — the gateway's with its `app` beside the member's key —
  the key shown as UTF-8, the holder as its 16-hex node, the seconds left rounded up. A
  member whose round for an `upgrade/` lease comes back `LeaseBusy` logs one warning
  naming the key and the holder, once per change of holder, not on every retry
  (`replicate/busy_warnings.rs`); world leases are refused as a matter of course and
  stay quiet.

**Routing the frames.** Paxos frames are sent to every member of the app on every
cluster the proposer has joined. Replies carry `reply_to`, and the gateway delivers them
to the proposer alone (§4.3). Each member drops a frame it has already handled, keyed
`(kind, key, ballot, from)`, so a frame that reaches it through two clusters is handled
once. The memory has no time bound, which is why a ballot is never reused across a
restart: a member whose counter began at 1 in every process sent the same first ballot
for a key every time it asked for it again, and an acceptor that had seen it dropped it
unanswered. On BlackWorld (2026-12-22), alone with its gateway, ~950 folders a restart
went unleased and were left as another member's.

**Who proposes.** For a lease, the member that weighted rendezvous names (§9.5).
Rendezvous only keeps members from duelling over ballots; Paxos decides. For a decision,
whichever member needs it first.

**A proposer never asks for a lease its holder still holds.** While the member holding
it is in the group — known from its claim on the lease's key, which every member
receives with its admission before it may propose, or from a round that came back
`LeaseBusy` — the proposer waits for it to be handed over. Asking again would only raise
the ballot under the holder's renewals, back them off, and run a live holder's lease
out.

**Duelling proposers back off.** Two members whose views of the membership differ can
both think rendezvous names them, and out-ballot each other in turn. So a proposer that
receives a `NACK` waits a random time, drawn uniformly from 0 to the key's `ttl` capped
at a decision's 2 s, before preparing again with a ballot above the one that beat it.
One of them then completes a round while the other waits, and the other learns the
result from its next `PROMISE`. The cap matters for long leases: drawn over an
`upgrade/<app>` lease's term — minutes — two members asking for it together could both
sit out for minutes, and a duel is over in a round or two however long the lease.

- Only a promise *above* the round's ballot beats it. A `NACK` naming the round's own
  ballot answers one of the proposer's earlier rounds, delayed, from an acceptor that
  has since promised this one, and is ignored.
- A phase that gathers no quorum within 2 s backs off the same way: frames can be
  lost, and a round must not wait on them forever.
- A member that rendezvous stops naming for a key abandons its round for it, so it
  does not keep duelling the member that is named now. A lease it holds is unaffected;
  it runs out or is released.
- **A lease asked for again while its round runs starts nothing.** The round retries
  itself until it is held or a holder's promise stops it (`LeaseBusy`), so a second ask
  could only replace it with a higher ballot. The import lease's load asked once a
  second: each ask cancelled the member's own round before it could finish, and pushed
  the ballot up under the holder's renewals, so nobody held `git/<repo>` long enough to
  pull it and a joining member waited for good.

---

