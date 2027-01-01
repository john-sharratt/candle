# Replicated substrate: zend, npcd and agents as members of the gateway

**Status:** built in §15's order. Chunks 1–10 are built: substrate identity and
order-independent apply, the `cluster` crate's wire protocol, consensus, members behind
the gateway, live replication with catch-up and rejoin, operating the cluster —
fault mode, the maintenance commands, Ctrl-C draining first, `COORD` and the status
page — npcd worlds, agents and file state, builds (certification, distribution,
install, rollouts), and gateway peering with the migration of today's deployment.
**Scope:** a zend or npcd daemon started with
`--cluster https://<host or ip>` — and a new kind of member, the *agent*, a CPU machine
that runs command-line work inside repositories — dials that web gateway over one
WebSocket per app, proves it holds the estate's group key, and while connected *is* that
app's upstream there. `--cluster` may be given several times: each gateway is a
*cluster*, the clusters run active-active, and a member joined to all of them keeps
serving when any one fails. API traffic reaches a member over the socket it arrived on.
Every substrate record any member writes is relayed to every other member of the same
app. Events may arrive in any order: once a member has received them all, it holds the
same substrate whatever the order was. A sender re-sends what its gateway never
confirmed. A member that was away asks for what it missed. A restarted daemon also
offers what it holds. File-backed state moves into the substrate as VFS records and
reaches git through agents.

**Replication is substrate-only.** It lives in the persistence layer, the substrate's
indexes, the host's HTTP server and the gateway. It does not touch the hot path: the
scheduler, the projection assembler, the batched model, VRAM residency, and the code
that derives a turn's stream id. A remote record enters the substrate cold, and the
existing `elevate_to_hot` brings it to VRAM when a projection first reads it, exactly as
it does for a turn loaded from the local log.

§1 is the code as it stood when the design was written, with the files that hold each
thing now; it is what every later section answers to, and §15's chunks have since
replaced much of §1.3. §2 lists the decisions. §3–§13 are the design. §14 is the test plan, §15 the build
order, §16 what is still open, §17 the documents this changes. The long sections —
§3–§7, §9–§12, §14 and §15 — are appendix documents in `replicated_substrate/`, each
linked under its heading here and holding the section whole, its numbering unchanged,
so a reference to §3.5 reads in `replicated_substrate/membership.md`.

---

## 1. Where things stand

### 1.1 The gateway routes each site to one fixed URL

- One crate, three modes; the DMZ binary is the *gateway* mode
  (`docs/web_gateway_design.md` §1). It is axum 0.7 over hyper 1, with an HTTPS
  entrance on TCP and QUIC from one router (`TlsEntrance::serve` in `web/src/tls/mod.rs`).
- A route names exactly one upstream: `Upstream::Local | Url(String)`
  (`web/src/config/site_routes.rs`). There is no list of upstreams, no balancing, no
  stickiness in the configured routing (`web/src/proxy.rs`); a joined app's members replace
  the configured URL while they are ready (§5.7). The deployed table sends
  `bot.tokera.com` to `http://192.168.1.3:8081` and `code.tokera.com` to
  `https://192.168.1.2:8444` with `self_signed` (`web/web.yaml`).
- Health is passive: a backoff window per upstream URL string, 250 ms → 10 s, one probe
  let through when it expires (`web/src/health.rs`; defaults `d_backoff_initial` and
  `d_backoff_max` in `web/src/config/server_block.rs`). A transport
  failure is `503 upstream_unavailable` with a self-retrying page
  (`web/src/errors.rs`).
- The upstream client is HTTP/1.1 only (`web/src/upstream_tls.rs`), with no
  response timeout and no idle timeout on tunnels.
- WebSockets are *tunnelled*, never terminated: on a `101` the proxy splices the two
  upgraded connections with `copy_bidirectional` (`web/src/proxy.rs`). Only
  HTTP/1.1 carries them: QUIC strips `Upgrade` (`web/src/tls/quic.rs`) and h2
  extended CONNECT is not enabled.
- The gateway's own WebSocket *server* is the cluster endpoint (§3.1). The WebSocket
  *client* a member dials it with is `tokio-tungstenite` in the `cluster` and
  `cluster-dial` crates; `web` carries it as a production dependency for the endpoint.
- The gateway's telemetry is its status page at `/gateway` (§12) and the traffic counters
  it shows (`cluster/src/gateway/traffic.rs`): requests by dispatch class, streams open,
  the failures of the last hour. There is no per-request access log.
  `Health::report()` exists in `web/src/health.rs`.

### 1.2 Daemons only listen, and trust the gateway by source IP

- A daemon's server is the same `web::Builder`, with every route `upstream: local`
  (`host/src/server.rs`). The merged API router is one `axum::Router`
  (`merge_routes`, `host/src/run.rs`), a `tower::Service` that tests already
  drive with `oneshot` (`host/src/endpoints/mod.rs`); npcd even calls its own
  router in-process (`npcd/src/engine/runtime/device.rs`).
- Identity reaches a daemon as **unsigned** `x-tokera-*` headers
  (`web/src/auth/forwarded.rs`), believed only when the TCP peer is in the
  `Gateways` allowlist — loopback, the bind address, each `--gateway` IP
  (`web/src/auth/gateways.rs`, `web/src/server.rs`). There is
  deliberately no shared signing key (`docs/web_gateway_design.md` §5).
- What depends on a real connection: `ConnectInfo<SocketAddr>` (the identity strip,
  `LocalSignin`, npcd's `--log-identity`), the `SecureEntrance` extension, and hyper's
  `OnUpgrade` for the two WebSocket routes.
- Routes are registered through `Api::route(path, min: Role, MethodRouter)`
  (`host/src/guard.rs`), recorded as `Guarded { path, min, nested, methods, dispatch, … }`
  (`guard.rs`); `declared(roles)` returns the table with no state
  (`host/src/endpoints/mod.rs`, zend `zend/src/api/mod.rs`, npcd
  `npcd/src/tenant/mod.rs`).
- Streaming responses: zend chat SSE (`follow_sse` / `stream_sse` in `zend/src/api/chat.rs`), its reattach
  `GET /v1/conversations/:id/live`, upload progress SSE
  (`zend/src/api/files.rs`), npcd interaction SSE
  (`npcd/src/engine/mod.rs`), npcd NDJSON generation
  (`npcd/src/ndjson.rs`), and two WebSockets — `/ws/logs`
  (`host/src/endpoints/logs.rs`) and npcd's silent `/ws/events`
  (`npcd/src/engine/mod.rs`).
- A daemon learns a gateway's address only from `--cluster` (§3.1, §3.2); `--gateway <IP>` is
  an *inbound* trust list (`host/src/cli.rs`).

### 1.3 The redo log has no global record identity

*History: this section is the redo log as it stood when the design was written. Chunk 1 and §6 replaced much of it; it stays as the reason for those rules.*

- A record is a one-line JSON header (`type, payload_len, crc, format, stream_id,
  chunk_index, token_count`) and a payload, padded to 4 KiB
  (`candle-conversation/src/persistence/record/header.rs`). Twenty-nine types
  (`RecordType` in `persistence/record/mod.rs`). `encode_record` / `decode_record` are the one codec pair
  (`persistence/record/framing.rs`, `persistence/record/decode.rs`).
- A record's only identity is its header key plus its local `(SegmentId, offset)`
  (`persistence/segment.rs`), and every maintenance pass moves the offset.
- **Ids that two machines could mint identically:** `TimelineId` is
  `max(now_micros, last+1)` from a process-wide counter
  (`projection/ids.rs`), including for zend's passthrough conversations, which
  are found by a content key, not by an id (`zend/src/passthrough.rs`); `TurnIndex` is the timeline's `turns.len()`
  (`substrate/mod.rs`); the VFS `seq` is per timeline, continuing from the highest
  seen (`VfsIndex::next_seq` in `persistence/vfs/index.rs`, called from `persistence/vfs/writes.rs`); npcd interaction ids are
  `now_ms` + a counter (`npcd/src/engine/interaction.rs`).
- **A turn's stream id is recomputed, not stored.** `turn_stream_id(timeline,
  turn_index)` (`persistence/content_hash.rs`) is derived from the decl at many
  production call sites: cold load, restore, scheduler and projection. No
  record holds it (`persistence/streams.rs`, `persistence/resume/recover.rs`,
  `substrate/stream_index.rs`).
- **Checksums are weak and partial.** A `Chunk` record's `crc` is a Fletcher-32 over
  `kv_bytes` only, and the metadata (formats, palettes, scales) is covered by nothing
  (`persistence/record/crc.rs`, `persistence/record/chunk.rs`). Every other record carries a CRC-32. No stronger
  per-record digest exists.
- **K/V is not bit-identical across machines.** The int8 path, the expert format and the
  KV threshold row are chosen per card (`candle-core/src/quantized/mod.rs`;
  `candle-nn/src/kv_cache/chunked/sampled_selection/params/mod.rs`). Batch
  composition changes summation order. So two members prefilling the same section write
  different bytes, each valid.
- **`adopt_turn` needs the source turn hot, and duplicates its K/V on disk.** It reads
  the source's resident K/V or refuses (`adopt_turn` in `projection/resolver/turn_log.rs`). The new
  turn's residence is cold-written later under the new stream as fresh `Chunk` records
  (`substrate/`; `persistence/thread/mod.rs`). Only in VRAM are the chunks
  shared.
- **Ids that already travel:** a zend dialogue timeline is
  `hash_bytes(conv_id)` — the same on every machine (`zend/src/session/timeline_ids.rs`),
  and `conv_id` is a browser-minted UUID (`zend/web/index/actions.js`); section stream
  ids are content-addressed (`persistence/content_hash.rs`); `CustomObject`
  ids hash their key (`persistence/record/metadata.rs`); `npc_id` is SHA-256 over
  `(sub, name, now_ms, salt)` (`npcd/src/npcs/cast.rs`).
- **Turns are not created by records.** `apply_walker_entry` replays a record into the
  substrate's *indexes* (`substrate/loading.rs`) and already runs against a live
  substrate after `compact()` (`persistence/compacting.rs`), but a turn entry and its
  residence are created only by `restore_turn` (`substrate/loading.rs`) during whole-log reconstruction
  (`projection/resolver/log_reconstruct.rs`) or by the local seal path (`append_migrated`).
- **Runtime appends have two choke points** under the persistence mutex:
  `append_record` and `append_recurrent_parts` (`persistence/appends.rs`), both
  reaching `account_appended`. Maintenance relocates verbatim through
  `append_raw_record` and re-emits resident metadata through
  `append_record`; full `compact()` writes a
  scratch file of its own (`persistence/compacting.rs`).
- One writer per substrate directory, enforced by an OS lock on `substrate/LOCK`
  (`persistence/writer_lock.rs`).
- Sizes: a `Chunk` record is ~165 KB (one layer × one 32-token block,
  `persistence/mod.rs`); a recurrent `Snapshot` is ~63–65 MB per turn seal on
  the prescribed hybrid model (`persistence/writer.rs`); a long conversation's K/V
  is on the order of 1 GB (`npcd/src/engine/mind/`).
- **Applying a record is idempotent, but not order-independent.** Replaying the same
  record twice changes nothing, but two records for one key end in whichever was applied
  last. The log has always been replayed in its own append order, and the code relies
  on that:
  - Nearly every apply overwrites, so the last one applied wins. That covers
    `StreamDecl`, `Chunk` and `Tokens` locations, `Snapshot` and its empty-payload
    retraction, `BranchCheckpoint`, `ConvState`, `TreeMetadata`, `DebugId`,
    `CustomObject`, `Distilled`, `ProjectionEvents`, `WideQSig`, `TurnIndexPage`
    (`substrate/apply_records.rs`). `Commit` overwrites rather than taking the
    max. `Label` merges per field, last wins per field.
  - `TreeMetadata`, `DebugId` and `TurnCoupling` are **dropped silently** when their
    timeline is not registered yet, and nothing re-applies them later. Only `Label` and `ConvState` are stashed.
  - The walk at open is a single pass in append order (`persistence/walker.rs`),
    so a record logged before its parent is lost for good.
  - **Section tombstones carry no generation.** A `PromptSection` decl lifts the
    tombstone, and old-generation records applied after it come back
    (`substrate/marking_dead.rs`; `persistence/record/mod.rs`;
    `persistence/relocation_watch.rs`).
  - **A timeline tombstone is never undone, but it is not enforced at apply.** Later
    records still register and index the timeline, and a later `Snapshot` is re-inserted
    (`substrate/apply_records.rs`). Compaction does not re-emit timeline tombstones
    (`persistence/compacting.rs`), so after a compaction nothing would stop a
    late record bringing the timeline back.
  - **VFS events are keyed `(timeline, seq)`** with a locally allocated `seq`, so two
    writers collide (`persistence/vfs/index.rs`).
  - **A turn is rebuilt only when every chunk is present.** With some chunks it is
    `Corrupt` (`persistence/resume/`), and the corrupt-turn policy can
    tombstone the timeline (`projection/resolver/`). `Commit` is never
    checked against the chunks.

  §6.5 replaces these with rules under which the order does not matter.

### 1.4 Some state lives in files, not the log

| State | Where | Written by |
|---|---|---|
| zend chat uploads | `<workspace>/substrate/conv-files/` (`zend/src/legacy_uploads.rs`) | `POST /v1/conversations/:id/files` |
| npcd worlds, personalities | `<mind>/worlds/`, `<mind>/personalities/` (`npcd/src/tenant/tenant_start.rs`) | admin `PUT`, `Registry::put` (`npcd/src/registry/mod.rs`) |
| npcd mind corpus | `<mind>/layers/…` (`npcd/src/mind/address.rs`) | admin `PUT /v1/mind/entry`; bench commits (`npcd/src/sim/bench.rs`) |
| npcd maps | `<mind>/map/<world>/` (`npcd/src/engine/runtime/load.rs`) | `/v1/local/reshape/:world` (`npcd/src/world/mapstore.rs`) |
| npcd accounts, images, device tokens | `<data>/accounts/`, `<data>/images/`, `<data>/tokens/` (`npcd/src/tenant/tenant_start.rs`, `npcd/src/images.rs`) | account upsert, portrait upload |

zend's *repository* edits already live in the substrate: a conversation's file store is
a chain of deltas per path over a pinned base commit, mirrored as `VfsEvent` /
`VfsTombstone` records scoped to the timeline (`docs/zend_vfs_events.md`, built). It
reaches git only through the `git_commit` / `git_merge` tools, which build the commit as
objects and push it to `origin` under a lease (`zend-vfs/src/work/commit.rs`,
`zend-vfs/src/remote/push.rs`). npcd has a git-*like* bench over the mind folder whose
commit writes straight to disk (`npcd/src/sim/bench.rs`); it runs no git
(`docs/the_effector.md`).

### 1.5 Execution on the zend host, and agents

`run_command` runs one allow-listed program in a borrowed checkout on the zend host
(`zend-vfs/src/sandbox/mod.rs`; the allow-list is `PROGRAMS` in
`zend-vfs/src/sandbox/programs.rs`). Agents (§11, the `agent` crate) are the cluster's
execution members, built as the `agent/` crate (`tokera-agent`, or the same agent run in
process by `motherd --agent`). `docs/zend_workspace_execution.md` §7–§8 records which
parts of its first design, a build agent leased per tool session, stand, which §11 here
replaced (no lease: a run is a job posted to an agent), and which are not built.

### 1.6 Build identity has no order

`/v1/status.build` is a 16-hex SHA-256 over the version string and every compiled-in UI
file (`host::ui::build_id`). It changes with the UI a binary carries and cannot say which
of two builds is newer. The ordered identity is the `cluster` crate's: its `build.rs`
computes `TOKERA_BUILD_COUNT`, `TOKERA_BUILD_HASH` and `TOKERA_BUILD_LOCAL` from git
(`cluster/src/version/compute.rs`, §3.5).

### 1.7 The model a substrate is bound to is known but not surfaced

`ModelKey { arch, repo, file, weights, tokenizer, rope }` with `same_model()` comparing
arch, weights, tokenizer and rope (`candle-conversation/src/models/identity/key.rs`);
the substrate refuses a different model (`persistence/model_binding.rs`). A member
reports it in `HELLO` as a `ModelId`, which the gateway's model lock compares (§3.6).

---

## 2. Decisions

| # | Decision | Why |
|---|---|---|
| D1 | **One WebSocket per app** — `zend`, `npcd`, `agent`, `keep`, `mcp`, `zenj` and `battlecities` (`APPS`). Each of the first three is its own replication group with its own build floor (`agent` follows the daemons'), and `zend` and `npcd` each a model lock. `motherd` opens two. `keep`, `mcp`, `zenj` and `battlecities` are the gateway's *services* (`SERVICES`): run by keep on each machine and released there, each member admitted on whatever build it runs, with no floor, no model lock, no substrate, no candidate and no rollout. `keep` joins so the status page lists the failsafe and an Admin's tools reach it; `mcp`'s members serve the `/mcp` route in turn (`docs/mcp_app.md`); `zenj`'s member serves the `/v1/zenj` routes (`docs/zenj.md`); `battlecities`'s members take the game site's requests (`docs/battlecities_app.md`). | A newer npcd raises only npcd's floor: a combined binary loses its npcd socket and keeps serving zend until rebuilt. Substrates never mix across apps. |
| D2 | **Members dial out, only when given `--cluster`; the gateways are the only listeners a group needs.** The daemons' own listeners stay up. While a member has a ready socket for an app, its listener forwards that app's requests **up** to a gateway. With none, it serves them itself. Without `--cluster` a daemon runs standalone, as today (§5.8). | Machines anywhere — LAN or internet — can join without inbound ports. A member cut off from every cluster keeps working on its own, then rejoins and catches up. |
| D2a | **Several clusters, active-active.** A member joins every `--cluster` it is given. It spreads its own events round robin across them, except a request's events, which go out on the socket the request arrived on (§6.4). | Load is shared across gateways, and losing one costs the requests in flight on it and nothing else. |
| D2b | **The gateway keeps its configured upstreams and falls back to them.** An app runs in *dumb mode* — today's fixed-URL routing — until a member of that app is ready on the gateway. It then switches to *clustered mode* and ignores the configured URL, and it reverts when the app's last member leaves (§5.7). | Clustering is opt-in by connecting. A deployment that never runs `--cluster` behaves as today, and a cluster that collapses degrades to the old routing instead of to an error page. |
| D2c | **Affinity is held by members, not gateways.** The member serving a sticky key claims it and announces the claim to every cluster it has joined (§5.4). NPC world and character leases are announced the same way for routing (§9.6). | Two gateways with private affinity tables could route one conversation to two writers. A claim the member announces is the same on every gateway. |
| D3 | **Mutual HMAC challenge over a group key that never travels** (§3.3). | The secret proves membership in both directions; replaying a transcript gains nothing. |
| D4 | **The socket carries virtual connections; both ends run their existing HTTP stack over them** (§5.1). | The redirect sits under hyper, so every route, guard, SSE, NDJSON, multipart upload and WebSocket upgrade works unchanged — the requested "low level, generalised" cut. |
| D5 | **Every runtime record replicates, K/V and recurrent snapshots included**, except derived and binding records (§6.1). | Every member holds the K/V the writer wrote, so a conversation that moves resumes without recomputing. |
| D5a | **Events may arrive in any order without changing the result.** Once every event has arrived, the substrate is the same whatever order they came in, tombstones removing what they remove. Each record carries a version stamp `(gen, epoch, hlc, origin)`. Every keyed value keeps the record with the greatest stamp, and a timeline's turns are ordered by it. Tombstones dominate, and records whose parent has not arrived wait for it (§6.5). | Idempotence alone is not enough: today's apply overwrites, so the same events in a different order leave a different substrate (§1.3). Events reach each member in whatever order the sockets deliver them. |
| D5b | **Writing while cut off is allowed. On rejoin, every event the group wrote before the rejoin is placed before every event the member wrote while cut off.** Detached events carry a provisional generation that sorts last. Once the member's catch-up completes, it takes a new generation decided by Paxos, `gen/<k>`, above every generation in use, so a rejoin needs a quorum (§6.7). Tombstones are never forgotten: an expired tombstone leaves an entry in a permanent deleted set (§6.8). | The invariant holds exactly, group-wide, including for events the member had not caught up on. The generation inside each event makes every member order it the same way. Nothing a cut-off user writes is lost, nothing becomes a branch, and no absence is too long. |
| D6 | **Records gain `(origin, oseq)`. Recovery has three parts:**<br>• the sender re-sends whatever no `RECEIPT` covered (§6.3);<br>• a member that was away asks one member, picked round robin, for the headers of everything after where its persisted catch-up stands, then fetches only what it lacks, with every reply addressed to it alone (§7.2);<br>• a restarted process also catches up, then offers what it holds (§7.5).<br>Events are applied as they arrive. | The log has no global identity today (§1.3). Headers make a catch-up cost what is missing, not what exists. `reply_to` keeps it off every other member's link. Idempotent apply makes every duplicate harmless. |
| D7 | **Each gateway is a stateless relay.** It stores no records. Its routing state (the claims it has been told, floors, locks) is soft and in memory. | A gateway restart costs a reconnect, a retransmit of what it had not receipted, and a catch-up, never data. The members re-announce their claims on reconnect. |
| D8 | **Each route declares how it is dispatched** — `Best`, `Sticky`, `Owner`, `Aggregate`, `Any` (§5.2). | Routing is a property of the route, decided where the route is written. |
| D9 | **World state is persisted as state records; transient events are broadcast and never persisted** (§9.1). | A world survives restarts and moves between machines, and the log holds what the world *is*, not every step it took. |
| D9a | **Each world has one authority, decided by a Paxos lease among the npcd members** (§5.9, §9.2). Only the authority persists world state. | Paxos's safety means two members never hold one world, so world state has one writer even across a partition, and a minority side holds no world at all. |
| D9b | **The authority lends NPC leases, spread across the npcd members by weighted rendezvous from the start, or to the machine a character names; a character runs where its lease is, until the lease expires *and* its holder reconnects** (§9.3). | A character's memory has one writer, and a partitioned machine's characters are never run a second time elsewhere. Losing one machine removes only its share of the cast. |
| D9c | **A cut-off machine runs its characters in a local, unpersisted world, scrapped on reconnect** (§9.4). **It may still publish an operation's verified work to git**, through its in-process agent. An unreachable `origin` or agent makes the publish wait 30 minutes and try again. If both sides of a partition publish one operation, git merges them, and a conflict is solved by the publishing NPC at the merge table (§10.3). | Characters keep living through a partition, and each side's world never corrupts the authoritative one. git sits outside the cluster, so a partition from the gateways is no reason to hold finished work back from the record. |
| D9d | **Consensus is a general service: Paxos among each app's members. The gateways carry the vote, and the lowest-id gateway is the tie-break acceptor for a group of two** (§5.9). It offers leases and one-time decisions. The quorum is a majority of `max_members`, the largest group the app has had, persisted in the substrate and raised automatically; it can be lowered by flag or admin call. | No configuration file sizes the group. A restarted or cut-off member knows the quorum from its own substrate. One member of two can still decide while the voting gateway is up, and a larger group is unchanged. |
| D10 | **Every zend ingests its own workspace and replicates it**; a unit already ingested by any member is not ingested again, and a unit two members find still unread is read by the one that holds its lease (§10.4). | Machines with different checkouts contribute their repositories to the shared memory, and a startup where several of them plan the same tree does the reading once. |
| D11 | **File-backed state becomes VFS records**: zend uploads into the conversation's store, npcd's authored content into an operation-scoped store over the mind repository, which every step of the operation works in. Publishing is an explicit git merge run by an agent, and for npcd it is the workflow's last step, taken at the archive floor's merge table after verification has passed; only a publish step may lead to `done` (§10). | One replication mechanism; git stays the record of published work, and nothing reaches it unverified. |
| D12 | **Agents are members of app `agent`**; command-line work and git writes run on the best idle agent (§11). | Realises `docs/zend_workspace_execution.md` §7–§8 on the same socket. |
| D13 | **Build version = the count of `origin/main` commits HEAD contains**, plus a `local` digest of anything beyond it (§3.5); per-app floor on the count, held in gateway memory. A newer build raises the floor after a 30-minute grace period, during which older builds keep serving (§3.5). | A total order across checkouts, and rolling upgrades one machine at a time. |
| D14 | **A member whose disk fills stays connected in fault mode** (§7.7). No requests are routed to it. It hands back every role that needs a log write, **keeps voting** from a preallocated vote journal, keeps sending what it already wrote, and catches up when space returns. | The group keeps going without it, and keeps its quorum, and the operator sees why on the gateway page, instead of a member that crashed or vanished. |
| D15 | **Maintenance runs as admin commands on members, from the gateway page**: drain, restart, shutdown, compact, maintain, audit, catch-up, resync and others (§12.4). **Ctrl-C runs `shutdown`**: drain, wait for the outbox, flush, close; a second Ctrl-C aborts. They are routes on the member, so they work through the cluster and on a member's own listener alike. | Maintenance without SSH or launch-line juggling; every command is logged with who ran it. |
| D16 | **Gateways peer with each other** over group-key-authenticated sockets. They share ACME challenges, issued certificates and keys, and the order ledger. Rendezvous over the connected gateways names who orders each site, with no consensus; a gateway partition can cost one duplicate certificate. They refuse to peer when their session keys or OAuth clients differ (§13.4). Peer links carry nothing else: no requests, members or claims (§4.3). | Active-active gateways answer the same names: any of them must answer a challenge and serve the certificate, and a cookie from one must work on the other. A duplicate order is harmless within the CA's limits, so it is not worth a Paxos group among gateways. |
| D17 | **Every member holds a full copy, with no encryption at rest beyond what the disk provides; this design includes no backup and no key rotation** (§16). | Kept simple by decision. Replication is not backup: a mistake replicates. |
| D18 | **A/B upgrades.** A higher build loads untouched. Once ready, it is certified against the older members, on a share of live traffic and on mirrored calls to read-only routes, compared statistically. Its binaries are distributed to the older members, resumably and peer to peer. At the grace deadline, if certified, the members upgrade themselves one at a time: drain, stage the new binary, and ask `keep` to start it. `keep`, a separate process, keeps that file only after it is serving; otherwise it starts the last known-good file again. A failed certification faults the candidate and aborts the upgrade (§3.8, §3.9). | Upgrading the estate is building one machine. A bad build is caught on a sliver of traffic before it replaces anything, and a bad install puts itself back. |
| D19 | **A local build** — commits not on `origin/main`, or uncommitted edits, measured exactly by the build's `local` digest — **serves its own listener locally and never takes part in upgrades**: never a candidate, never auto-installed, never closed for being behind. Otherwise it is a full member: its writes replicate, the gateway routes to it, it holds leases and votes (§3.10). | Work-in-progress can be tested on a cluster machine through its own port, while the gateway and the upgrade machinery carry on untouched. |
| D20 | **Every member keeps its last *N* builds** (`--keep-builds`, default 5), **and an admin can force any build onto an app from any member that holds it** (`rollout`, §3.11). A forced rollout skips grace and certification, moves the floor in either direction, and is a Paxos decision, so every gateway applies it. A downgrade rejects the builds it leaves. A build is installed only where it can open the member's substrate: same log format, every record type known, same model (§3.9). | Rolling back is a swap from each member's own disk, with no transfer, so it is as fast as a restart. Deciding by Paxos keeps active-active gateways and a restarted gateway on the same rollout. The checks keep a downgrade from hiding, and then compacting away, data an older build cannot read. |

---

## 3. Membership

The section in full — [replicated_substrate/membership.md](replicated_substrate/membership.md).

## 4. The socket

The section in full — [replicated_substrate/socket.md](replicated_substrate/socket.md).

## 5. Routing API traffic

The section in full — [replicated_substrate/routing.md](replicated_substrate/routing.md).

## 6. Replicating the substrate

The section in full — [replicated_substrate/replication.md](replicated_substrate/replication.md).

## 7. Catching up

The section in full — [replicated_substrate/catching_up.md](replicated_substrate/catching_up.md).

## 8. GUI streams: interest is an open stream

A live GUI stream is a virtual connection, so interest is the stream's existence:

- The member produces events for a stream only while the stream is open.
- A browser that goes away resets its stream, and the member stops producing for it.
- Stream frames go only to the gateway leg that opened them, never to other members,
  and they are not substrate events.

This covers zend's chat SSE and its `/live` reattach, which are sticky to the
conversation's member. A turn keeps running when its stream closes, as it does today
(`zend/src/session/inference_stream/stream_turn.rs`), and a reattach finds it on the same member. It also
covers upload progress and npcd's interaction SSE (`Owner`) and NDJSON generation.

`/ws/logs` is the one stream fanned in: the gateway terminates the browser's socket,
opens `/ws/logs` on every member, and interleaves their lines, each tagged with its node.

---

## 9. NPC worlds: state, leases and partitions

The section in full — [replicated_substrate/npc_worlds.md](replicated_substrate/npc_worlds.md).

## 10. File state as VFS, published through git

The section in full — [replicated_substrate/file_state.md](replicated_substrate/file_state.md).

## 11. Agents

The section in full — [replicated_substrate/agent_members.md](replicated_substrate/agent_members.md).

## 12. The gateway status page

The section in full — [replicated_substrate/status_page.md](replicated_substrate/status_page.md).

## 13. Security

### 13.1 The group key

The group key is 32 random bytes, hex-encoded in a file.

- **Gateway:** `web/secrets/group.key`, named by `cluster.group_key_file` in a new
  `cluster:` block of `web.yaml`, resolved like the other secret paths
  (`web/src/config/`).
- **Members:** `--group-key`.
- On Unix, a file readable by group or other is refused, as zend refuses its secrets
  file (`docs/zend_workspace_execution.md` §3.5).

The key only ever keys an HMAC (§3.3). It is never sent and never logged.

### 13.2 Trust

- A request arriving on a cluster stream carries identity headers that the gateway set,
  over a session both ends have proven. The IP allowlist remains for direct listeners.
- A request a member forwards up (§5.8) carries the identity *that member* resolved on
  its own listener. The gateway believes it because the stream rides an authenticated
  socket. A member is therefore trusted to vouch for whoever reached its listener, by
  the same IP allowlist or `--local-signin` it already applies. That is no wider than
  today, where the member would have served the request itself.
- The gateway decides which members get traffic. A member decides nothing about other
  members except through the `MEMBERS` frame it is sent.
- A member with the key but a hostile build could write records that every other member
  applies. The group key is therefore an estate-wide trust grant. It belongs only on
  machines the estate controls, and its file is guarded like `session.key`.

### 13.3 Transport

- Over the internet, the link is `wss` through Cloudflare, and the member verifies the
  certificate.
- On the LAN, the member dials `https://<ip>:9443`, or a LAN name, and verifies the
  certificate by `--cluster-name`.
- One `--cluster` may list both, LAN first (§3.2, paths): the member stays on the LAN
  while it works and falls back to the internet when it does not.
- The hop from Cloudflare to the gateway is the existing LAN HTTP hop.

### 13.4 Gateways peer with each other: certificates and shared secrets

Active-active gateways answer the same public names, so they need some state in common,
and members cannot carry it:

- **ACME challenges.** Let's Encrypt validates HTTP-01 against whichever gateway the name
  reaches. A challenge one gateway started must therefore be answerable by every
  gateway.
- **Certificates.** A certificate one gateway was issued must be served by all of them.
- **Ordering.** Only one gateway should order a certificate for a site at a time,
  against one shared account and one rate-limit ledger.
- **Sessions.** A session cookie one gateway signed must verify on the other.

So the gateways **peer**: every gateway holds one WebSocket to every other gateway.

**Setting it up.**

- `cluster.peers` in `web.yaml` lists the other gateways, each `{ url, name }`: `url` is
  the peer's TLS entrance, `https://<host>[:port]`, and `name` the name its certificate
  is verified against when `url` names an address. It is the one place the gateways
  are named to each other. A gateway without a TLS entrance has no certificates to
  share, and its config is refused with `cluster.peers` set.
- Each gateway dials every peer at `GET /v1/cluster/gateway` through `cluster-dial`, as
  a member dials a gateway: `wss`, the peer's certificate verified against the Mozilla
  roots. When two dials cross, both ends keep the link the lower node dialled and close
  the other 4409, which ends that dial loop: the lower node's dial is the one kept, and
  it redials when its link drops (`cluster/src/peer/crossing.rs`).
- The handshake is §3.3's, with the group key and `app = gateway`; `ADMIT` carries
  nothing but the session. Reconnect backs off as §3.2 does.
- Each gateway's node id lives in its ACME store directory, `<store>/node`, beside
  `account.json`, minted at its first start.
- **A link is secure** when it runs over a TLS connection whose certificate was
  verified: the dialler's `url` is `https`, and the dial arrived on the peer's TLS
  entrance. Certificate keys and the account cross secure links only; challenges, the
  ledger, the inventory and the order announcements cross any link.
- The transport is the `cluster` crate's (`cluster/src/peer/`): frames, the link, the
  dial loop, the orderer. What arrives goes to the gateway's ACME
  (`web/src/acme/peers/`).

**What crosses a peer link.**

| Frame | Carries | Applied |
|---|---|---|
| `PEER_HELLO` | the gateway's node, build, and SHA-256 digests of its session key file and its Google OAuth client id (of nothing, without sign-in) | **Mismatched digests refuse the peering**, closed 4401 with the reason recorded on both status pages, because a cookie signed by one would not verify on the other. The secrets themselves never cross. A node other than the handshake's, or the gateway's own, is refused 4400. |
| `ACME_CHALLENGE { site, token, answer, expires_ms }` / `ACME_CLEAR { token }` | the HTTP-01 answer a gateway is about to ask the CA to check | added to or removed from each peer's `Challenges` table (`web/src/acme/challenges.rs`), which `/.well-known/acme-challenge/:token` serves on every host. A peer drops one its orderer never cleared once `expires_ms` (10 minutes on) has passed. |
| `ACME_ACK { token }` | a peer holds the challenge and answers it | the orderer validates once every peer it sent the challenge to has acknowledged, or has dropped its link, or 30 s have passed |
| `ACME_CERT { site, chain_pem, key_pem, not_after }` | a certificate the gateway was issued, with its key; secure links only | installed in the peer's resolver and written to its ACME store, `certs/<site>.{crt,key}.pem`, when it is later than the one held. The later `not_after` wins, so the outcome is the same in any order. One arriving on a link that is not secure is refused and logged. |
| `ACME_LEDGER` | the gateway's order ledger, as its JSON (`web/src/acme/ledger.rs`), on connect and after every change | merged: every attempt and every account either holds, once each, in time order, under one lock with the gateway's own saves. Every gateway counts every order against the CA's rate limits. |
| `ACME_INVENTORY` | on connect, each site's `not_after` and the digest of its chain | a peer holding an older or missing certificate is sent the newer one, over a secure link |
| `ACME_ORDERING { site }` / `ACME_DONE { site }` | the orderer starting and finishing an order, and on connect an order running | a peer that sees `ACME_ORDERING` does not order that site until `ACME_DONE`, or until the link drops |
| `ACME_ACCOUNT` | the shared account's credentials, as their JSON, on connect and when created; secure links only | taken by a peer that holds none |

**Who orders: rendezvous over the connected gateways.**

- A site's **orderer** is the gateway that rendezvous (§9.5, with equal weights) names
  for the site among itself and the peers it is connected to. Every connected gateway
  computes the same answer, so exactly one of them orders. No consensus is run.
- The orderer runs the order in `acme/manager.rs`'s renewal loop: at start, then every
  12 h (`CHECK_EVERY`). A site is due when it has no certificate, when the CA's renewal
  window has opened for it (the order then carries `replaces`), when a third of its
  lifetime or less is left (the floor that stands if the window cannot be read), or when
  a name the site serves is missing from it and now reaches this gateway. It announces the order with `ACME_ORDERING`
  (`web/src/acme/order.rs`).
- A due site whose orderer is a peer, or that a peer announced, is skipped. A peer
  leaving, or finishing an order, wakes the loop, after at least 5 minutes from its
  last pass (`MIN_SLEEP`, 300 s), since this gateway may now be a due site's orderer.
- Gateways share one ACME account. `account.json` is created by the first gateway and
  sent to peers that hold none, over a secure link, so the ledger counts against one
  account.

**One order, start to finish:**

1. The orderer sends `ACME_ORDERING`, creates the order, and gets its HTTP-01 tokens.
2. It sends `ACME_CHALLENGE` for each token to every peer, and waits until every
   connected peer has answered `ACME_ACK`, bounded at 30 s.
3. Only then does it tell the CA to validate. Wherever the CA's request lands, that
   gateway has the answer.
4. It sends `ACME_CLEAR` for the tokens. On issue it installs the certificate and sends
   `ACME_CERT` to every peer, and then `ACME_DONE`. The renewal loop then records the
   outcome in the ledger and sends that.

Whoever signs, the steps around it are the same: the CA is a trait (`acme/ca.rs`), and
the answers are published through another (`acme/publish.rs`) — on this gateway
alone, or on it and every peer.

A peer that was disconnected through all of this gets the certificate from the inventory
exchange when it reconnects.

**Partitions cost at most a duplicate certificate.** Two gateways that cannot reach each
other each name themselves orderer, so each may order a site the other also orders.

- Each then validates against itself alone. A CA request that lands on the other
  gateway fails, and is retried at the next 12-hour check.
- At worst the site gets two certificates. Both are valid, the later `not_after` wins
  when the peers meet again, and the shared ledger counts both against the CA's limits.
- Renewal starts when the CA's window opens, at the latest with a third of the
  lifetime left, so none of this is close to an expiry.
- With either gateway down, the other orders alone, with no wait.

**Private keys cross only an authenticated, verified link.** Certificate keys travel
only over peer links that passed the group-key handshake on a TLS connection whose
certificate was verified (§13.3). They are written to the peer's ACME store with the
same permissions as today's.

**On the status page** (§12.2), a **Peers** block shows:

- this gateway's node, and every peer linked, with its build, which end dialled it,
  whether the link is over verified TLS, and since when;
- each configured peer as this gateway dials it: its state, attempts and last close;
- peerings refused, with why: a disagreeing session key or OAuth client, a failed
  handshake;
- the certificate inventory per site and gateway: `not_after`, digest, and which gateway
  is serving an older one;
- each site's orderer, and the gateway ordering it now;
- challenges outstanding and the peers that have acknowledged them;
- the shared ledger.

Every link and unlink, refusal, certificate installed from a peer, account taken and key
withheld from an unverified link goes in the coordination log (§12.3), under app
`gateway`.

---

## 14. Testing

The section in full — [replicated_substrate/testing.md](replicated_substrate/testing.md).

## 15. Build order

The section in full — [replicated_substrate/build_order.md](replicated_substrate/build_order.md).

## 16. Open

1. **Bandwidth over the internet.** Full K/V replication means a recurrent `Snapshot` of
   ~63 MB per turn seal on the prescribed hybrid model, plus ~165 KB per layer per
   32-token block. A member on a home uplink catches up behind live traffic (§7.4), but
   it may be persistently behind. That is visible on the status page, and nothing here
   bounds it.
2. **Local builds serve real traffic and write real data** (§3.10), by decision. A
   developer's work-in-progress is routed to like any member, and its writes replicate.
   Draining it keeps gateway traffic off it. Nothing keeps its test data out of the
   shared substrate.
3. **The affinity idle timeout** (10 min) and the **apply wait** (10 s) are first
   values, to be measured against how long a moved conversation's K/V takes to land.
4. **A kept store has no expiry.** An operation's store is dropped when it publishes, or
   when it fails under `on-failed: discard` (§10.3). Under `keep`, the store waits for an
   operator to reopen the operation, and nothing ever drops it unattended. Whether a
   kept store should be dropped after some time, with the operations tab warning first,
   is open.
5. **Uploads larger than the 10 MiB store cap** are refused under §10.2. Whether
   uploads deserve a larger cap of their own is open.
6. **A member joined to only some clusters.** The design assumes every member is given
   every gateway, and then all gateways see the same members, modes, claims and owners.
   A member left off one cluster is still correct: what it misses comes back through the
   periodic catch-up it runs while a socket is down (§7.1), concurrent writes are
   ordered by stamp, and a key whose holder is unreachable gets a retryable `503`. It
   is less efficient, and a takeover across gateways that disagree costs a reload
   (§6.6). Whether a gateway should refuse a member that reports fewer clusters than its
   peers is open.
7. **Dumb mode with members on other gateways.** One gateway can still be dumb for an
   app, routing to its configured URL, while another is clustered. The configured daemon
   serves those requests locally, never forwarding them, because they carry the dumb-mode
   hop mark (§5.8). If it is a member, what it writes replicates like any member's
   writes, and a conversation it serves this way may also be claimed elsewhere, with
   the two writers ordered by stamp (§6.6). Only a configured daemon that is not a
   member at all writes outside the scheme, and its substrate splits from the group's.
   Deployment keeps the configured upstream a member (§17, `docs/deployment.md`).
8. **Offline turns read as appended, not as interleaved history.** A conversation that
   both the group and a cut-off member continued holds the group's turns first and the
   cut-off member's after (§6.6). Those were written without seeing the group's, so a
   reader meets two runs that did not know about each other. Nothing is lost. Whether
   zend should mark the seam in the conversation, for instance with a note naming the
   host and the time away, is open.
9. **Characters whose holder never returns stay absent** until an admin releases their
   NPC leases (§9.3). Nothing frees them automatically, by design. Whether the status
   page should flag them with their holder's last-seen time is open.
10. **The tie-break voter can itself be absent** (§5.9). A group of two decides with
   one member plus the voting gateway, so one member down no longer stops zend or npcd.
   What still stops a round is the voting gateway being down, or not yet eligible
   because a configured peer has never sent its node id since this gateway started.
   Until then the quorum is two members again. A larger group never counts the gateway.
   The remaining choices, if the estate wants a quorum that does not depend on a
   gateway, are unchanged:
   - run three members of the app; the third can be a small machine that only votes;
   - lower the quorum knowingly with `--cluster-quorum-max 1`, and accept that a
     partition of two can then elect a world on both sides, and two members can mint
     generations on both sides. Two equal generations are still ordered the same way
     everywhere, by the rest of the stamp, so nothing diverges. The invariant of §6.7
     then holds only within each side.

   Which the estate runs beyond the tie-break is a deployment decision.
11. **A cut-off character remembers a world the cluster forgot.** Its turns persist, but
   the world it lived them in is scrapped (§9.4). A character can recall walking to the
   lift and find itself back in the command room. Whether the character should be told,
   say with a perception on rejoin, is open.
12. **The apply rewrite is the largest piece of this design.**
   - Every apply path in `substrate/apply_records.rs` and `substrate/loading.rs` becomes a stamped max, a
     union or a dominating fact.
   - Records that need a parent gain a pending map.
   - Section tombstones gain generations.
   - Compaction keeps timeline tombstones until they expire, then keeps their entries
     in the deleted set (§6.8).
   - Records of a type the build does not decode are deferred, not applied (§6.5).
   - The stream index is keyed `(stream_id, origin)`, and a timeline's turns are its
     decls in stamp order. The `turn_stream_id` call sites are not touched.

   None of it is optional. Each item is a way the same events applied in a different
   order end in a different substrate (§1.3). The permutation test (§14.1) is what says
   it is done.
13. **A record only its origin held dies with that origin.** If a machine is retired with
    records no other member received, nobody can fetch them. Order independence is over
    the events a member receives. Retiring a member should wait for its `high_water` to
    be applied everywhere: the status page shows it, and nothing enforces it.
14. **No backup, by decision (D17).** A mistaken delete or a bad build's writes replicate
    to every member, and compaction then removes the data. Periodic snapshots, or a
    member that applies events on a delay, would give a way back. Until one is designed,
    the only way back is a copy taken by hand, as the migration's step 0 does (§15.1).
15. **No encryption at rest, by decision (D17).** Every member, a laptop included, holds
    every conversation. Protection is whatever the machine's disk encryption gives.
16. **No group-key rotation, by decision.** Replacing a leaked key means replacing it on
    every gateway and member and restarting them. Members are refused 4401 until they
    have the new key.
17. **No alerts.** Fault mode, a member stuck rejoining without a quorum, a lost quorum and a member far behind show
    on the status page and in its log. Nothing notifies anyone who is not looking.
18. **No test on real machines.** Every test in §14 runs in one process. Before
    production, the design needs a staged run across two or three real machines, one of
    them over the internet through Cloudflare, exercising a cut-off, a gateway restart
    and a full disk.
19. **The npcd console shows one member's cast.** Its pulse, census, world, guardian and
    guest instruments are aggregated per member (§5.5), and the console reads the first
    member's answer (`web/content/npcd/lib/api.live.js`). With one npcd member that is
    the whole cast. With a second — `.6` rebuilt and joined — each payload needs its own
    union (characters by `nid`, census counts summed, a world from its authority), and
    the telemetry tab a member picker like zend's.

---

## 17. Documents this changes

| Doc | Change |
|---|---|
| `docs/web_gateway_design.md` | A new section for gateway peering, with ACME challenge and certificate sharing. §3: the `cluster:` route key, dumb and clustered modes, dispatch, claims and aggregates, and failing in-flight exchanges on a socket drop. §5: cluster trust next to the IP allowlist; the assertion and cookie are no longer forwarded. A new section for the status page. |
| `docs/shared_model_host.md` | §3.4: the cluster listener in the host server, and the own listener forwarding up while joined. §3.5: dispatch on every route and the `cluster` status block. |
| `docs/zend_workspace_execution.md` | §7 and §8 are built by §11 here as the `agent/` crate, with a job posted to an agent in place of a leased build agent; its §7.3 and §8.3 mark what is not built (the low-privilege user, output path rewriting, pool management). §9.4 is answered. |
| `docs/zend_git.md` | §9: publishing happens through agents. |
| `docs/zend_vfs_events.md` | Events are keyed `(timeline, origin, seq)` and replicate. Uploads become VFS. |
| `docs/archived/segmented_substrate_log.md`, `docs/archived/kv_tier_migration.md` §5 | The record header's new fields (`origin`, `oseq`, `hlc`, `epoch`, `digest`); `Replica`; the order-independent apply rules; timeline tombstones kept by compaction; incomplete remote turns pending, not `Corrupt`. |
| `docs/the_effector.md`, `docs/vault_world.md` | The `vault-archive` floor, the merge table, and operation-scoped mind reads. |
| `docs/npcd_workflows.md`, `docs/npcd_workflows_current.yaml` | Step key `desk`; `on-failed: discard \| keep` in place of `set-aside`, `restore` and `keep`; every workflow ends in a `publish` step after its verification, where the Maker resolves any merge conflict at the merge table; the check `published`; only a publish step leads to `done`; each step's mission works in the operation's store (§10.3). |
| `docs/deployment.md` | The group key, `--cluster` (every gateway on every member), agents, `group:` upstreams, and more than one gateway behind the public names. |
