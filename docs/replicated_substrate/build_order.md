*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 15. Build order

**This section is the order the design was built in, and all ten chunks are built.** The
work is ten chunks, in dependency order:

- **Foundation first.** Chunks 1–3 depend on nothing else in this design, touch nothing
  that serves traffic, and can be built in parallel. Each is proven by CPU-only tests on
  its own before anything is built on it.
- **Every later chunk builds only on chunks already finished**, and ends at an exit bar
  that is a test result, not a judgement.
- **Nothing is half-built.** A chunk lands complete, or it does not land (`AGENTS.md`).

| Chunk | Builds on | Deliverable |
|---|---|---|
| 1. Substrate identity and order-independent apply | — | every log replays the same in any order; two substrates converge in-process |
| 2. The wire protocol | — | the `cluster` crate's frames, multiplexer and handshake |
| 3. Consensus | — | Paxos leases and decisions over an abstract transport |
| 4. Members behind the gateway, without replication | 2 | **the first deployable milestone** |
| 5. Live replication | 1, 3, 4 | two members sharing conversations |
| 6. Operating the cluster | 5 | fault mode, maintenance, drain, the full status page |
| 7. npcd worlds | 3, 5 | worlds and characters across members |
| 8. Agents and file state | 1 (operation stores), 4 (agents over the cluster) | agents, VFS uploads, npcd operation stores and publishing |
| 9. Builds | 3, 4 | certification, distribution, install, rollouts |
| 10. The second gateway and the migration | everything | active-active gateways; today's deployment moved over |

### Chunk 1: substrate identity and order-independent apply

**In `candle-conversation` only.** No socket, no gateway, no host change. This chunk is
first because everything that replicates rests on it, and because it is the riskiest:
it changes how *every* log is replayed, today's single-machine ones included.

- **Identity (§6.2, §3.7).**
  - The header's `origin`, `oseq`, `gen`, `hlc`, `epoch` and `digest`, preserved
    through relocation, re-emission and `compact()`.
  - `Provenance` on `append_record`.
  - `substrate/NODE`, with re-minting on a copied directory.
  - `Replica` (tag 28), with the applied set and the `(origin, oseq)` location index.
  - The `TimelineId` format, passthrough timelines as `hash(conversation_key)`, and VFS
    keys carrying the origin.
- **Apply (§6.5).** Every apply path rewritten to the rules:
  - stamped maxes, with `Label` merged per field and `Commit` as a max;
  - the pending-parent map;
  - dominating tombstones;
  - section generations;
  - the stream index keyed `(stream_id, origin)`, with a timeline's turns in stamp order
    and `turn_stream_id` lookups resolved to the turn at that index. The call sites
    are untouched;
  - the deferred set for record types the build does not decode.
- **Tombstone expiry (§6.8).** The `Deleted` record (tag 31) with its timeline entries,
  and expiry after a complete compaction and *N* days (`--tombstone-retention`, zend and
  npcd). The keyed-value entry lands in chunk 7 with the keyed tombstones it shrinks.
- **Remote records (§6.5).** Applying a record from another origin under the substrate
  write lock:
  - `adopt_remote_turn` for complete turns only, with incomplete remote turns pending,
    never `Corrupt`;
  - repair tombstones kept local;
  - the duplicate, dominated and superseded skips.
- **Generations, locally (§6.7).** Detached events at ⊤ and the local `Rebase` (tag 30).
  The generation number itself comes through a `MintGeneration` trait. Chunk 5 plugs
  chunk 3's decision into it; here the tests use an in-process minter.
- **The one-time origin compaction** that adopts a substrate written before this design
  (§6.2).

**Tests.**
- The order-independence permutation test, and the apply, identity and
  tombstone-expiry tables (§14.1).
- **A two-substrate convergence harness.** Two substrates in one process write
  conversations, sections, tombstones and VFS events. Every record of each is shipped to
  the other in a random order, with duplicates and a reopen part-way through. The test
  asserts the two end byte-identical in every index, value, stamp and turn order.

**Exit.**
- The permutation test and the convergence harness pass.
- **Every existing `candle-conversation`, zend and npcd test is still green**, and the
  model gates and engine probes pass under `/sweep` — the apply rewrite runs on every
  log at open.
- A copy of the live zend substrate opens through the one-time origin compaction and
  reopens to the same turns, labels and conversations.

### Chunk 2: the wire protocol

**The new `cluster` crate**, with no CUDA and nothing wired into the gateway or a host.

- The frame codec, every kind of §4.1.
- The three-lane writer, with per-stream credit and `WINDOW` (§4.2).
- Virtual connections as `AsyncRead + AsyncWrite`, with `OPEN`, `DATA`, `FIN` and
  `RESET`.
- The handshake, with HMAC proofs and the direction labels (§3.3).
- Reconnect backoff (§3.2).
- The frame counter and `RECEIPT` tracking, and the unsent / in-flight / received states
  of §6.3, as data structures.
- Applied-set packing for `CATCHUP` and `HAVE` (§7.5).
- `EVENT` fragmentation and reassembly.
- The build version: `count`, `hash` and `local`, from its `build.rs` (§3.5).

**Tests.**
- Unit tests asserting exact bytes for every frame, the proofs, the backoff schedule and
  the packing.
- H1 (codec) and H2 (multiplexer), and the handshake half of H5, over in-memory pipes.

**Exit.** Every frame round-trips byte-exact. A truncated or unknown frame is refused.
1,000 streams and a 63 MB event share one pipe within H2's bounds.

### Chunk 3: consensus

**Paxos in the `cluster` crate (§5.9)**, over an abstract transport, with no gateway.

- Leases and one-time decisions, with durable acceptors in the preallocated vote journal
  (`VOTES`, written in place to alternating halves).
- Lease terms counted on the monotonic clock, and the restart rule: what is left of the
  wall-clock end the vote recorded, at most one `ttl`.
- `max_members` with automatic raises and stamped sets, and the quorum.
- The randomised backoff after a `NACK`.
- Rendezvous (§9.5).

**Tests.**
- The consensus, lease, quorum and rendezvous tables (§14.1).
- H7, against a simulated network that drops, duplicates, reorders and partitions
  frames, with members restarting mid-round.

**Exit.** Across every interleaving the tests drive, no decision ever changes, no two
lease holders overlap, and a minority decides nothing. A vote survives a torn write.

### Chunk 4: members behind the gateway, without replication

**Builds on chunk 2.** The gateway and the hosts learn to carry API traffic over the
socket. Nothing replicates yet.

- **Gateway (§3.1–§3.6, §5).**
  - The `/v1/cluster/:app` endpoint and admission: proofs, the build floor on `count`
    alone (§3.5), the model lock, the clock-skew check, and one session per node.
  - The `cluster:` key on routes, dumb and clustered modes, and the `x-tokera-hop: dumb`
    mark.
  - The transport swap in `proxy::forward`, dispatch on every route, claims, aggregates
    and UI pinning.
  - Failing in-flight exchanges when a socket drops (§5.6).
- **Members (§3.2, §5.1, §5.8).**
  - `--cluster`, `--cluster-name` and `--group-key`, with one socket per app per
    cluster.
  - `ClusterListener` into `host::server`, and `ClusterPeer` trust.
  - `Dispatch` on every route, and `CAPACITY`.
  - The member's own listener: forwarding up when joined, serving locally when cut off or
    when the dumb-mode mark is set, and starting cut off when no cluster answers.
  - The `connecting` loading step and the `cluster` status block.
- **A first status page (§12).** The Apps and Members blocks, Refusals and Traffic,
  and the coordination log.

**Tests.** The close-code, backoff, model-lock, UI-pinning, dispatch, mode, claim,
socket-drop and own-listener tables (§14.1); H5 and H6.

**Exit, and the first deployment.** One member per app behind the gateway behaves
exactly as today's fixed upstream, and a second member of an app takes routed traffic.
That configuration can go live and be watched before anything replicates.

### Chunk 5: live replication

**Builds on chunks 1, 3 and 4.**

- **Emission (§6.3, §6.4).** The tap, round-robin and request-bound emission,
  the write ticket (`PersistenceOwner::ticket` / `wait_written`), and reading owed events back through the location index.
- **The relay (§4.3).** `RECEIPT`s, retransmit on a dropped socket, and the lagging state
  (§4.4).
- **Apply on arrival**, through chunk 1.
- **Catch-up (§7).** Headers first with coverage-honest ranges, the compare against
  what is held and what another catch-up is fetching, windowed fetches, `reply_to`
  addressing, `high_water` gap detection, deleted-set entries in gone headers, and the
  full resync after a restart.
- **The `catchup` loading step**, and readiness gating clustered mode (§7.2, §7.6).
- **Cut-off and rejoin (§6.7).** The generation comes from chunk 3's `gen/<k>` decision.
  The rejoin waits for a quorum. A turn arriving ranked below one held makes the member
  drain and reload (§6.6).

**Tests.** The emission, retransmit, catch-up, full-resync, cluster, generation and
lagging tables (§14.1); H3, H4 and H8.

**Exit.** Two zend machines behind one gateway share conversations: either serves any of
them, a conversation moves between them with its K/V intact, and a machine cut off and
reconnected ends byte-identical to the other.

### Chunk 6: operating the cluster

**Builds on chunk 5.**

- Fault mode for a full disk, with voting from the vote journal (§7.7).
- The maintenance commands and their job stream (§12.4), with zend's maintenance route
  moved into the host.
- Ctrl-C draining first.
- `COORD` and every status-page block whose state exists by now (§12.1–§12.3); the
  Upgrades, World leases, NPC leases, Disconnected worlds, Agents and Peers blocks
  arrive with the chunks that build what they show.
- The quorum admin call, and `--cluster-quorum-max`.

**Tests.** The fault-mode, command, quorum and status-page tables (§14.1):
`cluster/tests/operation.rs` (fault mode and its hysteresis, a faulted member's vote, a
member's drain, `COORD` on the page, the quorum call, a gateway's drain),
`host/tests/cluster_member.rs` (commands through a real member and the log, leaving
before a stop), `host/tests/replication_store.rs` (a real store's disk and state), and
the unit tests of `coord_log`, `paxos_log`, `commands::{parse, jobs}` and `stopping`.

**Exit.** A member whose disk fills stays connected and voting and recovers without
help. Every command runs through the gateway and on a member's own listener alike.

### Chunk 7: npcd worlds

**Builds on chunks 3 and 5.**

- World state as per-entity state records in place of the three whole-world
  CustomObjects, and `PULSE` for transients (§9.1).
- The keyed-value tombstone of a ceased entity, and its `(key hash, stamp, origin, oseq)`
  entry in the `Deleted` record when it expires (§6.8).
- The world lease, and the authority's term handling (§9.2).
- NPC leases spread by rendezvous, and acts forwarded to the authority (§9.3).
- Disconnected mode (§9.4).
- Handover and routing (§9.6).

- The cast followed across members, every member embodying every character (§9.3).
- The World leases, NPC leases and Disconnected worlds blocks, from `COORD`'s `worlds`
  and `npc_leases` (§12.1, §12.2).
- The one-time conversion of a world kept before world records (§15.1, step 3).

**Tests.** The world-state, NPC-lease and disconnected-mode tables (§14.1), with npcd
running against two and three in-process members behind the web gateway's own router
(`npcd/tests/worlds.rs`): one authority and its cast spread, an act made on a replica
by the authority and heard back as a pulse, a message told to a character on another
member; a world and its characters moving to the member rendezvous names, handed back
and waited for; a cut-off member running its world locally, writing nothing of it, its
characters not lent again, and scrapping that world on return; and a world keeping one
authority across the loss of its authority, a watcher asserting no two members are ever
its authority at once. The lease tests in `cluster/tests/leases.rs` (one holder, the
release and its `through`, a member arriving before the quorum rises, a lease taken
alone made known to the group it grows into), and the unit tests of
`npcd::world_state::*`, `npcd::authority::*`, `npc_map::world` (witnessing, restored
places and decisions) and `cluster::gateway::{world_log, worlds_view}`.

**Exit.** A world keeps one authority across a member's loss and a partition, its
characters run on the machines rendezvous lends them to, and a disconnected world
rejoins without corrupting the authoritative one.

### Chunk 8: agents and file state

**Agents build on chunk 4.** **The npcd operation stores need only chunk 1**, because
they work on one machine with no cluster at all, so they can be brought forward when the
npcd work wants them sooner.

- **Agents (§11).**
  - `tokera-agent` and the job API.
  - `motherd --agent`, and the in-process agent a cut-off member reaches.
  - zend's executor and git writers going through agents under `--cluster`.
- **zend (§10.1, §10.2).** Uploads as VFS events.
- **npcd (§10.3).**
  - Operation stores read and written by every step's mission and by the table's checks,
    and the bench committing into them.
  - The removal of `held_drafts`, `Operation::before` and the on-disk set-aside and
    restore, with `on-failed` taking `discard` or `keep`.
  - The workflow format's step `desk`, the `publish` step with its `published` check,
    and the load rule that only a publish step leads to `done`.
  - The `vault-archive` floor and merge table, with `merge_status`, `merge_publish` and
    `merge_sync`, and conflicts solved at the bench.
  - `retry_at` and the 30-minute retry of an unreachable publish, including from a
    disconnected world.
  - Authoring stores and Publish, accounts as records, and images as `Blob` records.
- **§10.4.** Ingest once, deduplicated by unit.

**Tests.** The VFS-scoping and agent-selection tables (§14.1), with a local git
repository standing in for `origin`.

**Exit.** An npcd story written, read, reviewed and checked reaches the mind repository
only through its publish step, and a conflict is solved at the bench. A zend tool runs on
an agent.

### Chunk 9: builds

**Builds on chunks 3 and 4.** Chunk 2 already stamps every binary with its version, and
chunk 4 already enforces the floor. This chunk is the machinery on top:

- `--build-info` with its compatibility fields (§3.9): `cluster::version::info`,
  answered first by every main (`host::build_info::first`), and the substrate's census
  of the record types it holds (`persistence/held_types.rs`, `Store::census`).
- The loading gate on the grace period.
- Certification at the gateway: the live share, the mirror modes on every route, the
  statistics, and `VERDICT` with the candidate's
  `certify/<app>/<count>-<hash>/<i>` decision (§3.8) — `cluster::gateway::upgrades`,
  `web/src/cluster/mirror.rs` and `upgrade/runtime/candidate.rs`; the gateway's
  `floor_grace_minutes` and `canary_share`.
- Distribution with resumable part files (`upgrade/parts.rs`, `upgrade/runtime/fetch.rs`)
  and the gateway's table of held builds.
- The one-at-a-time install under `upgrade/<app>`, the in-place swap, and the
  restore (`upgrade/{swap,watchdog,handoff,os}.rs`; the installers in
  `host/src/cluster/upgrade.rs` and `agent/src/install.rs`). The member starts the
  new executable and exits. `keep` restores the last ready executable when that
  process does not become ready.
  `LaunchSpec` moves from `self_heal` to `cluster::launch`, which both use.
- Kept builds in `builds/` (§3.9, `upgrade/kept.rs`).
- The upgrading state for members admitted below the floor (§3.5), and agents following
  the daemons' floor.
- Forced rollouts and rollback as `rollout/<app>/<n>` decisions (§3.11), the plan
  (`gateway/upgrades/plan.rs`), and `rejected` in `HELLO`.
- Local builds (§3.10).
- The Upgrades block, `POST /gateway/upgrade/<name>`, and the member commands of §12.4.

**Tests.** The build-floor, build-identity, local-build, certification, distribution,
install, kept-build, compatibility and forced-rollout tables (§14.1), and
`cluster/tests/builds.rs`: members of one process, each a machine of its own in a
temporary directory whose executable is a file holding its `--build-info` answer. The
process spawn is asserted on, never run.

**Exit.** A pushed build rebuilt on one machine certifies, reaches the others, and
installs itself one member at a time. A bad install restores itself, and a rollback swaps
from each member's own disk.

### Chunk 10: gateway peering, the mind through agents, and the migration

**Builds on everything.**

- Gateway peering (§13.4): the `gateway` app's links (`cluster::peer`), challenge
  sharing, certificate push over secure links only, the merged ledger, the inventory
  exchange and the rendezvous orderer with `ACME_ORDERING` (`web/src/acme/peers/`).
  `web --new-group-key <path>` writes a group key.
- npcd's mind as a repository the agents hold (§10.3): `--mind-repo`, and the fetch job
  (`Submit::Fetch`, `agent::fetcher::AgentFetch`, `zend_vfs::Fetch`) a member with no way
  to origin fetches through, its packs and branches held in the substrate
  (`docs/substrate_git.md`).
- The consoles reading the gateway's aggregates (§5.5, `common/lib/aggregate.js`).
- `docs/deployment.md`: the group key, the `cluster:` block and route keys in
  `web.yaml`, `motherd` with `clusters`, `group_key` and an in-process agent.
- The migration of today's deployment (§15.1).

**Tests.** The gateway-peering table (§14.1), against a local test double of the ACME
CA (`web/tests/peering.rs`); the mind fetched through an agent
(`npcd/src/mind/mod.rs`, `agent/tests/agents.rs`).

**Exit.** Two gateways can serve the same names with one certificate store between
them, and today's zend runs as a member of the gateway's cluster with its history
intact. A second gateway behind the public names waits on a second gateway machine.

### 15.1 Migrating today's deployment

**Where things stood** (`docs/deployment.md`, before 2026-10-12):

- the gateway, `web`, on `.5`;
- zend on `.5`, launched `D:\prog --host 192.168.0.5 --port 8081 --tls-port 8444`, with
  its substrate at `D:\prog\substrate`;
- npcd on `.6`, launched `--host 0.0.0.0 --port 8081 --gateway 192.168.0.5`, with its
  substrate under its data directory;
- `motherd` not deployed.

**As run, 2026-10-12.** `.5` moved first. The standalone npcd on `.6` was stopped, and
WhiteWorld now runs `motherd` under keep as a member (`docs/deployment.md`).

- **The gateway** took the `cluster:` block (`group_key_file: secrets/group.key`,
  written by `web --new-group-key`) and `cluster:` keys on the zend and npcd routes, each
  keeping its upstream.
- **`motherd` on `.5` replaced zend.** It joins `https://192.168.0.5:9443` as
  `tokera.com` with an agent in process, whose checkouts — `candle`, `battle-cities`,
  `battle-mind` — are under `D:\agent` (`motherd/agent.yaml`). Its zend tenant adopted
  `D:\prog\substrate` as the group's first member. No copy was taken aside: the estate
  accepts rebuilding a substrate over keeping a way back.
- **npcd started fresh under `motherd`'s model key** — the second way on in step 3
  below. Its tenant has `mind_repo: battle-mind` and `data: ../npcd-data`: the first
  start found no such repository in its log and pulled it once through the in-process
  agent while loading, taking it into the substrate (§10.3). *History:* the deployment
  as first run kept a mirror under `--data`, found none on its first start, ran with no
  mind, and relaunched onto the mirror once it was fetched; `docs/substrate_git.md`
  retired the mirror.
- **`bot.tokera.com` falls back to WhiteWorld's `motherd`.** While an npcd member is
  joined and ready the gateway routes the name to it; with no npcd member it is back in
  dumb mode, on the route's upstream, `http://192.168.1.3:8081` (`web/web.yaml`).

The steps below are the general plan, for the machines still to move.

**0. Prepare.**

- Build every machine at one commit, so the build floor sees one count (§3.5).
- Generate the group key (`web --new-group-key <path>`) and copy it to every machine
  (§13.1).
- **Copy aside each substrate directory whose history is to be kept.** The adoption in
  steps 2 and 3 rewrites it, and this design has no backup (D17), so this copy is the
  only way back.

**1. Gateway, in dumb mode.**

- Deploy the gateway with the `cluster:` block and `cluster:` keys on the zend and npcd
  routes, keeping their upstream URLs.
- Nothing changes for users: with no members, every app is in dumb mode (§5.7).
- Check the status page shows both apps dumb, with the configured upstreams healthy.

**2. zend: `.5` adopts, the others join empty.**

- Restart zend on `.5` with `--cluster` and `--group-key`. As the group's first member,
  it adopts `D:\prog\substrate`: the one-time origin compaction (§6.2) rewrites every
  record with `.5`'s origin.
- During that adoption it also does two one-time conversions:
  - its upload files in `substrate/conv-files/` become VFS events (§10.2);
  - nothing else in zend needs converting.
- It is on its loading page while this runs. When it is ready, the gateway switches
  zend to clustered mode.
- **Before this step**, start at least one agent, or give `.5` `--agent`: with
  `--cluster`, zend runs `run_command` and the git writers only on agents (§11.5).
- Every other zend machine then starts with an **empty** substrate directory and
  `--cluster`. It catches up the whole log from `.5` (§7.3). It must not start from a
  copy of `.5`'s substrate (§6.2): a copy would hold the history twice, under two
  origins.

**3. npcd: `.6` adopts, the others join empty.**

- Restart npcd on `.6` with `--cluster`. It adopts its substrate the same way.
- Its adoption converts the world state once (§9.1): the three whole-world
  CustomObjects (`missions/<world>`, `benches/<world>`, `command-table`) and each
  `NpcPayload.at` become per-entity `world/<wid>/…` state records, and the old objects
  are tombstoned.
- `.6` then wins each world's lease (§9.2) as the only member, and lends itself every NPC
  lease. As further npcd members join, rendezvous spreads the characters across them
  (§9.3).
- **`motherd` cannot join this group as it stands.** The `.6` substrate is bound to a
  model key whose RoPE minimum differs from the one `motherd`'s engine runs (the refusal
  `docs/shared_model_host.md` §4.2 records). The group's model lock is set by `.6`, so a
  `motherd` npcd tenant would be closed 4412 (§3.6). There are two ways on:
  - **keep npcd members as standalone npcd processes**;
  - **start the npcd group fresh** under `motherd`'s model key, giving up `.6`'s history
    — the way the estate took: `.6` is rebuilt onto this framework and joins the group
    `motherd` started, empty.
- Further npcd machines join with empty substrates and catch up.
- Set `--cluster-quorum-max` if the npcd group should keep electing with only two
  machines (§16, item 10).

**4. Verify, on the status page and with traffic.**

- Both apps are clustered.
- Every member is ready, with no lag against any origin's `high_water` (§12.2).
- Each npcd world has an authority and its NPC leases are lent.
- A zend conversation started through the gateway is claimed by a member, and survives
  that member's Ctrl-C by moving to another (§12.4).
- A member with its network pulled serves its own listener locally, and on reconnect
  its turns appear after the group's (§5.8, §6.7).

**5. A second gateway**, only after gateway peering is in (§13.4):

- the same `session.key` and OAuth client on both;
- `cluster.peers` naming each other;
- both behind the public names;
- every member restarted with both `--cluster` URLs.

**Rolling back**, at any step:

1. Stop the members.
2. Restore the substrate copies from step 0, where one was taken. On `.5` none was: the
   standalone zend of the same build opens the adopted substrate as it stands.
3. Restart each daemon with its old launch line, without `--cluster`.

The gateway needs no change: with no members it is back in dumb mode, routing to the
same configured upstreams as before.

---

