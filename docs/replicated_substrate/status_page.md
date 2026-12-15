*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 12. The gateway status page

`GET /gateway` serves the page and `GET /gateway/status.json` its data. Both are on
every host, merged ahead of site routing, and admin only. The data also answers a
caller presenting the **status key** as `Authorization: Bearer <key>`: a server-side
secret, written by `web --new-status-key <path>` and named by the `cluster:` block's
`status_key_file`, so a script or an operator at a shell reads how the cluster stands
without a browser session (`web/src/cluster/bearer_key.rs`). It reads the status and
nothing else, and it is its own key, never the group key, so it admits no member.

The **ops key** is the same kind of secret with an admin's reach: written by
`web --new-ops-key <path>` and named by the `cluster:` block's
`ops_key: {file, admin}`, a caller presenting it is the admin `admin` names on every
route of the gateway's own — the page, `drain-gateway`/`undrain-gateway`, every
upgrade command (§12.4), and the member commands the page sends — and on every route
of the sites it serves, and that admin is the identity the gateway names to the member
a request goes to, so the role table must list it (`web/src/cluster/ops_key.rs`). A
request a member forwarded up is never lifted by a key it carries: the member vouches
for its callers by its own rules. Neither key leaves the gateway: a request presenting
either, accepted or not, is forwarded without its `Authorization` header. **The ops key
is honoured only from the estate's own machines** — loopback or the LAN, by the
connection's peer (`guard::LocalPeer`): it never expires, so honoured from the internet
one leak of it would be a permanent admin. The ops key
exists for an operator watching the cluster from a shell — Pulse, the logs, every app's
own routes, as an admin sees them — and for the emergency that cannot wait for a
sign-in: whoever can read the key file on the gateway's box — the same person who can
replace the binaries keep runs there — rolls a bad build back from a shell:

```text
# the plan: which members install what, and the builds it rejects
curl -X POST -H "Authorization: Bearer $(cat ops.key)" \
     -d '{"app":"zend","build":"<previous count-hash>"}' \
     https://<gateway>/gateway/upgrade/rollout
# confirmed: the plan's source proposes rollout/<app>/<n>, which moves the floor
curl -X POST -H "Authorization: Bearer $(cat ops.key)" \
     -d '{"app":"zend","build":"<previous count-hash>","confirm":"<previous count-hash>"}' \
     https://<gateway>/gateway/upgrade/rollout
```

A member's own `rollback` refuses a build below the floor — the member would be
admitted only to be upgraded straight back — so a downgrade is always this `rollout`,
which rejects the bad build and lowers the floor with it. tokera.com's top bar links to
it as **Cluster** beside the signed-in name, for an admin or a creator only:
`/auth/me` carries the caller's `role`, and `common/lib/auth.js` offers the link where
the page would not be refused. The gateway resolves roles from `host/roles.yaml` itself
— the table every daemon compiles in — named by `web.yaml`'s `roles_file:` and read into
`Config.roles`, so the gateway and the daemons cannot disagree about who is an admin. The
page polls once a second.

**Every coordination decision in this design is visible here**: membership, floors and
locks, modes, claims, world and NPC leases, generations, catch-up, retransmit and
tombstone expiry. That includes the ones only a member can see.

### 12.1 What members report: `COORD`

A gateway sees its own queues, the claims it is told and the Paxos frames it carries. It
cannot see a member's generation, its acceptor state, the promises and acceptances its
proposals gathered, or how far it has caught up. So each member sends a `COORD` frame on
every socket: every 2 s, at once when its mode changes or a maintenance command starts
or ends, and within a second of any other change (`replicate/coord.rs`). Its body is the
JSON of `cluster::coord::CoordState`, fields in declaration order, so one state has one
encoding; the gateway diffs each against the member's previous report — kept across its
sockets, so a member that reconnects is logged for what changed while it was away — and
writes the differences to the coordination log (`gateway/coord_log.rs`).

| Field | |
|---|---|
| `mode` | joined, cut off for this app, rejoining (catching up, taking its generation or waiting for a quorum to), reloading after a turn ranked below one it held (§6.6), draining (§12.4), upgrading below the floor (§3.5), in disconnected mode for which npcd worlds (§9.4), or **in fault mode** (§7.7). Fault outranks draining, and draining the rest. Whether it holds writes from while cut off is `detached` beside it. A member *lagging* (§4.4) is the gateway's own judgement, shown from its queues |
| `upgrade` | `cluster::coord::UpgradeView` (`upgrade/runtime/view.rs`): its kind and platform; what its build opens — log format, the record census of its substrates, model — against which a build is checked (§3.9); every artifact it holds (`holds`: build, kind, platform, size, SHA-256, and whether it runs, keeps, verified or offers it); its kept builds with their bytes; the fetch in progress (build, kind, bytes against size, resumes); as a candidate, its build, the verdicts each gateway sent and what it proposed; its `step` in an install (waiting, upgrading, installing, stranded); why it is stranded; the failure its last install was restored from, with the new process's last log lines; the builds it refuses; the group's latest verdict on each build (`verdicts`: build, number, verdict); the latest `rollout/<app>` decision it holds (`rollout`: number and decision); and whether the app's rollout is paused |
| `fault` | in fault mode: the reason (disk full, or certification failed), the volume's free space against the floor, since when, what it gave up (claims, worlds, characters), that it is still voting and the vote journal's slots in use, and space freed since |
| `gen` | its current generation, the generation it took at its last rejoin, and the greatest `gen/<k>` decision it knows (§6.7) |
| `deferred` | records it holds back because its build does not decode their type, by type and origin (§6.5) |
| `clusters` | every `--cluster` it was given, with each one's socket state, so every gateway can show the others' view |
| `paxos` | for each key it proposes for, holds, or has voted on: the round in progress, its ballot and phase, the members that promised or accepted it, and the higher ballot a `NACK` beat it with; a lease's remaining term on its own clock; and as acceptor, its promised and accepted ballots. With them its `max_members` and quorum (§5.9) |
| `worlds` | each world it hosts: its role there — authority, replica or disconnected — with its epoch as authority and since when; the handover it waits on, `<origin> through <oseq>`; and, as the world's authority, every lease it lends (§9.2–§9.4) |
| `npc_leases` | the NPC leases it holds, by world, with expiry (§9.3) |
| `claims` | the sticky keys it holds, with epochs (§5.4) |
| `applied` | per origin: `applied_through`, gaps, and the origin's announced `high_water`, so a lag shows as a number (§7.1) |
| `outbox` | its own events unsent and in flight (§6.3) |
| `catchups` | each catch-up in progress: its socket and why it runs, its answerer, records fetched against wanted and skipped as held, and bytes fetched against wanted (§7.2) |
| `tombstones` | timeline tombstones held, how many a full compaction has run past and so wait only for their age, and the deleted set's entries (§6.8) |
| `disk` | the substrate's volume: free and total bytes, and the fault floor (§7.7) |
| `commands` | the last 8 maintenance commands run on it: job, command, arguments, who ran it, when, and how it ended (§12.4) |

Two of these are not the member's to report: the gateway measures a member's **clock
offset** itself, from the `now_ms` of its `HELLO` against its own clock at admission
(§3.4), and shows it on the member's row. An agent, with no substrate and so no
replication, still sends `COORD`, every 2 s, so its `upgrade` view reaches the page.

### 12.2 The page

The page is laid out for operating, top to bottom: a one-line summary and a **Needs
attention** list naming each problem in a sentence (faults, lagging or stranded members,
a failed candidate, an app still loading, recent refusals), the headline figures, one
card per **app** with its members and their actions, **Builds and upgrades**, the
**Activity** of the commands run from this page, and the blocks below under
**Diagnostics**, each a section closed until opened. It wears tokera.com's own bar and
stylesheets.

| Block | Shows |
|---|---|
| **Apps** | For zend, npcd, agent and the services (`keep`, `mcp`, `zenj`, `battlecities`): the **mode** (dumb or clustered) and when it last switched (§5.7); the build floor (count, hash, the node that set it) (§3.5); the model lock (§3.6); the member count and how many are ready; **`max_members` and the quorum**, the greatest any member reports while they converge (§5.9). Whether it was raised or set lower, and by whom, is in the log. The pending floor and its grace countdown, or *loading* while the candidate loads (§3.5). keep is the failsafe, listed as itself: no quorum, no rollout, no certification |
| **Upgrades** (§3.8, §3.9, §3.11) | Per app, the candidate build with its node and state (loading, certifying, passed, passed with gaps, no opinion, failed), the grace countdown from when it became ready, how long since the floor last rose while that rollout lasts, and the builds the group certified and rejected. **Certification, per route:** samples live, baseline and mirrored; error rate for candidate and baseline; p50 and p95 ratios; mirror mismatch rate; the route's outcome and why; and the last mismatching pairs shown side by side. **Distribution:** each member's build (a local build the floor has passed marked *behind floor N*, §3.10), its install step, the fetch in progress with bytes and resumes, its kept builds and their bytes, why it is stranded or which install failed (with the new process's last log lines), and the builds it refuses; and *Roll out this build…* on each. Which members hold `upgrade/<app>` or a rollout's `parallel` leases is in the Consensus block. **Builds held:** every build any member runs, keeps, verified or offers, newest first, with each artifact's kind, platform, size and holders, rejected builds marked, and a *Roll back to…* action on each. The gateway commands for this block sit here (§12.4), with the plan a `rollout` answers shown for confirmation. |
| **Faults** (§7.7) | Members in fault mode, at the top of the page and in red: reason, free space against the floor, since when, what each gave up, its unsent events, space freed; and members within 2× of the floor, as a warning before they fault |
| **Members** | For each one: node, host, build (`count`, `hash`, and for a local build its `local` digest, flagged *local*), power and weight, idle, free slots, state (loading — connecting or catching up — / ready / upgrading / draining / **fault**, and *lagging* beside it), its `mode` and `gen`, free disk on its substrate's volume, session, time connected, clock offset, the last close; and its `clusters` column, the socket state to every gateway it was given, which is what explains a member this gateway sees and another does not |
| **Generations** (§6.7) | Per member: its mode, the generation it writes under, the one its last rejoin took, the greatest decided, whether it holds writes from while cut off, and the records it defers for a type its build does not decode (§6.5). Each rejoin, the generation it took, and each reload are in the log |
| **Claims** (§5.4) | Live claims, with key, holder and epoch, as this gateway has been told them. Each claim taken and released is in the log; `409`-then-`503` answers are counted under Traffic |
| **Consensus** (§5.9) | Every Paxos key each member knows — leases and decisions alike: the round it has in progress, its ballot and phase, the members that promised or accepted it, the ballot a `NACK` beat it with, a lease's time left, and **its acceptor's promised and accepted ballots**, as reported in `COORD`, so a split vote shows member by member. Beside them, the leases this gateway's tie-break acceptor counts as armed (`tiebreak_leases`: app, key, holder, seconds left), so a member refused by the gateway's promise shows whose lease refused it (§5.9) |
| **World leases** (§9.2; chunk 7) | For each npcd world: its authority and term left; the member rendezvous names as proposer, flagged where it is not the authority; worlds with no holder, and why (no quorum reachable, a term still running out); handovers in progress, with the `through` the new proposer is waiting on |
| **NPC leases** (§9.3; chunk 7) | Per world: characters by holder and expiry; characters held by members now away, which are not lent again until those members return; forced admin releases |
| **Disconnected worlds** (§9.4; chunk 7) | Members running worlds in disconnected mode: which worlds, which characters, since when |
| **Replication** | For each member and origin: `applied_through` against `high_water`, how far behind that is, and the `oseq`s missing below the top (§7.1). Per member: its outbox, unsent and in flight (§6.3); this gateway's queues to it — live and catch-up bytes, live events skipped while it lagged, catch-up frames dropped at the cap (§4.4) |
| **Recovery** | Per member: records applied and refused, catch-ups asked, catch-ups answered and records fetched for others, events retransmitted, reloads; and each catch-up in progress — its socket, why it runs, its answerer, records fetched against wanted and skipped as held, bytes (§7.2). Each catch-up starting and finishing, and each full resync's offer (§7.5), is in the log |
| **Tombstones** (§6.8) | Per member: timeline tombstones held, those waiting only for their age, and the deleted set's entries. Each expiry is in the log |
| **Traffic** | Open streams, requests per second, and the share of each dispatch class (§5.2); aggregates answered and members past their deadline (§5.5) |
| **Failures** | HTTP exchanges failed by a dropped socket in the last hour, split into failed before the response head and aborted mid-body (§5.6) |
| **Agents** (§11; chunk 8) | Cores, load, jobs queued and running, toolchains and repositories |
| **Peers** (§13.4) | This gateway's node; each peer linked, with its build, which end dialled, and whether the link is over verified TLS; each configured peer's dial state and last close; peerings refused and why (a disagreeing session key or OAuth client among them); certificates per site and gateway (`not_after`, digest, any gateway behind); each site's orderer and the gateway ordering it now; challenges outstanding with peer acknowledgements; the shared ledger |
| **Refusals** | The last 100 handshakes refused, with code, node, host and reason. That covers 4401 proof, 4410 build, 4412 model, 4417 clock, and the others (§3.4); members admitted to upgrade below the floor are listed in Upgrades, not here |

### 12.3 The coordination log

Under the blocks, a **log of every coordination decision** this gateway made or was told
of, newest first, kept for 24 hours in memory and filterable by app, member, world or
key:

- a member admitted or refused (code, reason), and a socket closed (code);
- a mode switch, dumb or clustered (§5.7);
- a newer build starting a grace period; a build floor raised at its deadline or by
  `raise-floor`, and who it closed; a pending raise cancelled (§3.5);
- a candidate loading, ready, certifying, passing or failing, with the figures that
  decided it; a build offered, an artifact fetched, resumed, verified or failing its
  hash; each rollout step per member; an install failed and restored; `rollback`,
  `certify-anyway` and `reject-build` (§3.8, §3.9); a forced rollout's plan, its
  decision, the builds a downgrade rejected, and a rollout superseded (§3.11); kept
  builds pruned (§3.9); the model lock set and cleared (§3.6);
- a claim taken, moved or released (§5.4);
- a Paxos step, from the frames this gateway carries: a round prepared, promised,
  refused with a `NACK`, proposed, accepted; and, as members report it, a lease gained,
  renewed, released or run out, and a value decided (§5.9, §9.2);
- `max_members` raised, or set lower and by whom (§5.9);
- a member entering fault mode (reason, free space, what it gave up) and leaving it
  (§7.7);
- an NPC lease lent, its move to another member asked and made, or force-released
  (§9.3); renewals are not logged, and a lease held while its holder is away shows in
  the NPC leases block;
- a world's authority gained, handed over or lost, and a handover waited on (§9.2,
  §9.6);
- a member cut off, rejoining (each step), waiting for a quorum, and the generation it
  took (§6.7); a reload and its cause (§6.6);
- a member admitted to upgrade below the floor, and how its install ended (§3.5); a
  member lagging and caught up again (§4.4);
- a world entering or leaving disconnected mode (§9.4);
- a catch-up started and finished, and a full resync after a restart (§7);
- tombstones expired (§6.8);
- a peer gateway linked, refused (digest mismatch) or lost; an order started; each
  order step; a certificate pushed or pulled (§13.4).

Each entry names the gateway it came from. Two active-active gateways' logs, read side
by side, show the same decisions from both ends.

The counters, the `COORD` table and the log live in the gateway's cluster module
(`cluster/src/gateway/`: `traffic.rs`, `coord_log.rs`, `paxos_log.rs`, `world_log.rs`)
beside the queues and tables they describe.

Each gateway's page shows that gateway's own view, plus what every member reports about
all its clusters. A disagreement between gateways (members, modes, floors, accepted lease values)
therefore shows on both pages, together with the member reports that explain it.

### 12.4 Maintenance commands

The page runs maintenance from each member's **Actions** sheet: the commands below in
groups (traffic, process, data, storage, checks, builds), each with what it does in a
sentence and only the inputs it takes, run on that member or on every member of its app.
A destructive one is armed only once the member's host name is typed in the sheet, and
runs on one member at a time. An app card opens its `set-quorum`; a rollout is chosen,
shown as a plan in sentences, and confirmed by typing the build.

**Every command is a route on the member.** It is `POST /v1/cluster/command/:name`, in
the host crate (`host/src/commands/`), admin only, its body an optional
`{ app, from, max_members, confirm, build, builds, keep, newest, plan }`. The page sends it through
`/gateway/member/<app>/<node>/v1/cluster/command/…` (`web/src/cluster/page.rs`), which
forwards only `/v1/cluster/…` down that member's socket — the page is served on every
host, so the member is named by app rather than by the host it was reached on. An
admin's `x-tokera-node` (§5.2) reaches the same route through a site. "Every member"
sends it once per member. The same route works on a member's own listener, so a command
can be run without a gateway: with `curl`, or on a member that is cut off. A daemon
without `--cluster` serves it too; the commands that act on a cluster then refuse with
the reason.

| Command | What it does | Built from |
|---|---|---|
| `drain` | Stop taking work but stay connected. Releases every claim, world lease and NPC lease, the way fault mode does (§7.7). The gateways route nothing new to it. It keeps sending its own events and answering fetches. | fault mode's hand-back |
| `undrain` | Take work again, after a catch-up. | |
| `restart` | `drain`, wait for in-flight requests and the outbox to empty (bounded at 60 s), flush and commit the log, close its sockets with `1001`, then relaunch the same binary with the same arguments. | `LaunchSpec::capture` / `relaunch` (`cluster/src/launch.rs`), which `self_heal` and the upgrade's swap use too, one-shot flags dropped |
| `shutdown` | `drain`, flush, close with `1001`, exit. Nothing restarts it. | |
| `compact` | A full `compact()` of its substrate (`persistence/compacting.rs`), run drained: a member not already drained drains for it and undrains after. Refused in fault mode, and refused when free space is below the substrate's live size, because the scratch copy needs it. | zend's `--compact-substrate` (`zend/src/loading.rs`) as a command |
| `maintain` | One incremental maintenance pass: Drop, Compact or Combine, as the planner picks (`persistence/maintenance/mod.rs`). Allowed in fault mode only as Drop. | zend's `POST /v1/substrate/zend/maintenance`, which it replaces, in the host so npcd has it too |
| `expire-tombstones` | The tombstone expiry check (§6.8), which runs inside a full compaction: when any tombstone has had a complete compaction run past it, a `compact` as above, reporting how many expired; otherwise it says none can yet. | |
| `audit` | The read-only liveness walk: what maintenance counts as live against what it carries (`candle-conversation/src/persistence/liveness_audit.rs`), over the newest `newest` sealed segments when given. Reports, changes nothing. | |
| `self-check` | zend only: ask every stored conversation whether it is intact, reporting and tombstoning nothing. | zend's `--self-check` (`zend/src/self_check/`) |
| `catch-up` | Run a catch-up now (§7.2), from the member the gateway picks or from one named. | |
| `resync` | Run the full resync now (§7.5): catch up, then offer what it holds. | |
| `rejoin` | Close and re-dial every socket for the app. A test of the reconnect path. | |
| `check-disk` | Re-measure free space now, and leave fault mode if it allows (§7.7). | |
| `release-leases` | Hand back its world and NPC leases without draining otherwise. | |
| `set-quorum` | Write `cluster/max_members` lower, to the given number (§5.9). | `PUT /v1/cluster/quorum` |
| `offline` / `online` | `offline` behaves as if the network were down: it dials no gateway that is not on this machine, fetches nothing from the internet and serves only loopback callers, closing its sockets now. It is kept across restarts until `online` (`cluster/src/offline.rs`). | |

**How a command runs.**

- **It answers at once** — `202` with its job id and stream — and its progress streams
  on `GET /v1/cluster/command/job/:id`, in the NDJSON form npcd already uses
  (`npcd/src/ndjson.rs`): a `started` line with its arguments, a `step` line per
  step, and exactly one terminal line, `done` with the result or `error` with the
  reason. The page shows each job as it streams. A member keeps its last 32 jobs.
- **It refuses with the reason** when the member is in the wrong state: `compact` in
  fault mode, `undrain` while catching up, anything while another command is running —
  one command runs per member at a time (`409`). A request the member cannot parse is
  `400`, a body with an unknown field `422`.
- **A destructive command needs its target named twice.** For `shutdown`, `set-quorum`
  and `prune-builds`, the page asks for the member's host name
  typed out, and sends it as `confirm`. For `rollout`, it asks for the build's
  `count-hash`. A request without the matching name is refused.
- **Every command is in the coordination log** (§12.3): the member reports its last 8
  commands in `COORD` — who ran it (the caller's email, or `local`), with what
  arguments, and how it ended — and the gateway logs each as it starts and ends.

**Ctrl-C drains first.** The first Ctrl-C, or `SIGTERM` on Unix, runs the same sequence
as `shutdown`. Without `--cluster`, `shutdown_signal` (`host/src/process.rs`) resolves on the
first Ctrl-C and lets the HTTP server drain its in-flight requests. With `--cluster` it
now does, in order:

1. **`drain`.** It hands back every claim, world lease and NPC lease, and stops its
   characters at their next turn boundary. The gateways stop routing new work to it the
   moment its `CAPACITY` and `COORD` say so.
2. **Flushes and commits** the log: everything its tenants handed the writer is on disk.
3. **Waits**, bounded at 60 s, for its outbox of unsent and in-flight events to empty,
   so what it wrote reaches the group before it goes (`host/src/cluster/leave.rs`).
4. **Finishes the requests in flight** — its own listener's, as the HTTP server's
   graceful stop does, and those the gateways sent over its sockets. A request that can
   append (anything but a `GET` or `HEAD`) counts until its response body ends, and the
   member waits, bounded at 300 s, for none to be left (`host/src/cluster/in_flight.rs`).
   A turn streaming its reply rides one of those sockets; closing it first cut every
   such turn mid-stream. A `GET` — a log tail, a follow of a live reply — never ends on
   its own and is not waited for.
5. **Closes its sockets with `1001`.**
6. **Runs the tenants' existing shutdown** (`docs/shared_model_host.md`).

`shutdown` and `restart` run the same sequence (`host/src/stopping.rs`); `restart` then
starts the same binary with the same arguments, one-shot flags dropped.

The handover is complete before it exits: conversations it held move to other members,
which catch up to its last write, and its worlds go to the next proposer at once. They
do not wait out a term.

**A second Ctrl-C still aborts at once** (`exit(130)`), the escape hatch the code already
has for a drain that wedges. Whatever was not handed back then falls to the normal
rules: claims lapse with the member, world leases run out after their term (§9.2), and
unsent events go out when the member next starts (§7.5). Ctrl-C on a daemon without
`--cluster` behaves exactly as today.

The loading page shows the drain as it runs, with each step and what is left: while the
process stops, every tenant's `/v1/status` line is loading again, its load the stop's
step. So a Ctrl-C at the console is visible to anyone watching the member's own page or
the gateway's.

**Upgrade commands on the gateway**, in the Upgrades block: `POST
/gateway/upgrade/<name>`, admin only, beside the page (`web/src/cluster/upgrades.rs`),
its body `{ app, build, from, targets, parallel, confirm }`:

- **`raise-floor` / `cancel-floor`** are this gateway's own. `raise-floor` ends an app's
  grace period now: the gateway sends its verdict at once, and the floor rises when the
  group certifies the build, or when `certify-anyway` accepts it (§3.5). It is refused
  while the candidate still loads, or once its verdict is sent. `cancel-floor` discards
  the pending floor; the candidate stays on its build.
- **`certify-anyway` / `reject-build`** settle a build by hand (§3.8). Gateways hold no
  Paxos state, so the gateway sends each to a ready member of the app as that member's
  own command, and the member proposes a verdict under the next
  `certify/<app>/<count>-<hash>/<i>`, which overrules the certification's. The first
  accepts the build: it resumes distribution and rollout, and a candidate in fault mode
  for it leaves fault mode. The second keeps the build rejected: the candidate is put in
  fault mode, any other member on it drains, and its downloads and part files are
  removed everywhere.
- **`pause-rollout` / `resume-rollout`** hold or release the automatic one-at-a-time
  install (§3.9), sent to a member the same way, which proposes `pause/<app>/<n>`.
- **`rollout`** forces a chosen build onto the app, from a chosen member: `{ build,
  from, targets, parallel }` (§3.11). It is the command behind both *Roll out this
  build…* on a member's row and *Roll back to…* in the Builds held list. It answers with
  the plan first (`gateway/upgrades/plan.rs`), and runs only when the build's
  `count-hash` comes back as `confirm`: the gateway then sends the plan's decision to the
  plan's source member as its `rollout` command, which proposes `rollout/<app>/<n>`. The
  plan names every member it would restart, skip or strand.

A command sent to a member answers with that member's job and node, and the page
follows its stream like any other member command.

**Member commands for upgrades**, in the member menu, each one also the route the gateway
sends the commands above to:

- **`certify-anyway` / `reject-build`** `{ app, build }`, **`pause-rollout` /
  `resume-rollout`** `{ app }`: propose the decision, and finish once the group holds it
  (bounded at 10 s, refused without a quorum).
- **`rollout`** `{ app, plan, confirm }`: decide a confirmed plan as `rollout/<app>/<n>`,
  then, for a downgrade, a rejecting verdict on each build it rolls back from, and an
  accepting one on the rolled-out build if the group had rejected it.
- **`rollback`** `{ build? }` puts this one member on another build by the same in-place
  swap. It takes the previous build by default, or any build it keeps in `builds/`,
  chosen from the menu (§3.9). It takes `upgrade/<app>` like a rollout step. To roll
  back every member, use `rollout`, which also moves the floor. A single member rolled
  below the floor would be admitted to upgrade and put straight back on the floor's build
  (§3.5), so `rollback` refuses a build below the floor and says to use `rollout`.
- **`prune-builds`** `{ builds | keep, confirm }` deletes kept builds from `builds/`:
  those named, or all but the newest *k*. It never deletes a build that a rollout
  targets. It is destructive, because it removes the way back, so the host name is typed
  to confirm it.
- **`upgrade-now`** installs the newest verified build above its own at once, taking
  `upgrade/<app>` like the rollout does.

**Gateway commands**, for maintaining a gateway itself:

- **`drain-gateway`** stops admitting sockets and tells its members, by closing them with
  `1001`, to carry on through their other clusters. It then waits for its in-flight
  requests (bounded at 60 s) so it can be restarted without failing a request.
- **`undrain-gateway`** reverses it.

These two are the gateway's own, not a member's: `POST /gateway/command/drain-gateway`
and `/undrain-gateway`, admin only, beside the page (`web/src/cluster/page.rs`), with a
button for each in the page's header.

---

