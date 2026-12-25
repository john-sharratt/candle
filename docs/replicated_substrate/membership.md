*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 3. Membership

### 3.1 The endpoint

`GET /v1/cluster/:app` with an HTTP/1.1 `Upgrade: websocket`, where `:app` is one of
`APPS` (`zend`, `npcd`, `agent`, and the services `keep`, `mcp`, `zenj` and
`battlecities`; `cluster/src/gateway/hub/constants.rs`) — `gateway` is the peer link of
§13.4. Merged ahead of site routing on every host, like `/auth/*`
(`web/src/cluster/endpoint.rs`), on **both** entrances: the internet path arrives through
Cloudflare on the plain entrance (`docs/deployment.md` topology), a LAN member may dial
the HTTPS entrance on `:9443`. HTTP/2 and HTTP/3 cannot carry it (§1.1) and refuse it
with `426`.

### 3.2 Dialling

Host flags (`host/src/cli.rs`; `--tombstone-retention` is zend's in `zend/src/cli.rs` and npcd's in `npcd/src/tenant/mod.rs`), also accepted in `motherd.yaml`'s `host:` section:

| Flag | Meaning |
|---|---|
| `--cluster <urls>` | One gateway, as one or more URLs separated by spaces, in priority order — the ways this machine reaches that gateway (*paths*, below): `https://gateway.tokera.local:9443 https://gateway.tokera.com:9443` dials the LAN name first and the internet name when it fails. Each URL is a host name or an IP. **Repeatable** — one per gateway, for high availability. Never two `--cluster`s for one gateway: each would replace the other's socket (4409, §3.4). Absent: the daemon runs standalone, as today, and never opens a socket. |
| `--cluster-name <host>` | The name a gateway's certificate is verified against, whichever path dials it; default: each URL's host. |
| `--group-key <file>` | The group key file (§13.1). Required with `--cluster`. |
| `--tombstone-retention <days>` | How long a tombstone record stays in this member's log before it shrinks to an entry in the deleted set (§6.8); default 30. Disk only: it changes no result, so members need not agree on it. |
| `--cluster-quorum-max <n>` | Write `cluster/max_members = n` as a *set* at startup, lowering the quorum's base (§5.9). For retiring machines for good, or knowingly running with less safety. |
| `--keep-builds <n>` | How many previous builds the member keeps for rollback (§3.9); default 5. |

The member upgrades an `https` request to the WebSocket (`wss` on the wire). The TLS
client verifies the gateway's Let's Encrypt certificate against webpki roots — never
`self_signed`. An `http://` cluster is refused unless its host is loopback.

**One socket per app per cluster.** A `motherd` given two clusters holds four sockets:
zend and npcd to each. Every socket runs its own handshake, keep-alive and reconnect
loop. A member is *joined* to an app while at least one of that app's sockets is
admitted. It is *ready* (§7.2) once caught up through any of them.

**Reconnect.** After any close that is not terminal (§3.4), that socket waits and dials
its cluster again. The member's other sockets are unaffected. Delay `d` starts at 250 ms and doubles per consecutive failure, **capped at
8 s**; each wait is drawn uniformly from `[d/2, d]` so a gateway restart does not
reconnect every member in the same millisecond. An admission resets `d`. Keep-alive: a
`PING` every 15 s each way; 45 s without hearing from the peer closes the socket as dead,
with 1001 (Cloudflare's idle timeout is far longer than 15 s). Hearing is a frame, or the
bytes of one still arriving: a `PING` waits behind a mebibyte fragment, which over a link
of a few kilobytes a second takes minutes to arrive whole, from a peer alive throughout.
Counting only whole frames closed such a socket every 45 s, and the catch-up it carried
started over on each redial and never finished. A transport that cannot report its reads
counts whole frames. The handshake
holds to the same 45 s: a peer silent that long mid-handshake is closed 4400.
**This end's owner is held to it too.** The reader hands each frame to the session's
owner through a bounded queue, and while it waits there it reads nothing — answers no
`PING`, sees no close, runs no silence check. An owner that takes no frame for 45 s
closes the session 1001 (`Ended::Stalled`, "this member took no frame … for 45 s"), so
the member redials and the stall is logged each time. Unbounded, a WhiteWorld whose
tenants stopped taking frames reported both sockets `admitted` with no close for an
hour, the gateway long gone and 27,229 events queued (2026-11-20).

**Paths.** A cluster's URLs, in order, are its *endpoints*. Each endpoint's host is
resolved afresh at every dial, and every address it resolves to is one *path*: a name
with two A records (`gateway.tokera.local` → `.4` and `.5`) is two paths of equal rank,
and a later endpoint ranks below every path of an earlier one. A socket runs on one path
at a time. The gateway sees a member by its node alone, so a socket that comes back on
another path is the same member, its old socket replaced (4409).

- **Dialling.** One dial tries the paths in rank order, skipping those cooling down, and
  takes the first that completes TCP, TLS and the WebSocket handshake, each within 10 s.
  The cooling paths are tried last, the soonest out of its cooldown first: by the time the
  paths ahead have timed out, it is the likeliest to answer. So a member never refuses to
  dial. Only when every path fails does the dial fail, and the reconnect delay above
  applies. Every dial is logged with its path; a path that was well failing to dial is
  logged as a warning, a failing one again only at debug.
- **What cools a path.** A path that fails to connect, drops mid-handshake, or carries a
  session that ends dead (45 s without a frame) takes a strike. A path *connecting and
  then going silent* is the fault this catches: a link that passes the handshake and
  stalls under bulk traffic. Its cooldown is 30 s, doubling per consecutive strike, capped
  at 30 min. A session that lasts 10 min clears its path's strikes. A dropped transport or
  a close the gateway sent is no strike: a gateway restart is not the path's fault.
- **Returning.** While a socket runs on a path below the best endpoint, every 60 s it
  probes the best-ranked path of a better endpoint not cooling (TCP and TLS). When the
  probe succeeds, the socket closes itself 1001, "returning to a better path", and the
  reconnect dials that path first. A failed probe is a strike. Paths of one endpoint are
  equals: a socket never leaves one A record for another that is still well.
- **Each socket keeps its own.** The zend and npcd sockets judge their paths apart: a
  bulk stall on zend's says nothing of npcd's.
- **Sources.** A machine with two links to one network — BlackWorld's wired `.4` and
  wireless `.5` on one /24 — sends a connection the system routes out of its preferred
  link whether or not that link works, so a dead preferred link black-holes every
  connection the machine starts. A path is therefore also *from* an address: each
  destination is dialled from each of this machine's addresses (up, not loopback, not
  link-local) of its family — only those on the destination's network when there are
  any — bound to it, the address the system would choose first. A destination on this
  machine is dialled unbound, as is any destination with one candidate source: a machine
  with one link dials as it always has. A failure to *reach* — the bind or the TCP connect
  failing — also makes its path's source **suspect**: its paths to every destination are
  dialled after every path from a source that is not suspect, until a session opens from
  that same source — a success from another source clears nothing. A fault after the
  connect — TLS, a handshake, a session gone silent — cools only its path: the source
  reached, and the stall is the far end's.

**Seeing a member held back.** A member admitted below the floor takes no traffic and
replicates nothing until it holds the floor's build (§3.5), so its `/v1/status` says so
per app under `upgrade`: `below_floor` (the floor's `count-hash`), `step`, `stranded`, and
`fetching` (`bytes` of `size`, and how often it resumed). A fetch stuck at 0 bytes is a
member that cannot reach the build, not one that is slow to rejoin.

### 3.3 Handshake

Nothing but these frames crosses the socket before `ADMIT`: no API stream, no substrate
event, no catch-up.

```
member                                               gateway
  HELLO { proto, app, node, host, build, model?, power, repos, now_ms, nonce_m } ──▶
  ◀── CHALLENGE { nonce_g, proof_g }
        proof_g = HMAC-SHA256(K, "tokera-cluster/1 gateway" ‖ app ‖ node ‖ nonce_m ‖ nonce_g)
  member verifies proof_g; a mismatch closes the socket: this is not our gateway
  PROVE { proof_m } ──▶
        proof_m = HMAC-SHA256(K, "tokera-cluster/1 member" ‖ app ‖ node ‖ nonce_g ‖ nonce_m)
  gateway: proof → build floor → model lock → clock skew → node session
  ◀── ADMIT { session, members, claims, floor, routes_wanted, own_applied_through }
                                                             or a close with a code (§3.4)
  ROUTES { declared dispatch table } ──▶                     (§5.2)
  CATCHUP { since } ──▶                                      (§7.2)
  HAVE { applied set } ──▶          only on the first admission after a process start (§7.5)
```

- `K` is the group key (§13.1). Nonces are 32 bytes from the OS RNG; proofs are compared
  in constant time (the `hmac`/`sha2` pair `web` already uses for sessions,
  `web/src/auth/session.rs`). The labels bind direction and protocol version,
  so a member's proof can never be played back as the gateway's.
- `node` is the member's persistent 64-bit id (§3.7); `host` is a display name.
- `build` is `{ count, hash, local }` (§3.5). `model` is the `ModelKey` the substrate is
  bound to — the fields `same_model` compares, plus `describe()` for display; agents
  send none. `repos` feeds routing (§10.1, §11.2). `power` becomes the member's
  rendezvous weight (§9.5): its measured power, at least 1, or 0 for a member that takes
  no lease. Routing reads the live power in `CAPACITY` (§5.3), never this one.
- **One session per node.** A `HELLO` from a node that already has a session on this
  gateway for the app replaces it, once its proof passes: the old session is closed
  4409 and its streams fail as §5.6 says. A socket that drops and is re-dialled at once
  is therefore admitted at once, not after the old session's 45 s keep-alive runs out.
  Two live processes cannot share a node, because a copied substrate re-mints its node
  (§3.7), so the newer session is always the same member.
- Failed proofs are counted per source IP; more than 10 in a minute holds that IP's
  handshakes off for a minute.

### 3.4 Close codes

| Code | Meaning | Member then |
|---|---|---|
| 4400 | Malformed frame or protocol violation | reconnects (backoff) |
| 4401 | Proof failed (either direction) | reconnects (backoff); the loading page names it |
| 4409 | Replaced: a newer session of the same node was admitted (§3.3) | nothing: this socket is the stale one, and the member is already connected through the new one |
| 4429 | Retry: this admission was not taken — another admission of the node was completing when its `HELLO` came, or more changed during its handshake than it could be brought up to date with (§5.4) | backs off and dials again: no session of the node displaced this socket for good. A member that knows no 4429 backs off from it as from any code it does not know |
| **4410** | **Build superseded, and no way to upgrade:** `build.count` below the app's floor, and no build at the floor fits it (no artifact for its kind and platform, or the checks of §3.9 fail); or a member left behind when a rollout ends: stranded, or its install failed (§3.5, §3.9). A member below the floor that *can* take the floor's build is admitted to upgrade instead (§3.5) | **closes that app's sockets to every cluster and stops reconnecting** until the process is replaced by a rebuilt binary — a build any cluster has superseded serves on none |
| 4412 | Model mismatch: the app's group is locked to another model. A new model is moved to by hand, not by an upgrade (§3.6) | reconnects at the 8 s cap; admitted once the group empties and the lock clears |
| 4417 | Clock skew: `HELLO.now_ms` is more than 60 s from the gateway's clock. A clock far ahead would drag every member's `hlc` with it (§6.2), and Paxos lease terms and tombstone ages read the clock (§5.9, §6.8) | reconnects at the 8 s cap; the loading page names the skew |
| 4426 | Protocol version unsupported: a member ahead of its gateway, or behind it with no build to take (§3.5) | reconnects at the 8 s cap; admitted the moment either end moves, with no restart |
| 1001 | Gateway shutting down | reconnects |

Every close carries a reason string naming the values involved — e.g.
`build 4812 (a1b2c3d) is below the npcd floor 4815 (9f8e7d6), set by node 3f… on .6;
rebuild` — which the member shows on its loading page and in `/v1/status`.

### 3.5 The build floor

- **The version** is embedded at compile time by a `build.rs` in the `cluster` crate
  (§5.1), which every member links. It has three parts:

  | Part | Value | Moves when |
  |---|---|---|
  | `count` | commits on `origin/main` that HEAD contains: `git rev-list --count $(git merge-base HEAD origin/main)` | a pushed commit is fetched and built. A local commit does not move it. |
  | `hash` | `git rev-parse --short` of that merge base | with `count` |
  | `local` | empty when the build's **inputs** — the workspace `Cargo.toml` and `Cargo.lock` and every workspace crate's directory — are exactly the merge base's. Otherwise a digest of how they differ: the working tree's diff against the merge base (`git diff <base> -- <inputs>`) and the untracked input files. A file outside the inputs (a doc, a tool's lock file) cannot change the binary and does not make a build local; and the same sources on the same base give the same `local` however they were reached — committed locally, left uncommitted, or built again | an edit, local commit or new file among the inputs |

  The build script reruns on `.git/HEAD`, the refs `HEAD` and `origin/main` name,
  `.git/packed-refs`, the workspace `Cargo.toml` and `Cargo.lock`, and every workspace
  crate's `src/`, `Cargo.toml` and the UI directories, but not `target/`. So `local` is
  accurate to the build: a binary built from edited sources always says so. `local` is
  the first 16 hex digits of a SHA-256 over the input diff and the untracked input
  files; a tree with no git or no `origin/main` is count 0, hash `none`, and a local
  build named by HEAD's history as well (`cluster/src/version/compute.rs`).

  The version therefore changes with any edit in the workspace, and every crate that
  links `cluster` rebuilds with it. Nothing below the daemons may link it for that
  reason: the applied set both the substrate and the protocol name lives in its own
  dependency-free crate, `applied-set`.
- **A build with `local` set is a *local build*** (§3.10). The floor, the grace period
  and the upgrades compare `count` only.
- **The floor is per app.** Other apps are untouched (D1).
- **A member below the floor upgrades on admission, if it can.** That is a member that
  was off or cut off while a rollout ran, or one started from an old binary.
  - The gateway admits it in the **upgrading** state (`ADMIT` then carries the floor)
    when some member connected to that gateway holds an artifact of the floor's build:
    running it, keeping it, or holding a verified download, as its `BUILD_OFFER`s and
    `BUILD_HAVE`s told the gateway (`gateway/upgrades/held.rs`). Otherwise it is closed
    4410. The gateway does not know the member's kind or platform, so the member makes
    §3.9's checks itself once admitted. One with no matching artifact, or whose checks
    fail, reports itself **stranded** in `COORD`, and the gateway closes it 4410 at once,
    with that reason.
  - An upgrading member reports `upgrading` in `CAPACITY`, takes no traffic, applies and
    sends no events, holds no claim or lease, makes no catch-up, sends no Paxos frame and
    does not vote. Its unsent events stay in its log, where the new build reads them
    after the swap.
  - It is sent `BUILD_OFFER` for the floor's build at once. It fetches it, or takes it
    from its own `builds/`, and installs it by the swap of §3.9 straight away. It takes
    no `upgrade/<app>` lease, since it serves nothing the app would lose.
  - The new process is admitted as an ordinary member and catches up (§7.1). An install
    that fails and is restored by the watchdog comes back refusing that build
    (`--upgrade-failed`); it installs nothing more, and the gateway closes it 4410 at
    once, with the reason.
  - A local build is never below the floor in this sense (§3.10).
- **A protocol bump upgrades the group by itself, as a forced rollout nobody has to
  order.** A gateway and a member on different protocols cannot exchange the group's
  frames, so certifying against the old members and a grace period beside them mean
  nothing: the members are already apart.
  - A member **ahead** of its gateway is closed 4426 and redials at the cap until the
    gateway is replaced.
  - A member **behind** its gateway never sets the floor. While the app has no floor, or
    none it can reach, it is closed 4426 and redials. Once the floor is above it and held,
    it is admitted upgrading and takes the floor's build under the rules above: no
    certification, no grace, no lease, no approval. A gateway forgets its floors on the
    restart that gave it the new `PROTO`, so the first non-local member on that protocol
    sets the floor, and that is the whole order to roll out.
  - Its session carries only the frames that cross protocols
    (`Kind::crosses_protocols`): `PING`, `PONG`, `BUILD_OFFER`, `BUILD_HAVE`, `BUILD_FETCH`,
    `BUILD_CHUNK`. Anything else it sends is dropped by its tag, undecoded, and nothing
    else is sent to it; the gateway holds it as `upgrading`. Those frames and the handshake's
    are the one part of the wire two protocols share. Their layouts are pinned to raw bytes
    (`frame/crossing_tests.rs`): a change to one is a new frame kind, never a new `PROTO`.
  - The services (`keep`, `mcp`, `zenj`, `battlecities`) and a local build have no floor to take. They redial
    at 4426 until their machine's `keep` runs a rebuilt binary, and need no restart beyond
    that one.
  - A peer link carries the whole protocol, so a gateway behind its peer redials too.
- **A newer build starts a 30-minute grace period, then the floor rises.**
  - When a member above the floor is admitted, the gateway sets the app's **pending
    floor** to its `count`. The 30-minute deadline starts only when that member is
    **ready**, after its load and catch-up (§3.8), not at admission.
  - Until the deadline, the older members keep serving beside it, and the app is flagged
    as running mixed builds.
  - The new member is certified against the old throughout (§3.8), and its build is
    distributed to them (§3.9).
  - An even newer member admitted inside the window raises the pending floor, but not
    the deadline.
  - At the deadline each gateway sends its verdict, and the candidate has the group
    decide (§3.8). The floor rises when a member's `COORD` reports the group's `Pass` on
    the pending build, and the rollout of §3.9 then upgrades the older members one at a
    time. Those that cannot upgrade are closed 4410 as it settles. If certification
    failed, nothing rises and nothing is closed.
  - A member admitted during the window must meet the *current* floor, not the pending
    one.
  - The status page shows the countdown. An admin can end the grace period at once with
    the `raise-floor` command (§12.4): the gateway sends its verdict now, and the floor
    rises as soon as the group certifies the build. `cancel-floor` discards a pending
    raise if the newer build was a mistake.
  - `floor_grace_minutes` in the gateway's `cluster:` block (`web.yaml`) sets the period;
    the default is 30. It is configuration, not a flag, like the rest of that block.
- **Held in memory only, by each gateway.** A gateway restart forgets every floor and
  every pending raise. The first member of each app to reconnect sets the floor again,
  unless it is a local build or a build the group rejected; neither ever sets a floor.
  The group's verdicts and its latest forced rollout come back with the members'
  `COORD`, and a rollout's decision sets the floor whichever member reconnects first
  (§3.11). Active-active gateways keep their floors independently. Members join every
  cluster they are given, so the floors agree in practice. Where they do not, a member
  superseded on one cluster leaves all of them, because the 4410 rule above holds across
  clusters.
- **Agents follow the daemons' floor.** An agent is never a candidate and never takes
  part in Paxos (§11). When zend's or npcd's floor rises to a build whose artifacts
  include a `tokera-agent`, the gateway raises the `agent` floor with it and closes each
  agent below it 1001 (*going away*). The agent reconnects, is admitted upgrading, and
  installs the build as above.
- **Equal counts** come from one commit on `origin/main`, so they share a `hash`. Only a
  rewritten `origin/main` could give one count two hashes. The gateway then flags the
  app as running mixed builds and admits both. Different code at one count is otherwise
  a local build (§3.10), and says so.

### 3.6 The model lock

Per app, not for `agent`. The first member admitted to an empty group records its
`ModelKey`; every later `HELLO` must be `same_model` with it or is closed 4412 before
anything else crosses the socket. The lock clears when the group's last member leaves.
Each app's model is one value in the tree its tenant is built from
(`zend::model::MODEL`, `npcd::model::MODEL`, `docs/parasite_model.md` §4), so in a
group that is all built from the same tree the lock never fires — it exists for the
member that is not.

**Changing the model is done by hand, not by an upgrade.** A substrate refuses to open
under another model (`persistence/model_binding.rs`), and its K/V is meaningless
under other weights. So a build whose model for an app differs from that app's lock:

- is never a candidate. It is closed 4412 at the handshake, with both models named in
  the reason, and is never certified, distributed or installed;
- strands any member a forced rollout would give it to (§3.9, §3.11).

Moving an app to a new model is an operator procedure:

1. Stop every member of the app.
2. Move each substrate directory aside.
3. Start the members on the new build with empty substrates.

The first member to join sets the new lock, and the app's history starts over. §15.1's
rollback applies unchanged: restoring the moved directories and the old build puts the
app back.

### 3.7 Node identity

A member's `node` is 64 random bits created at first open and stored beside its data:
`substrate/NODE` for zend and npcd (so it is the substrate's identity and survives
restarts, and the two substrates of a `motherd` are two nodes), `<agent dir>/NODE` for
an agent. It is the `origin` of every record that substrate writes (§6.2).

**A copied substrate must not keep its node.** Two directories with one `NODE` would
both issue `oseq` 1, 2, 3… under the same origin. Every member would then drop one
copy's records as duplicates of the other's, which is silent data loss. So `NODE` stores
the id beside a fingerprint of where it was minted: the machine's OS install id and the
substrate directory's canonical path.

On open, a mismatched fingerprint means the directory was copied or moved. The member
then mints a fresh node: it writes new records under the new origin, and the copy's
existing records keep the origin they carry. Nothing writes under the old origin
again, and its records replicate like anyone else's. The status page lists
re-mintings.

### 3.8 A/B upgrades: certifying a new build

A member that joins with a build above the app's floor is a **candidate**. Before the
group moves to its build, the candidate has to prove itself against the members it would
replace: the **baseline**.

**Loading gates everything.**

- A member reports `state: loading` in `CAPACITY` and `COORD` from admission until its
  load and its admission catch-up are both done (§7.2, §7.6). The gateways route nothing
  to it meanwhile.
- **The grace period of §3.5 does not start until the candidate is ready.** A model load
  or a long catch-up does not use up the window. Certification starts at the same moment.

**Certification runs through the grace period** and compares the candidate with the
baseline in two ways.

**Live share.**

- The candidate takes a share of the live traffic of the routes it can serve: 10% of
  `Best` and `Any` requests, and of new sticky keys (`canary_share` in the gateway's
  `cluster:` block). The rest goes to the baseline as before, and the baseline's picks
  never land on the candidate (`Registry::pick_canary`).
- For each route, the gateway records per member:
  - status classes (2xx, 4xx, 5xx);
  - transport failures and timeouts;
  - latency;
  - response size.

**Mirrored calls.** For routes declared safe to mirror, the gateway sends a copy of a
baseline-served request to the candidate as well. It answers the client from the
baseline, and compares the two answers.

- Every route declares its mirror mode beside its dispatch (§5.2):

  | Mirror mode | Compared | Routes |
  |---|---|---|
  | `Exact` | the JSON bodies, after dropping the fields the route names as volatile | `/v1/conversations`, with `updated_ms` and `turn_count` volatile: the one read whose every other value is replicated state, the same on every member |
  | `Shape` | status, and the response's JSON structure and types, not its values | reads whose values legitimately differ between members or builds: `/v1/tools` and `/v1/schema/layers` (the catalog and layer table are the build's own, so a new build changes them by design); `/v1/repo_map` (each machine's checkout); npcd's `/v1/world`, `/v1/world/:wid`, `/v1/personality` and `/v1/personality/:aid` (minds are per-machine checkouts, and a world's live state moves between the two calls); `/v1/status`, `/v1/telemetry` |
  | `None` | never mirrored | everything that writes or has side effects: chat turns, uploads, acts, commands, any `POST`/`PUT`/`DELETE` not declared otherwise |

- Mirroring is capped at 20% of eligible requests, so the candidate is not loaded twice.
- The client is always answered from the baseline. The copy to the candidate runs in
  the background, and only responses that declare a `content-length` of at most 8 MiB
  are buffered for comparison (`web/src/cluster/mirror.rs`).

**The verdict.** Certification passes when, by the end of the grace period, every route
with enough samples (at least 200 live or 100 mirrored) meets all of these, and no route
fails any of them:

- **errors:** the candidate's 5xx and transport-failure rate is not worse than the
  baseline's, by a one-sided two-proportion test at 99% confidence, with a tolerance of
  0.5 percentage points;
- **latency:** the candidate's p50 is within 1.5× of the baseline's, and its p95 within
  2×;
- **mirrors:** `Exact` routes mismatch on at most 0.1% of compared calls; `Shape` routes
  mismatch on none.

A route without enough samples neither passes nor fails. The gateway then reports
certification as **passed with gaps**, listing them.

**It is evaluated continuously**, once a second (`gateway/upgrades/verdict.rs`). A
significant failure ends certification at once; it does not wait for the deadline. A
pass, a pass with gaps, or *no opinion* is sent at the deadline, or when `raise-floor`
ends the grace period by hand.

**A failure aborts the upgrade:**

- the candidate is put into **fault mode** (§7.7), with the reason *certification
  failed* and the failing routes and figures. The gateways route nothing to it, it still
  votes, and it keeps sending what it wrote;
- the pending floor is cancelled. The candidate's build count stays higher, but the
  automatic upgrade is aborted for that build: §3.9 neither distributes it further nor
  installs it anywhere;
- the failure goes in the coordination log with the figures, and the build is marked
  *rejected* on the status page;
- an admin can lift it with `certify-anyway` (accept the build and resume) or
  `reject-build` (keep it rejected and drain the candidate) (§12.4).

**With more than one gateway**, each certifies on the traffic it carries, and the verdict
needs every gateway that carried enough traffic to agree. A pass on one gateway and a
failure on another is a failure.

**The group records the verdict.** Gateways hold no Paxos state (§5.9), so:

1. Each gateway sends its verdict, with its figures, to the candidate in a `VERDICT`
   frame, and sends it again every 10 s until a member's `COORD` reports the group's
   verdict on the build. A candidate whose socket dropped, or whose process restarted,
   still hears it.
2. The candidate proposes the decision `certify/<app>/<count>-<hash>/<i>` (§5.9) once
   every socket it is admitted on has sent a verdict. A gateway that carried too little
   traffic sends *no opinion*. A failure from any gateway is proposed at once. The value
   is `{ result: pass | fail, by, at_ms, reason, figures }`, with each gateway's figures
   summed up in a line (`<overall>: <n> pass, <n> gap, <n> fail`; the per-route figures
   stay on the gateway's own page) and, for a failure, the failing routes as the reason.
   A decision is at most 799 bytes (a vote journal's 800-byte value, less its tag), so
   the reason is cut short, marked `…`, and then trailing summaries are dropped until it
   fits; a value that did not fit would be refused by every journal and never be held.
   `i` is one above the latest
   verdict the candidate holds on the build; a proposal that loses its number is made
   again under the next, every 5 s, until the group holds a verdict. The latest `i` is
   the group's verdict, which is how `certify-anyway`, `reject-build` and a forced
   rollout overrule one (§3.11, §12.4).
3. Every member and gateway then reads the same verdict, from the decision record and
   from `COORD`. The members read their decisions once a second
   (`upgrade/runtime/facts.rs`): the candidate enters fault mode on a failure, a member
   on a rejected build drains itself, and an accepted one takes work again.

   **A store that does not answer holds the upgrades for 10 s, and no longer.** The
   decisions and the census (§3.9) are blocking calls into the store, and a store's own
   thread can be busy for minutes — on zend every census waits for the persistence
   thread. Each app's reads therefore run as one task (`upgrade/runtime/facts_read.rs`),
   and a tick waits for a read it started for at most `STORE_WAIT`, 10 s. One that has
   not answered by then is kept. The next tick looks at it again without waiting, and
   asks that store nothing new, so a held store never collects more than one waiting
   call. While any app's read is out, the facts stay as last read and the tick acts on
   nothing decided from them: no verdict acted on, no certification proposed, no
   install. What an install left is still finished, and holdings are still announced and
   fetched. The member's upgrade `step` says what the tick is blocked on, for example
   `blocked: zend's store did not answer census in 10s`. A warning is logged when the
   tick becomes blocked, not on every tick, and another when the store answers again.
   A candidate's read of its next verdict index is bounded the same way: a store that
   does not answer defers the proposal to its 5 s retry.

A candidate that stops before proposing leaves its build uncertified, and the next
candidate at that build starts again.

**What is certified is a build, per app.** A `motherd` candidate is certified for zend
and for npcd separately, on each app's traffic, and an app whose certification fails is
not upgraded even if the other passes.

### 3.9 A/B upgrades: distributing and installing the build

**The candidate offers its build** as soon as it is ready, to every member of its app
below its build. It sends `BUILD_OFFER { build, artifacts }` on every socket. The
artifacts are:

- **Every binary built beside it at the same build.** A `cargo build --release` writes
  `zend`, `npcd`, `motherd` and `tokera-agent` into one directory, all stamped with one
  `count` and `hash` by the `cluster` crate's `build.rs` (§3.5). The candidate offers
  each binary in its executable's directory that reports the same build. Every binary
  answers `--build-info` with `{ kind, count, hash, local, platform, log_format,
  record_tags, models }`, which is how the candidate checks. So a `motherd` candidate can
  also upgrade standalone zend and npcd members, if those binaries were built with it.
  The last three say what the build can open:
  - `log_format` is the build's `FILE_FORMAT_VERSION` (`persistence/log_file.rs`, 3 today);
  - `record_tags` is the set of `RecordType` tags it decodes;
  - `models` maps each app the binary opens — run or left out — to the preset name of the
    model its tenant names (`override_key`; §3.6). The check holds each app the *member
    runs* to its own model (`Setup::runs`, `Setup::run_models`); an app the build opens and
    the member leaves out holds no substrate there and is not checked, and a build that
    does not open an app the member runs is refused. Which apps a member runs is its
    config's to say. A `ModelKey` hashes the weights, which `--build-info` does not load.

  An agent opens no substrate and runs no model, so its three are `null`, `[]` and
  `{}`. Every main answers `--build-info` before it parses its arguments
  (`host::build_info::first`, `cluster::version::info::answer_if_asked`), so the probe
  never opens a model or a substrate.
- For each artifact: its kind, platform (OS and CPU architecture), size and SHA-256.

There is no UI artifact. Each binary carries its tenants' UI compiled in
(`docs/shared_model_host.md` §3.4), so the executable is the whole build.

**Which members fetch which artifact.**

- A member fetches only the artifact of **its own kind and platform**. A zend member
  takes `zend`, a `motherd` member `motherd`, an agent `tokera-agent`.
- **GPU architecture is not a concern.** Kernel archives are built for every
  architecture into every binary.
- A member for which no artifact matches is **stranded**: shown on the status page with
  the reason, and left as it is for an operator to rebuild.
- **A build must be able to open the member's substrate.** A member is also stranded,
  with the reason, when the artifact fails any of three checks against what the member
  reports in `COORD` (§12.1):
  - **log format:** the artifact's `log_format` differs from the member's substrate.
    `open` refuses any other version outright (`persistence/log_file.rs`), so the new process
    could not start, and the watchdog would only restore the old one;
  - **record types:** the member's substrate holds a record type outside the artifact's
    `record_tags`, by the census taken at open (`RecordCensus`). The walker skips a tag
    it does not know (`persistence/walker.rs`), so the data would be invisible to the build. A
    compaction then carries forward only what substrate state holds
    (`compaction::collect_live_records`, `persistence/compaction/collect.rs`), so it would delete
    the data. An upgrade meets this only when the newer build dropped a record type. A
    downgrade across a newly added type always does (§3.11);
  - **model:** the artifact's `model` is not the model the member runs, which the app's
    model lock admitted (§3.6). The new process would be refused 4412.

  The checks are the member's own (`upgrade/compat.rs`), made against its running
  build's `--build-info` and the census of every record type its substrates hold
  (`Store::census`: the types found at open, and every type appended since).

**Fetching is resumable and spreads.**

- **Chunks.** `BUILD_FETCH { artifact, offset }` asks for the next chunk, of up to
  1 MiB, sent as `BUILD_CHUNK` on the catch-up lane. It takes spare capacity only
  (§7.4), so distributing a build never slows live traffic.
- **On disk.** `<data>` is the member's state directory, or an agent's jobs directory.
  Chunks are written to `<data>/upgrade/<hash>/<sha256>.part`. The `.part` file *is*
  the resume point: a dropped socket, a restarted member or a vanished source picks up
  at the file's length (`upgrade/parts.rs`).
- **Verifying.** A finished artifact is checked against its SHA-256, and renamed to
  `<data>/upgrade/<hash>/<sha256>` (with the platform's executable suffix for a
  binary). A binary is then asked for its `--build-info`, which must name the build
  offered. On a mismatch the part file is discarded and fetched again from the start.
- **Removing.** A rejected build's downloads are removed when it is rejected. Once a
  new build is ready and writes `ok`, it removes the downloads of every build but those
  newer than itself, which may still be fetching (`Parts::keep_only`). Its own
  downloads and those of every build installed before it go, because the kept copy
  under `builds/` (§3.9) is what a rollback installs. Before this, an installed
  build's downloads stayed for good. WhiteWorld held ~150, 60.7 GB, on the drive its
  substrate shares, and that drive filled (2026-11-07).
- **Peers become sources.** Every member announces with `BUILD_HAVE`, every 30 s and on
  admission, the build it runs, each one it keeps (§3.9) and each it verified. A member
  fetches with `from_node` 0, and the gateway sends each request to the next member
  holding that artifact, round robin, so fetches spread across the holders. A holder
  that lacks the artifact answers with an empty chunk, and a fetch that hears nothing for
  30 s asks again. A slow or lost source costs one member one resume, not the upgrade.
- **Ahead of certification.** A member fetches the build it is to install, or else the
  newest build offered above its own that is neither rejected nor one it refused. So the
  artifact is there by the deadline. Once the build is rejected, its downloads and part
  files are removed; a build a member runs or keeps stays, the way back to it.

**Installing: one member at a time, after certification.** At the grace deadline, if the
build is certified (§3.8):

1. **The floor rises for admission.** A new `HELLO` below it is refused. Connected older
   members are *not* closed while they are waiting to upgrade.
2. **Members upgrade one at a time per app.** A member may upgrade only while it holds
   the Paxos lease `upgrade/<app>` (§5.9). The app therefore never loses more than one
   member at once, and its capacity and quorum hold. For a `motherd`, which is a member
   of both apps, upgrading takes both leases, and it installs a build only once both
   apps certified it.
   - **The lease outlives the process.** It is taken for 20 minutes and is never
     renewed, so it is held through the restart and no other member installs while
     this one is down. A drain hands back every other lease, but not `upgrade/` ones.
   - **The process that starts takes it back.** Once ready, the new build, or the
     stable file `keep` started again, acquires each lease for 5 s as the same node,
     which for Paxos is a renewal, and releases it for the next member. The leases
     it held are in `<data>/upgrade/watch.json`.
   - **A member waiting for a lease names it.** Its upgrade `step` lists the leases it
     asked for and does not hold yet, for example `waiting: upgrade/zend not held`, so
     a downloaded build left uninstalled says what it waits for. The step does not name
     who holds a lease: a refused proposer learns the holder only as a `LeaseEvent::Busy`,
     and the replicator keeps none.
3. **Each member that holds the lease and a verified artifact:**
   - **drains** (§12.4): hands back claims, worlds and characters, and waits for its
     outbox;
   - **flushes and releases** its substrate writer lock, and closes its sockets;
   - **stages the binary.** It copies the verified artifact to `keep/stage/<exe name>`
     under its working directory. That path is not the stable file, and it is not the
     executable the process is running from. The UI comes with the executable,
     compiled in. The running file is not moved;
   - **asks `keep` to start it.** One POST to `127.0.0.1:8092`, its `Host` that
     address and the body the staged path in full — `keep` refuses a request under
     another `Host` or with an `Origin`, and a path off the machine
     (`docs/claude_zend_gateway.md` §8.4) — then this process exits. `keep` is already running. It stops the process
     it had been supervising and starts the staged file with the same arguments in
     the same working directory. The plan at `<data>/upgrade/watch.json` is the lease
     list the next process reads. `self_heal` relaunches the executable it is running
     from, which is the stable file: `keep` starts every trial from the stable path.
4. **`keep` is the failsafe, and it is already running.** It is its own process. It
   does not certify, roll out, carry bytes, or choose a canary share. For `web` and
   `motherd` the last known-good executable is `keep/stable/<name>.exe`, started with
   the arguments in `keep`'s config:
   - **A process that is gone** is started again from that stable file.
   - **A running process is stopped cleanly first.** Before a trial, an accept, a
     restart or a stop, `keep` asks the host on its own port (`status:`, or
     `agent:` when only that is named) `POST /v1/host/stop`, which runs the
     `shutdown` command's stop (§12.4): hand the live work on, drain, send what it
     wrote, flush, exit. `keep` waits 30 s for the exit and kills only past it
     (`keep/src/graceful.rs`, `host/src/keep_stop.rs`). A kill left events written
     to the member's log and on no socket: a conversation's later turns sat on
     BlackWorld's disk, missing on WhiteWorld, until BlackWorld came back
     (2026-11-21).
   - **A trial** runs from the stable path: the stable file is set aside, the
     staged file copied onto its path and started there — the path the firewall
     allows, and the one a self-relaunch starts. `keep` reads its stderr, written
     to a file under `keep/state/`, for the line `INFO serving`, which the process
     prints only after it is serving, not while it is booting. The wait is at most
     10 minutes **from the newest sync data received**: a member catching up
     (§7.6) prints `INFO syncing …` each time its catch-up count rises, and every
     such line restarts the 10 minutes. A catch-up is as long as the backlog, not
     the build, so one that keeps receiving is waited out; one that stalls prints
     nothing and is rolled back 10 minutes after its last line. Calibration's
     exemplars are a backlog of the same kind and print the same line as each
     one seals, and so does the tool sections' prefill as each section is
     ingested — on a card that prefills slowly it alone outlasted the limit
     (`host/src/syncing.rs`).
   - **No line in that time, or the process dying,** kills the trial, puts the
     set-aside file back and starts it.
   - **The line** makes the trial the service: the set-aside file is deleted and
     the trial process goes on running. A promotion does not restart it.
   - **Success for the member** is the new process. Once it is ready it writes
     `<data>/upgrade/ok`, prunes kept builds beyond *N*, and hands the leases back.

   A stage that cannot be written, or a `keep` that does not accept the path, is
   not an exit: the old process relaunches itself (`upgrade/handoff.rs`). The
   executable it was running stays in place the whole time.

   `--after-pid` and `--upgrade-failed` are one-shot flags: `LaunchSpec::capture`
   drops them, so no later relaunch repeats them.

   **keep on its cluster socket.** Beside its loopback switch, keep declares
   routes on the socket it holds as the app `keep` (`keep/src/remote.rs`):
   `GET /v1/keep/state`, `POST /v1/keep/trial` — a trial run as a job, answered
   at once, its end read from the state — and `POST
   /v1/keep/service/:name/:action`. It serves only a request the gateway stamped
   with the member it came from. A member reaches a machine's keep over
   `group:keep`, naming the machine in `x-tokera-host`
   (`web/src/cluster/keeps.rs`); this is how an Admin's operations tools try a
   build on one machine (`docs/claude_zend_gateway.md` §8.4). A trial asked for
   this way is refused for an artifact whose `--build-info` names a `local`
   build.
5. **Members that cannot upgrade** are closed 4410 once the rollout settles, 120 s after
   the floor rose: stranded ones, failed ones, and ones that hold no verified artifact
   of the build and fetch none. A member still waiting for the lease, fetching or
   installing is left to finish. This is the §3.5 floor finally applying to them, with
   the reason each one is stuck. The rollout ends when no member is left below the
   floor, and the coordination log says so.

**Old builds are kept, the last *N* of them.** Each member keeps the builds it has run
in `<exe dir>/builds/`, one directory per build, named `<count>-<hash>`. A directory holds:

- the executable, its UI compiled in;
- `build.json`: the `--build-info` answer, the executable's SHA-256, and when the build
  was installed and when it was retired.

The rules for keeping them:

- **How many.** `--keep-builds <n>` on the member sets *N*; the default is 5. Once
  the new build is ready, the oldest directories beyond *N* are deleted. A trial
  that `keep` does not keep deletes nothing.
- **What is never pruned.** The build running now is not in `builds/`, so it is never
  pruned. A kept build is never pruned while it is the target of a forced rollout in
  progress (§3.11).
- **Where they go after a rollback.** Rolling back moves the running build into
  `builds/` in turn, so the build rolled away from stays available to roll forward
  to.
- **Kept builds are artifacts.** A member announces each kept build with `BUILD_HAVE`,
  like a verified download, so a peer that lacks one can fetch it from there.
- **Disk.** The status page shows the kept builds' bytes per member. A member in fault
  mode for disk space reports them as reclaimable, and `prune-builds` (§12.4) frees them.
  Fault mode never deletes them by itself, because they are the way back.

A kept build is what makes rolling back fast. Every member that ran a build still holds
it, so a forced rollout to it (§3.11) stages that executable and asks `keep` to start it, with no fetch,
no certification and no grace period.

**Manual upgrades still work.** A member rebuilt and restarted by hand is a candidate,
or an ordinary member if its build is already the floor. The automatic path is how the
rest of the group follows.

**The connector follows the daemon.** A machine's MCP connector (`mcp`) holds no
substrate and is never certified on its own, but it changes with every tool and guide
the daemon serves, and two connectors of different builds answering one client is
worse than either. So it moves with the daemon's release, one machine at a time:

- **Built with it.** A daemon's deploy builds `-p motherd -p mcp` and stages the
  connector in `keep/stage/` beside the daemon (`docs/jobs.md` §6).
- **Offered with it.** A candidate offers every binary of its build found beside it or
  in keep's stage — the connector among them (`cluster::upgrade::artifacts::KINDS`).
- **Fetched with it.** A member whose machine runs a connector — keep holds `mcp`
  beside the member's executable — fetches the build's connector after its own
  binary, and an install waits for it (`runtime::fetch::connector_of`).
- **Installed after it.** The install stages the fetched connector beside the new
  executable. Once the process that comes up is ready, if keep's stage holds a
  connector of its own build and the one keep runs is of another, it asks keep to try
  the staged one (`runtime::connector`). keep proves it on its proof line or puts the
  previous back. The upgrade lease the install took keeps the machines one at a time.

`keep` and the gateway are not released this way: keep is what installs and rolls back,
and the gateway is the cluster's one front door. Each is deployed on its machine by hand.

### 3.10 Local builds: testing uncommitted work against the cluster

A **local build** is one whose `local` digest is set: built with commits not yet on
`origin/main`, or with uncommitted edits (§3.5). It is how a developer runs their
work-in-progress on a machine that is part of the cluster. The gateway's behaviour is
unchanged.

**What is different about it.** Exactly two things:

1. **Its own listener serves locally, joined or not.** Requests reaching the member's
   own `--port` or `--tls-port` are served by its own code, never forwarded up (§5.8).
   That is the point of it: whoever hits the machine directly is testing the local
   build. `/v1/status` says so in its `cluster` block.
2. **It never takes part in an upgrade:**
   - It is **never a candidate**. A local build above the floor's `count` sets no
     pending floor, is not certified, and never offers its binaries, which no one could
     reproduce from `origin` (§3.8, §3.9).
   - It is **never upgraded automatically**. A rollout skips it, so it never overwrites
     the binary under test.
   - It is **never closed 4410 for being behind**. When the floor passes its `count`,
     it stays joined, and the status page shows it as *local, behind floor N*.

**Everything else is as for any member**, by decision:

- **Its writes replicate.** Conversations and acts made on it reach the group like any
  member's.
- **The gateway routes cluster traffic to it**, by the same dispatch, and it may hold
  claims, world leases and NPC leases.
- **It votes.**

Two consequences follow, both the developer's to manage:

- **Work-in-progress code serves real traffic.** A gateway sends requests to the local
  build like any member. A developer who wants only their own traffic on it drains it
  (§12.4): it stays joined, takes no gateway traffic, and its own listener still serves
  locally.
- **Its writes are permanent.** Anything it writes is in every member's substrate, test
  data included.

**When the work is pushed and rebuilt**, `local` is empty again and the member is an
ordinary build at its `count`. If that `count` is above the floor, it becomes a candidate
like any other (§3.8).

### 3.11 Forced rollouts and fast rollback: a build chosen by hand

The automatic path of §3.8–§3.9 picks the build itself, the newest certified one, and
takes it from the candidate. A forced rollout lets an admin choose both **which build**
the app runs and **which member** it comes from. It covers three cases:

- **Push a build out now,** without waiting out the grace period or certification.
- **Roll the whole app back** to a build it ran before, when a bad build got through.
- **Re-install the floor's build** on members left on another build, such as stranded
  members that were fixed by hand.

**The command** is `rollout { app, build, from, targets, parallel }` (§12.4). Every
argument but `app` and `build` is optional.

| Argument | Meaning |
|---|---|
| `build` | A `count-hash`: the build `from` is running, or one it keeps in `builds/` (§3.9). |
| `from` | The source member. On a member's row, *Roll out this build…* fills it in, and offers the member's running build and each build it keeps. Left out, the gateway picks among the members that hold the build. The Upgrades block lists every build held anywhere in the app with its holders, so *Roll back to…* there needs no source. |
| `targets` | Defaults to every member of the app not already running `build`, except local builds (§3.10). A local build is installed over only when it is named. |
| `parallel` | How many members install at once. The default is 1. |

**It is refused outright when:**

- `build` is a local build (`local` set). Nobody can rebuild it from `origin`, so it is
  pushed first;
- the source does not hold `build`, or is not connected;
- no quorum is reachable, because the rollout is decided by Paxos (below);
- `parallel` is more than the ready members can lose and still make the quorum, so
  Paxos stays available while members restart (§5.9). The seats are counted as Paxos
  counts them: a gateway's tie-break vote fills the empty seat of a group of two, so
  such a group rolls out one member at a time — without it, a two-member group could
  never be rolled out by hand at all, not even back to an older build in an emergency.

**The gateway answers with a plan before anything moves:**

- the direction: an upgrade, a downgrade, or a re-install at the same count;
- the floor before and after;
- each target's kind, platform and current build, and where its artifact comes from. Either
  it is the target's own kept copy, matched on count, hash and SHA-256, so nothing is
  transferred, or it is fetched, with the bytes to fetch;
- the members skipped, and why: already on the build, or a local build;
- the members stranded, and why: no artifact for their kind and platform, or a failed
  log-format, record-type or model check (§3.9);
- for a downgrade, the builds it will mark rejected.

The page shows the plan. The admin confirms it by typing the build's `count-hash`, since
a rollout restarts every target and so counts as destructive (§12.4).

**A downgrade across a new record type is stranded everywhere.** Records replicate, so
once a build has written a record type the older build does not know, every member's
substrate holds it. The record-type check (§3.9) then strands every target, and the plan
says so before anything moves. The way out is to roll forward to a fixed build.

**Deciding it.** The page sends the confirmed plan to the source member, or to the
gateway's pick of one. That member proposes the Paxos decision `rollout/<app>/<n>`
(§5.9). The plan is the value: build, SHA-256s, source, targets, `parallel`, who ran it,
and when. `n` is one above the last rollout decision the member holds. A member that is
behind may find `rollout/<app>/<n>` already decided. Paxos then shows it the decided
value, and it reads that decision and proposes again at `n + 1`. Once it is decided:

- **It is in every member's substrate** as a replicated record, and each member reports
  the latest one in `COORD`. So every gateway applies it.
- **A gateway restarted mid-rollout learns it** from the first member back, and carries
  on. The floor it sets comes from the decision, not from whichever member reconnects
  first (§3.5).
- **A second rollout decided while one runs supersedes it.** The member installing now
  finishes, because a swap is never interrupted. The next member gets the newer
  decision's build.
- **A rollout ends for a member past it, unless that build was rejected.** A rollout stays
  the app's latest until another replaces it, so a later build would otherwise be
  installed and then rolled back. A rollback still applies: it rejects what it rolls back
  from.

**What it overrides:**

- **The grace period and certification.** The floor becomes `build`'s count at once,
  in either direction. A pending floor is cancelled. A candidate's certification and
  distribution stop, and its part files are removed, unless the candidate's build is the
  one rolled out.
- **A rejection.** Rolling out a rejected build accepts it, as `certify-anyway` does. A
  candidate in fault mode for *certification failed* leaves fault mode.
- **A paused rollout.** A forced rollout starts unpaused, and can be paused like any
  other.
- **A failed install.** A member that once failed `build` (`--upgrade-failed`, §3.9) is
  retried only when it is named in `targets`.

**A downgrade rejects the builds it rolls back from.** When `build` is below the floor,
each build above it that the app has run or was certifying is marked rejected, as
`reject-build` does. Each rejection is written as a rejecting verdict under the next key
of `certify/<app>/<count>-<hash>/<i>` (§3.8, §5.9). It follows that:

- **A member that comes back on a rejected build is admitted drained.** That covers one
  restarted by hand, and one whose downgrade failed and was restored. It replicates and
  votes, takes no traffic, and is never a candidate.
- **A rejected build never sets the floor** when a gateway restarts. A member reads the
  verdicts on its own build from its substrate before it dials, and keeps them current
  once a second, and its `HELLO` carries `rejected` (§4.1). A gateway that has not yet
  heard the verdict therefore neither takes that member's build for the floor nor makes
  it a candidate.
- **A member the rollout names does not drain itself** for being on a rejected build:
  it is about to install the rollout's build, under a lease a drained member could not
  take.
- **`certify-anyway` lifts a rejection.** A build above the floor that the app never
  ran, such as the fix once it is pushed, is not rejected, and becomes a candidate as
  usual.

**Installing** runs as steps 2–4 of §3.9, except for the following:

- **Sources.** The decided source sends `BUILD_OFFER` to the targets. Members that verify
  the build become sources, and members that keep it serve it from `builds/`, so the
  source machine is not the only one carrying the transfer. A target that keeps the build
  itself fetches nothing.
- **Leases.** Members take one of `parallel` leases, `upgrade/<app>/<i>`, instead of the
  single `upgrade/<app>`, asking for a slot at random so members waiting together spread
  across them. A `motherd` also takes `upgrade/<other app>`. With the default of 1, this
  is the same as an automatic rollout.
- **Never pruned.** The rollout's build is protected in the watchdog's plan, so the
  prune after a successful swap never removes it (§3.9).
- **The swap from a kept build** moves that directory's executable back into place,
  and the running build into `builds/` (§3.9). The watchdog and the restore are
  unchanged.

**When it ends:**

- **Members below the new floor** that did not take the build are closed 4410 with the
  reason, as in step 5 of §3.9.
- **Members left above it after a downgrade** are on a rejected build, and stay drained.

**How fast a rollback is.** There is no transfer, no certification and no grace period.
Each member drains, moves two directories on its own disk, and restarts. Each member's
time is its model load and catch-up (§7.6), and the rollout takes that per member
divided by `parallel`. A higher `parallel` trades serving capacity for speed, and the
quorum bound keeps Paxos available throughout.

---

