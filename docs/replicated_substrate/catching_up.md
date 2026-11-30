*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 7. Catching up

Two failures lose events, and each has its own repair:

- **Events a member sent that never arrived** — they were in flight on a socket that
  dropped. The sender repairs this by sending again everything not covered by a
  `RECEIPT` (§6.3). There is no resync on reconnect for these.
- **Events a member missed while it was away** — relayed by a gateway while the member's
  socket to it was down, or written while it was not running at all. The member repairs
  this itself, by asking for them. That request is the **catch-up**.

A **restart** loses the sender's side of the first repair: which of its own events were
unsent or in flight lived in memory. So a restarted member runs the **full resync**
(§7.5) once, which is a catch-up plus an offer of everything it holds. A socket that
merely reconnects inside a running process never needs it.

### 7.1 When a member catches up

- **On admission** of its first socket for the app, after a start or after being away
  from every cluster.
- **On every reconnect** of a socket. Events relayed through that gateway while the
  socket was down are lost to this member, whatever its other sockets saw.
- **During the full resync** after a process start, as its first step (§7.5).
- **When an origin's `high_water` is above what it holds** (§4.1, `MEMBERS`), and stays
  above for 5 s. This is how a lost event is found even when nothing after it ever
  comes: an origin that wrote one last event that went missing still announces it. The
  catch-up is addressed `to:` that origin, which holds all of its own records, with the
  member's whole `since`; whatever else it lists is lacking too.
- **Every 30 s while any of its sockets is down.** The catch-up runs on the sockets that
  are still up. A gateway it cannot reach may still be relaying events to others that
  this member will not otherwise see.

### 7.2 The catch-up exchange

A catch-up moves **headers first**: the requester learns what exists, then fetches only
what it lacks. Every reply carries `reply_to`, so it reaches the requester alone (§4.3).

1. **Ask.** The member sends `CATCHUP { request, reply_to: self, since }` on one admitted
   socket. `since` holds, for each origin, its `applied_through` from the persisted
   `Replica` (§6.2): a few bytes per origin, whatever the size of the substrate.
2. **Pick.** That gateway hands the `CATCHUP` to **one other ready member of the app,
   picked round robin**. When the requester is the only member there, nothing is owed
   through this gateway, and the gateway answers `DONE` itself.
3. **Headers.** The picked member answers with `HEADERS`, addressed to the requester.
   - **It only speaks for what it covers.** For each origin, it sends the ranges above
     `since[origin]` (or from 1, for an origin `since` does not name) that are
     *complete* in its own applied set, every `oseq` in them held or known gone. A gap in
     its own set ends a range. The answerer never claims a record it has not seen.
   - **And only for what the requester lacks.** `since` is the requester's whole
     applied set, gaps and all, so a range it already covers above its first gap is
     not listed again (`replicate/answer.rs`). With the answer bounded (below), a
     listing from `since`'s contiguous prefix alone re-sent the same first range
     every time: on 2026-10-30 WhiteWorld's prefix for BlackWorld sat at a hole in
     BlackWorld's own set (13,240,132), every answer re-listed the 131,072 `oseq`s of
     records above it WhiteWorld already held, and the 45 million `oseq`s it lacked
     further up — half the substrate, the dialogue and readings among them — were
     never listed, so never fetched.
   - Each range lists every record it holds, as
     `(oseq, type, stream_id, chunk_index, len, digest)`, about 40 bytes packed, never
     the payload. It also lists the `oseq`s in the range it knows are gone.
   - `len` is the record as it travels, its header line and payload unpadded, with the
     line's `crc` counted at its widest. A header-index digest carries every field of
     the line but the `crc`, and the listing is read from memory (below), so `len` is
     never under what travels and at most nine bytes over it.
   - The answer ends with `DONE`.
   - **An answer is bounded** to 16 `HEADERS`, about 131,000 `oseq`s and 6 MiB
     (`replicate/answer.rs`). The requester fetches what they list, and an admission
     catch-up whose answer moved it on (a record it lacked is now held, or an `oseq`
     learned gone) asks again, from where it then stands, before its socket is ready.
     One that brings nothing has had everything its answerer covers. So a member far
     behind catches up an answer at a time, fetching from the first.
   - **An admission nobody answers does not hold the member.** One that goes quiet is
     asked again; one that goes quiet twice (`tick::ADMISSION_QUIET_LIMIT`) is taken as
     finished, and the member serves on what it holds — anything it lacks is a gap the
     gap watch fetches once an origin announces it. On 2026-10-17 WhiteWorld's npcd,
     ready at the gateway but with its sockets dropping every 45 s, was asked `.5`'s
     admission again and again; `.5`'s npcd never finished loading and `keep` rolled
     the build back after its ten minutes.
     Unbounded, an answer to a member lacking 8 million records was a thousand frames,
     about 360 MB, queued at once. That is far past what a gateway holds for one member
     (`CATCHUP_CAP`, 1 GiB, after which it drops catch-up frames). A requester waiting on frames that
     never come goes quiet and asks again, and each new answer queues behind old ones it
     ignores. Measured on `.5`: 156 catch-ups answered in 20 minutes, none of them
     recorded by whiteworld, which re-asked every 30 s and fetched nothing.
   - **A gateway never drops a `DONE`.** A dropped `HEADERS` or fetched record is
     repaired: the next answer lists from where the requester stands, and a fetch that
     ends short fetches the record again. A dropped `DONE` would leave its catch-up
     waiting until it went quiet.
   - **Loss is told, not inferred.** A catch-up goes quiet when nothing of it has arrived
     for 30 s *and* no answer is arriving on its socket: no catch-up frame (`HEADERS`,
     `DONE`, a fetched record's fragment) and no message part-way across. Over a slow
     link a reply is still arriving while its frame is not yet whole (§3.2, keep-alive),
     and a fetched record of many 1 MiB fragments is whole only at its last. A
     WebSocket's messages do not interleave, so bytes newer than the last whole message
     are one in progress, while an idle socket's `PING`s arrive whole, no catch-up's,
     and hold nothing. Counting a catch-up's own whole records alone, AlienWorld's gap
     catch-ups were dropped every 32 s while BlackWorld's ~3 KB/s kept arriving, and its
     planned admission two minutes into a 120 MB record at 137 KB/s; counting any byte
     at all, the pings held a catch-up that would never be answered for half an hour.
     The two losses a dropped frame cannot repair the gateway reports as `LOST`:
     - **No member can answer.** The `CATCHUP` the gateway leaves open (step 2) is
       answered `LOST`.
     - **The answerer left.** The gateway keeps each `CATCHUP` and `FETCH` it hands an
       answerer until that request's `DONE` passes; when the answerer's socket ends, every
       request it held open is answered `LOST`, and a `FETCH` naming a member not here is
       answered `LOST` at once. A newer `CATCHUP` from the same requester to the same
       answerer replaces the one before, which that answerer cancels.

     A fetch told `LOST` ends as one ending short does: its records are wanted again. A
     catch-up told `LOST` is timed by its own silence alone, so it is asked again at the
     quiet's pace, not at once and over and over while no member can answer it. The
     quiet asks wait for a member that is away for a moment — restarting, still loading —
     so an admission catch-up told `LOST` while its socket's `MEMBERS` lists no other
     member has no one to wait for: it serves on what it holds at once, and what it lacks
     arrives as gaps once an origin connects and announces it
     (`replicate::tick::alone_in_listing`). A member starting while the rest of the
     cluster is down sat out both asks, a minute, for nothing.

     `LOST` is a frame kind older members refuse, so members take a build that reads it
     before any gateway sends it: each gateway's `web` is restarted onto it only after
     every member runs one.
   - **One answer per requester.** A member far behind lacks everything, so an answer
     lists the whole log, and its fetches run for minutes. A requester
     asks again when its catch-up goes quiet (§7.1), and its gap watch asks again for as
     long as the answerer keeps writing. So a newer `CATCHUP` from the same `reply_to`
     cancels the answer before it, and an answer whose requester no gateway lists any
     more is cancelled too. A cancelled answer stops before its next range and sends no
     `DONE`. Without this, answers stacked by the dozen on `.5`, each re-listing the
     same history, which was then read off disk: 70,000 4 KiB header reads a second, a
     persistence lock nothing else could take, an engine that ran two forwards in
     fourteen minutes, and a requester that never finished catching up.
   - **A range is listed from memory.** The location index keeps, beside each record's
     place, what the headers list of it (§6.2), so a listing is a walk over memory
     under one short hold of the persistence lock. The hold, like a fetch's record
     reads, is taken behind the lock's waiters: answering a peer is background work,
     and the scheduler's and the leases' writes go first. Read off disk, 512 records
     to a hold, the listing still kept the scheduler out 75–93 s at a time on `.5`
     while whiteworld caught up: a lock released and re-taken at once is re-taken
     before a waiter wakes.
4. **Compare.** It decides what to fetch:
   - Every listed record it does not hold, and that none of its other catch-ups is
     already fetching, is wanted. It never compares by `digest`: a record keeps its
     identity through every rewrite (§6.2), so one it lacks is never held under another
     `oseq`, and two records with equal bytes under different stamps are two values
     (§6.5).
   - It records as gone, in its applied set, exactly the `oseq`s the header lists as
     gone: records superseded or tombstoned and compacted away on the answerer by rules
     every member applies alike (§6.8). An `oseq` outside the answerer's
     complete ranges stays wanted. A later catch-up, often addressed to its origin
     (§7.1), finds it.
5. **Fetch.** The requester sends `FETCH { request, reply_to: self, from_node, origin,
   oseqs }` to the member that sent the headers. That member reads each record from its
   log and sends it as an addressed `EVENT`, then `DONE` once the last of them is
   written; the catch-up lane keeps their order (§4.2). Fetches are windowed: at most
   512 MiB of records outstanding at once (`FETCH_WINDOW`), so the requester sets the pace. A record a
   `FETCH` ends short of is fetched again; one its answerer cannot deliver after three
   fetches is left wanted for a later catch-up rather than holding this one open.
   Request numbers start from a random base in each process, so answers to a previous
   process's requests, still in flight to the node, never match this one's.
6. **Apply and record.** Fetched records apply like any other (§6.5). As each one
   applies, `applied_through` advances, and the `Replica` record persists it at the next
   group commit. A catch-up cut off by a disconnect or a restart resumes from there.

**Nothing is broadcast.** Headers and fetched records reach the requester only. Other
members see no catch-up traffic, so a member's return costs the group one answerer's
disk reads and one socket's bandwidth.

**The window slides.** Wanted records are fetched in segments of at most 32 MiB
(`FETCH_SEGMENT`), sixteen in flight inside the 512 MiB window, and each record applied frees its bytes from the window
at once, so the answerer's reads, the gateway and the apply overlap (`catchup.rs`). A
finished catch-up logs its records, bytes and MB/s.

**An own gap no member holds is gone.** A gap in a member's own origin is usually a
record a purge dropped that another member still holds, and a catch-up fills it. One no
member holds never fills, and every member's gap-free coverage of the origin stops at it.
Each `CATCHUP` carries its requester's applied set, so the member answering learns
whether that requester holds each of its own gaps below what it has written; a gap every
other member it can see has been found to lack is declared gone (`own_gaps.rs`), listed
gone from then on, and every member's coverage moves past it. A requester found holding
any of a gap withdraws the evidence. A member away while this is decided is not
counted.

**The answerer may itself be behind**, because round robin does not pick the
best-informed member. Its complete ranges then stop short for some origin. The requester
leaves the rest wanted, and its applied set shows that origin still behind its announced
`high_water`. That starts a catch-up addressed to the origin itself (§7.1). A member that
sent the missing records also still holds them as unsent or in flight, and delivers
them as §6.3 says. Every route to a missing record ends at the one member certain to
hold it, its origin, for as long as that origin exists.

**A member is ready** once its admission catch-up's last `FETCH` has ended in `DONE`
with nothing missing. It tells every cluster in `CAPACITY.state`. A ready member with
another tenant of its process still loading says so in `CAPACITY.process_loading`, and
is lent no characters (`docs/cooperative_admission.md` §4.4) while it otherwise serves
as ready. A gateway routes only
to ready members, and the first ready member of an app is what switches that app to
clustered mode there (§5.7). A member that is alone is ready on admission. A member in
fault mode is not ready (§7.7), and the last one going into fault mode reverts the app to
dumb mode on that gateway, as its leaving would.

### 7.3 Size

The headers for a million records are about 40 MB, which is cheap to send and to compare.
The records themselves are another matter. A member joining with an empty substrate
fetches the whole log, which can be many gigabytes: that is the cost of D5. Headers
first means it fetches each record once, and nothing it already holds.
The headers' `len` gives the loading page a total to show progress against, at most
nine bytes a record over what travels (§7.2).

### 7.4 Backpressure

A catch-up uses only spare capacity:

- The requester's fetch window (512 MiB outstanding) keeps the gateway's 1 GiB catch-up
  cap per member (§4.4) from being reached; a record larger than the window is fetched
  alone, and crosses the gateway on an empty lane. A `FETCH` whose `DONE` arrives
  short of records is fetched again.
- The answerer sends catch-up frames only when its ordered lane is empty and its
  socket's unsent bytes are under 8 MiB (§4.2). Live traffic that keeps the socket
  busy therefore holds catch-up back entirely, and a live event queued behind catch-up
  waits for at most that much of it to drain. The mark is what keeps a link busy and
  no more: 8 MiB is some seven milliseconds of a 10 Gbit link, where 1 MiB ran
  WhiteWorld's 465 GB catch-up at 100 MB/s with its disk 93% idle. Small records are
  held by the socket's send pump as well, which takes 64 messages and flushes one:
  past 65 unsent a send waits, whatever their bytes, so a live event is never behind
  more than that many frames of catch-up on a hop. Under catch-up of 100 k small
  records, H4 measures the live p99 against it (§14.2); its in-memory pipe holds a
  socket's 65 messages for that reason, and held to its bytes alone it queued tens of
  thousands and put the p99 at 700–770 ms.
- The writer waits for the socket to drain under that mark on the pipe's own count —
  woken by the fall itself (`pipe::drain`), never on a timer. Polled every 1 ms, the
  wait took a timer tick — ~15.6 ms on Windows — so about one 1 MiB mark went out per
  tick on each hop, ~64 MB/s at best, and a member joining `.5` caught up 35 GB at
  30–43 MB/s (2026-10-18).

A joining member on a slow link therefore catches up behind the live traffic, not in
front of it.

### 7.5 Full resync, once per process start

A member that has just started does not know which of its own events the group
received before it stopped. It may also hold records written by members that have
since gone, records no connected member has. It therefore offers what it holds, in both
directions, and does so **only on the first admission after the process starts**:

1. **Catch up.** It runs the catch-up of §7.2 first, from the position its `Replica`
   record persisted before it stopped. It pulls what the group wrote while it was down.
2. **Offer.** It sends `HAVE { request, reply_to: self, applied set }`, its applied set
   packed per origin, on one admitted socket. The gateway relays it to every other
   member of the app.

   ```
   u16 n_origins
   repeat: u64 origin | varint top | varint n_gaps | n_gaps × (varint start_delta, varint len)
   ```

   `top` is the origin's highest covered `oseq` and the gaps are the uncovered ranges
   below it, ascending; `start_delta` is a gap's start less the end of the gap before
   it (zero before the first), and both it and `len` are at least one. Varints are
   unsigned LEB128, minimal. Origins ascend and none repeats, so one set has one
   spelling and any other is refused. A member that is caught up sends about 10 bytes
   per origin. `CATCHUP.since` is packed the same way. The type both ends hold — a
   `through` and the covered ranges above it — is the `applied-set` crate, shared by
   the substrate and the `cluster` crate.
3. **Each other member catches up from it.** A member that receives the `HAVE` compares
   it with its own applied set. For any origin where the restarted member holds more,
   it runs §7.2's exchange against the restarted member directly: a `CATCHUP` with
   `reply_to` itself, then headers, compare, fetch. Each of those members gets back
   only what it lacked, addressed to it.
4. **Its own events are not sent again.** Every own event the previous process wrote
   counts as received (`Outbox::restart`): step 3 already delivers each one a member
   lacks, pulled by that member on the catch-up lane, and a member that joins later
   catches up at its admission (§7.2). Pushing them as well put a member alone in its
   group — no `ACK` to say any event was held — through its whole history on the
   ordered lane at every start, ahead of every request: 2.5M records on `.5`, and every
   request the gateway forwarded to it waited the ~8 minutes it took. Only events
   written since the start go out as §6.3 says.

From then on, until the process stops, the member relies on §6.3's retransmit and
§7.2's catch-up alone.

### 7.6 Loading phases

zend's loading steps (`zend/src/loading.rs`) and npcd's `LoadStep`
(`npcd/src/engine/loading.rs`) each gain two steps after `substrate`:

| id | label | unit | detail shows |
|---|---|---|---|
| `connecting` | "Connecting to the cluster" | clusters | for each `--cluster`: the URL, the attempt, the next retry in seconds, and the last close's reason (a 4410 says *rebuild*, naming both builds) |
| `catchup` | "Catching up" | records | records and bytes fetched against the total the headers listed, records skipped as already held, and which member is answering |

A daemon started with `--cluster` that reaches a cluster is not ready until it is
admitted on at least one and caught up, because serving from a substrate that is behind
is the thing to avoid. It does not wait for every cluster: the others join in the
background. One that reaches none goes on cut off and serves locally, as §5.8 says.

A later disconnect does not send it back to loading. The gateways stop routing to it on
the sockets it lost. Its `/v1/status` gains a `cluster` block with, per cluster: state,
session, last close, its own events in flight and unsent, and any catch-up in progress.

A terminal close (4410, 4426) leaves the daemon on its loading page with the reason
shown. It is not a crash, because the operator needs to read why. A member admitted to
upgrade (§3.5) shows an `upgrading` step instead: the build it is fetching, the bytes,
and its source.

The loading screens are `buildLoadingScreen` (`zend/web/index/boot.js`) and the
`#boot` list (`web/content/npcd/index.html`). They render the two new steps from
`completed_labels` and `current` as they render the existing ones.

### 7.7 Fault mode: the disk is full

A member whose disk fills **stays connected and switches to fault mode**. It does not
drop its sockets, crash or go quiet, because the operator has to see what happened, and
the group has to know the member can no longer write.

**When it enters.** Either of these puts the app's member into fault mode:

- **An append or a commit fails for lack of space.** That is `ERROR_DISK_FULL` or
  `ERROR_HANDLE_DISK_FULL` on Windows, `ENOSPC` elsewhere. The redo log's staging,
  segment rotation and group fsync (`persistence/mod.rs`) are where it
  surfaces; the log latches it (`persistence/space.rs`) until a test write succeeds.
- **The substrate's volume falls below a floor** of 2 GiB free, or 1% of the volume if
  that is larger. The member measures the volume once a second (`replicate/fault.rs`),
  so it normally enters fault mode *before* a write fails, with room left to write
  its own fault notice.

**Fault mode has one other cause: a candidate build that failed certification** (§3.8).
It behaves the same way, with no requests routed to it, roles handed back, and still
voting. Like a disk-faulted member it receives live events and applies only the
tombstones and the upgrade's decisions, and fetches the rest by the catch-up that leaving
starts.
The difference is only its disk, which is fine, so the table's rows that exist because of
a full disk do not apply to it. It leaves only by an admin's `certify-anyway` or `reject-build`, or by a forced
rollout of its build (§3.11), never by itself.

**A device that cannot take a turn reports `fault` too.** While the GPU context is
poisoned, or every device operation has failed out of memory for 2 s
(`candle::gpu_poison::device_failing`), `CAPACITY` says `fault` and `/v1/status` says
`"state": "fault"`, whatever the tenants report, so the gateways route the member no new
work. It gives up nothing else: its disk is fine, and the self-heal watchdog relaunches the
process once the streak has run 60 s (`host/src/self_heal.rs`), which hands its claims back
as any restart does. Until then a conversation it already holds still routes to it. Before
this, a poisoned member reported ready for that minute and answered every chat with an
empty stream.

**What it gives up**, because each of these needs a write it can no longer make:

| Role | What it does |
|---|---|
| Sticky claims (§5.4) | releases every claim with `UNCLAIM`, which needs no disk; the conversations move to other members, which catch up as any takeover does |
| World authority (§9.2) | sends `RELEASE` for every world lease, after writing what it still can; the proposer rendezvous names takes each world |
| NPC leases (§9.3) | stops its characters at their next turn boundary; their world's authority lends the leases elsewhere, as it would for any joined member that hands them back |
| Paxos acceptor (§5.9) | **keeps voting.** Its votes go to the preallocated vote journal, which never needs new space, so its promises stay durable with the volume full. A faulted member still counts toward the quorum, and a small group does not lose its majority because one machine's disk filled. |
| Paxos proposer and lease holder | proposes nothing and holds no lease. Holding a world means writing its state, which it cannot do. An install takes no upgrade lease for an app in fault mode (`leases_to_take`): the lease keeps two of an app's members from being down at once, and this one is out of service already. |
| Applying remote events (§6.5) | stops for a full disk, **except tombstones and the upgrade's decisions** (`Store::applies_in_fault`), and it sends no further `ACK`s. A tombstone — a timeline's, a section's or a file's — is a few hundred bytes and makes dead the records it names, which maintenance then reclaims: with the disk full, the space the group has deleted is one way back out, and a member that applied none of it stayed faulted for as long as the group kept writing. The upgrade's decisions — `certify/`, `rollout/`, `pause/` (§3.8, §3.11) — are the other: they are how a member installs a certified build, and one that dropped them held every release back for as long as it stayed faulted, the build that would clear its fault included (WhiteWorld, 2026-11-09). Everything else is fetched by the catch-up on leaving. |
| Serving API requests | the gateways route nothing to it, apart from `/v1/status`, `x-tokera-node` admin requests and aggregates, which it answers with its fault |

**What it keeps doing:**

- **its sockets, keep-alives, `CAPACITY` and `COORD`**, so it stays visible;
- **sending its own unsent and in-flight events** (§6.3). Reading them back from its log
  needs no free space, so what it wrote before the disk filled still reaches the
  group;
- **answering catch-up `FETCH`es** for records it holds, which are reads;
- **applying the tombstones it hears**, live or carried (`replicate/receive.rs`), so the
  records the group deleted become dead here too and maintenance can reclaim them;
- **installing certified builds.** It applies the upgrade's decisions it hears and
  installs as any member does, without the lease of an app in fault mode;
- **loading.** A member that starts in fault mode, or enters it while it loads, ends the
  `catchup` step without catching up, as a member cut off does, and loads on what it
  holds (`host/src/cluster/mod.rs`, `catch_up_ends`). It asks for nothing in fault mode,
  so a load that waited for its catch-up never reached the steps that show a build
  works, never printed its proof line, and every trial of it was rolled back — the
  build that would clear the fault included (WhiteWorld, 2026-11-09). Leaving starts the
  catch-up, and it is routed nothing until it has;
- **trying to free space.** Once a second it runs a maintenance `Drop`, which unlinks a
  segment holding only dead records and needs no scratch space
  (`persistence/maintenance/mod.rs`). It does not start a `Compact` or `Combine`, which would
  need room it does not have — nor expire tombstones, since a tombstone shrinks only
  inside a full compaction (§6.8).

**The gateway still relays live events to it.** The gateway never decodes a record, so it
cannot pick the tombstones and decisions out; the member does, applies them, and drops the rest at
once, so its lane drains as fast as it fills and the lag cap (§4.4) still bounds it. What
the member drops is what its catch-up fetches later.

**When it leaves.** Free space has to come back above twice the floor, and a test append
plus commit must succeed. The member then:

1. catches up (§7.2) on everything relayed while it was faulted;
2. becomes ready, and may propose and hold leases again; it never stopped voting;
3. becomes routable again, and takes leases and claims as any member does.

The hysteresis stops it flapping in and out of fault mode at the edge of the floor.

**A zend turn caught by the fault** fails its seal and returns the error to the client.
The conversation's claim then moves, so the client's retry is served by another member.

**Visible in the gateway.** Fault mode is a member state of its own on the status page
(§12.2):

- free space against the floor, and since when;
- what the member gave up: claims, worlds, characters. It keeps its vote, and the page
  shows it still voting;
- how much is still unsent from it;
- whether it is freeing space, and how much it has freed.

Entering and leaving are entries in the coordination log (§12.3). `/v1/status` on the
member itself carries the same fault in its `cluster` block, so its own health check
shows it too.

### 7.8 A member away too long

An expired tombstone is forgotten everywhere (§6.8). So a member away longer than the
retention cannot learn of a deletion it missed, and its copy of the deleted records would
stand for ever. No other member takes them back: each has their `oseq`s in its applied
set, gone or held. But the member itself would go on serving them. So a member that
comes back after too long drops what it can no longer trust, before it applies or offers
anything, and syncs afresh.

**When it was last joined.** `substrate/JOINED` holds one wall-clock reading in
milliseconds (`persistence/joined.rs`). The replicator rewrites it once a minute while
the member is joined and caught up on at least one socket (`replicate/tick.rs`,
`Store::mark_joined`). A store with no file has never been judged: its first open writes
one and drops nothing.

**At open.** A writable open reads the file before it walks the log
(`SubstratePersistence::open_adopting`):

| Away | Dropped |
|---|---|
| up to 20 days | nothing |
| over 20 days | every record another origin wrote |
| over 30 days | those, and its own records whose `hlc` is before the reading |

A dropped record is walked past as if absent. It never reaches the substrate, an index
or the open's sink, but it still advances the clock and the `oseq` counter, so the node
never mints an identity twice. The replica then forgets every other origin, gone
`oseq`s included. The open compacts the store, so the dropped records leave the disk, and
restarts the clock. What the member wrote after it was last joined is kept: no other
member has it.

**Taking back what the cluster still holds.**

- **Other origins.** Nothing of theirs is applied any more, so the admission catch-up
  (§7.5) lists and fetches everything the answerer holds. What a deletion took is not
  listed, because it is gone everywhere.
- **Its own records.** Each one dropped is a gap in its own written set, below that
  set's top. The applied set it offers and asks from carries the gaps, so an answerer
  that holds the records lists them, and they are fetched like any other. Applying one of
  its own records is allowed only into such a gap (`remote/apply.rs`). An `oseq` it never
  minted is still refused as `OwnOrigin`, and the refetched record is not tapped out
  again. An own `oseq` listed as gone closes its gap.
- **Across restarts.** The `Replica` record (§6.2) carries the node's own written set
  beside the other origins' applied sets, once the store holds any `Replica` record. The
  walk takes the own entry from the **latest** record alone, not as a union, so a closed
  gap stays closed. Below the entry's top its gaps stand; above it, every own record
  written since is held.

`own_through` is the top of the own written set: everything up to it is written, and below
it a gap is a record other members hold for it.

---

