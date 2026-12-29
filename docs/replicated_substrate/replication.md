*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 6. Replicating the substrate

### 6.1 What replicates

Every record a **runtime writer** appends through `append_record` or
`append_recurrent_parts` (`persistence/appends.rs`) is an event, K/V `Chunk`
records and recurrent `Snapshot` records included (D5). Not events:

| Record | Why it stays local |
|---|---|
| `HeaderIndex` | derived from the local log's own offsets |
| `ModelKey`, `Tokenizer` | the binding; equal on every member by the model lock (§3.6) |
| `Template` | the projection schema compiled into the build; equal under one build floor |
| `BranchCheckpoint` | a content-keyed cache; any member can rebuild it |
| maintenance relocations (`append_raw_record`), maintenance re-emissions, full `compact()` | housekeeping of records that already have an identity |

Provenance is the entry point, not a flag. `append_record` and `append_recurrent_parts`
**originate**: they mint the record's identity (§6.2). `append_carried` writes a record
under the identity it is handed — a maintenance re-emission, a compaction, and a remote
apply (§6.5). `append_raw_record` stages a record's bytes verbatim, header and identity
included. Only originating appends are tapped. `HeaderIndex` is the one record written
with no identity at all (every identity field zero).

### 6.2 Identity

- **The header gains six fields** (`persistence/record/header.rs`). Housekeeping preserves all
  six: a relocation copies the header verbatim, and a re-emission or compaction
  re-encodes the record with the values it carried. That needs the resident in-RAM
  state to keep each value's stamp beside it.

  | Field | Meaning |
  |---|---|
  | `origin: u64` | the writing substrate's node (§3.7) |
  | `oseq: u64` | that origin's event count, from 1 |
  | `gen: u64` | the generation (§6.7): the writer's current generation, or ⊤ for a record written while cut off, until a local `Rebase` fixes it |
  | `hlc: u64` | a hybrid logical clock reading, `(wall_ms << 16) \| counter`: each record takes `now_ms << 16` when that passes every reading this member has taken or seen, and the highest such reading + 1 otherwise. Causally later records always carry a later `hlc`, whatever the wall clocks say, and the high 48 bits still read as milliseconds for tombstone ages (§6.8) |
  | `epoch` | the claim or lease epoch (§5.4) the record was written under; zero for records no claim governs |
  | `digest: u128` | the existing `ContentHash` (`persistence/content_hash.rs`) over the whole payload. It covers what the `crc` does not: a `Chunk`'s metadata, and every other payload |

  `(gen, epoch, hlc, origin)` is the record's **version stamp**: a total order every
  member computes the same way. §6.5 uses it wherever two records compete for one key,
  and §6.6 orders a timeline's turns by it.
- **A value and its record carry one identity from the start.** A runtime write that
  changes the substrate in memory and hands the record to the persistence writer thread
  mints the identity *when it changes the value*, through the minter the persistence
  layer shares (`persistence/identity/minter.rs`), and the writer appends the record
  under it (`append_carried`). The in-memory value is applied by the same stamped rule
  as any other record, so two local writes that reach the log in the opposite order to
  their minting still leave the substrate holding the greater one, as a replay will.
  Records whose value lands in the substrate only after the append — `Tokens`, the
  recurrent records, K/V chunks — are minted by the append itself.
- **The applied set is also where the catch-up is up to.** It is a per-origin version
  vector: `applied_through` plus the ranges above it already held. `oseq` only ever
  grows, so one number per origin says how far this member has caught up on that
  origin.
  - It is persisted as a new resident record, `Replica` (tag 28), written at each group
    commit in which it changed. Compaction keeps the latest. On open the set is the last
    `Replica` **plus** the `(origin, oseq)` of every record the walk meets, so records
    appended after the last `Replica` are never lost from it.
  - A member's **own** origin is not in it: its own `oseq`s so far are all applied, and
    the walk recovers the next one. So a member that never applies another origin's
    record writes no `Replica` at all. `Replica` is local housekeeping, never
    replicated, and carries no identity (`persistence/replica/`).
  - A catch-up cut short by a disconnect or a restart resumes from the last `Replica`,
    never from the beginning.
  - `oseq`s a catch-up learned exist nowhere any more (§7.2) are recorded in it too.
    Without it, a record superseded and dropped by compaction would look missing and be
    asked for again on every catch-up.
- **An `(origin, oseq)` → location index** sits beside the applied set and is rebuilt
  by the same walk. Maintenance relocates records, so the sender reads an event it
  owes, and an answerer reads a fetched record, through this index. A location captured
  earlier would be stale. An `oseq` whose record maintenance dropped is gone, and its
  own origin knows it. An origin's `oseq`s are dense, so the index is a vector per
  origin of 48 bytes per record: one word for the segment and the record's offset in
  4 KiB blocks, and beside it what a catch-up's headers list of the record (§7.2), so a
  listing never reads the disk. The record's size is read from its header when it is
  read.
- **A substrate written before this design** has no origins. Its first writable open
  runs the full `compact()` once, stamping as it writes (`persistence/adoption.rs`):
  every record an origin writes takes this node's origin, a fresh `oseq`, the current
  generation and a clock reading. There is no mixed mode — a record with no identity
  cannot be named, fetched or ordered against another member's, and the file events'
  payloads changed form with their naming (§6.2, VFS) — so adoption does not wait for
  `--cluster`: it runs before anything is served, and the store opens again.
  - The rewrite writes each timeline's turns in turn order and labels in creation
    order, so the stamps keep every ranking the store had: each turn stays at its
    index, and each conversation at its place in the listing.
  - A section's records take its declaration's new `oseq` as their generation; a turn
    tombstone names this node as the turn's writer; file events and their tombstones
    gain this node as their writer.
  - Local housekeeping keeps no identity: the header index, the model binding, the
    branch-checkpoint cache, and the member's `Replica`, `Deleted` and `Rebase`
    records.
  - The trigger is a record an origin writes that carries no identity. A tombstone
    without one is not a trigger: this member writes its repair tombstones that way
    (§6.5). **Two substrates that were once copies of each other must not both be adopted
  this way.** Each would claim the shared history as its own, and every member would
  hold that history twice under two origins. A machine joins from a fresh substrate and
  fetches the group's history by catch-up (§7.3). Only the first member of a group
  adopts a pre-existing substrate.
- **`TimelineId`** becomes `(unix_ms << 20) | r`, where `r` is 20 random bits, bumped
  per process to stay monotonic (`projection/ids.rs`). It keeps time order at
  millisecond grain and makes a collision between members need the same millisecond and
  the same 20 bits. The new ids are above 2^60, above every microsecond id already
  written, so old and new never meet. zend dialogue ids stay `hash(conv_id)`.
- **zend passthrough timelines become `hash(conversation key, n)`** — the key §5.2
  routes it by — like dialogue ids,
  in place of an allocated id (`passthrough::conversation_timeline`). Two members that
  serve the same passthrough conversation then name one timeline, not two. `n` counts
  the conversations already opened under the key: a client that edits its history
  opens a new conversation under the same key, and takes the first `n` whose timeline
  names nothing yet — neither registered nor deleted (`ConversationEngine::
  is_timeline_free`). Its routes are `Sticky` on the same key (§5.2).
- **npcd interaction ids** become `<nid>-<counter>` (§5.2).
- **Turn streams are indexed per writer** (§6.6): the stream id is unchanged, and the
  index keys each stream `(stream_id, origin)`, so two members' turns at one index never
  share a record key. **VFS events** are keyed `(timeline, origin, seq)`
  with `seq` per origin, and a `VfsTombstone` kills `(origin, seq)` pairs, so two
  writers' events never collide either (`persistence/vfs/index.rs`). A conversation's
  events read back by key and, within a key, in stamp order. A `VfsTombstone` that
  kills another member's event is kept by compaction, because that event can still
  arrive after it and must still die; one that killed only this member's own events
  has nothing left to kill once compaction drops them.

### 6.3 Emitting

The tap hands each `Origin` record's encoded header line and payload to the member's
cluster client: a bounded, non-blocking queue per socket, feeding that socket's ordered
lane.

**Which socket an event takes.**

- **An event a request caused** (§6.4) goes out on the socket that request arrived on.
- **A catch-up answer** (headers, fetched records, `DONE`) goes out on the socket its
  `CATCHUP` or `FETCH` arrived on. That gateway is the one that reaches `reply_to`.
- **Every other event** is dealt round robin across the app's admitted sockets, one
  whole event at a time, so its fragments never split across sockets. This covers the
  persistence thread's K/V, a background ingest and an npcd character's own turn. The
  load spreads evenly over the clusters.

**The log is the source of truth, not the queue.** Persistence never waits on the
network. The cluster client keeps no event bytes in memory, only `oseq`s. It reads an
event from the local log when it sends it, through the `(origin, oseq)` → location index
(§6.2), because maintenance may have moved it since it was written. An unsent event
that maintenance has since dropped as superseded is not sent: what superseded it is
sent instead, and a catch-up records the dropped one as gone. Each of the member's own
events is in one of three states:

| State | Means |
|---|---|
| unsent | written to the log, not yet put on any socket — every socket was down, or its queue was full |
| in flight on socket *s* | sent on *s*, not yet covered by a `RECEIPT` from *s*'s gateway |
| received | covered by a `RECEIPT`; the gateway has taken it in and relayed it |

**Retransmission is the sender's job.**

- When a socket drops, every event in flight on it goes back to *unsent*. Those are
  exactly the events it sent since the last `RECEIPT` it got, the ones with no round
  trip behind them.
- Unsent events are re-sent in `oseq` order on whichever admitted socket takes them
  next: a surviving cluster at once, or the same cluster when it reconnects.
- A reconnect therefore needs no resync of the member's own events. Everything the
  gateway might not have is still owed and goes again, and anything a receiver already
  holds is a duplicate, skipped by `(origin, oseq)` (§6.5).
- The gateway repeats no `RECEIPT`, and one may arrive before the member has recorded
  which frame its event was. Each open socket keeps the last frame receipted on it, and
  an event recorded at or under that frame is received at once.
- **An event taken for a socket is handed to it, whoever asked.** A request's flush
  (§6.4) runs inside the response, and a client that hangs up drops the response at
  whatever it waits for. The events it has taken go out in a task of their own
  (`replicate/send.rs`): dropped with the response, they stood queued on a socket that
  never carried them, for as long as the session lived.
- **An event with no receipt for a minute is sent again, on the same socket; a minute
  later still, the session is closed** (`replicate/receipt_watch.rs`). The watch follows
  one event at a time, the oldest in flight, since a few stuck ones do not show in a
  count that moves with the traffic. Closing comes second because the session carries
  every reply streaming over it too: closed at the first sign, it ended 32 chats at once
  on BlackWorld (2026-12-29) over events that needed only to be sent.

A request-bound event whose socket dropped is re-sent like any other. Its request has
already failed (§5.6).

**Events are applied as they arrive.** One origin's events may travel through different
clusters and reach a receiver out of order. They are applied in the order they arrive.
§6.5 says why that is safe.

### 6.4 Events before the response

A request's response ends only after the events it caused are on the socket ahead of
it (`host/src/cluster/flush.rs`). A `GET` or a `HEAD` writes nothing, so its response
ends with its body: waiting out the writer's queue for one held every console status
poll behind the cast's seals until the gateway's 3 s deadline, and the page read that
deadline as the daemon going away. When the handler's body is done, a request that
can append takes a
write ticket (`PersistenceOwner::ticket`, the substrate writer's enqueue counter;
`persistence/writer.rs` queues jobs FIFO) — and waits until every job at or below it is in the log, which taps its
records. Every own event still unsent then goes on the request's socket, and one that
already left round robin on another socket is waited for until that gateway has
receipted it. Only then does the response end: a body of unknown length sends its
terminating chunk, a body of known length its last frame, held until now, and a response
with no body its head. Stream frames and events share that socket's one ordered lane
(§4.2), and the gateway relays a member's events in arrival order. So any request *that
gateway* routes to another member afterwards lands behind those events on that member's
ordered lane, and that member serves a stream a gateway opens only once every record that
arrived before it is applied (`AppMember::run`). The request sees what they wrote.

**A member's own status reads no record, and waits for none.** The gateway opens a
`GET /v1/status` stream towards the target `unordered` (`cluster::member::unordered`), and
the member serves it at once. Held behind a member applying a backlog, it missed the
aggregate's 3 s deadline, and the member read as not answering while it served
(WhiteWorld, 2026-12-23: `records ahead of a request are not applied after 10s`). A
member behind on what it applies is taken off the routing by the gateway (§6.4a), so
what it serves late is only what it holds itself.

Events no request takes wait 100 ms (`GRACE`) before the round robin sends them, so a
short request's own events leave on its socket rather than on whichever socket the round
robin would have picked.

A later request taken by a *different* gateway has no such ordering. For a sticky key
the claim covers it: the request goes to the claim holder, which wrote the events, and a
takeover waits to catch up (§5.4). An `Any` read of replicated state through another
cluster is eventually consistent. It sees the write once that member has applied it,
normally within one relay hop.

This covers the records a turn writes while it runs: `StreamDecl`, `Tokens`, `Label`,
`ConvState`, `VfsEvent`, `TurnIndexPage`, `WideQSig`, `ProjectionEvents`. A turn's K/V
`Chunk` records and its `Commit` are written later, when the persistence thread moves
the turn warm → cold (`persistence/thread/mod.rs`, `persistence/writer.rs`). They
follow on the ordered lane one persistence pass after the response, and the affinity
catch-up barrier (§5.4) is what keeps a moved conversation from outrunning them.

A collected (non-streaming) chat reply ends at its last turn's end, before that turn's
seal: the client has the whole answer, and the seal, its commit and the journal draft
follow (`zend::api::chat::collect_completion`). The sealed turn's records are therefore
written after the response ends, outside its write ticket. They are covered as a sticky
key's are: the conversation's claim stays with this member until the turn's last record
is written (`turn_claims::hold`), so the next request on it is served here.

### 6.4a A member behind on what it applies

A stream waits for the records ahead of it for at most `APPLY_WAIT` (10 s), and is then
served anyway. A member applying a backlog therefore answers every request routed to it
late, and past the wait from what it holds without what it was sent. WhiteWorld's zend,
applying BlackWorld's re-ingest behind its own seals, did both (2026-12-23).

So the gateway judges it (`cluster::gateway::apply_lag`). Every 250 ms it marks the highest
`oseq` of each origin it has relayed live to each member, and it reads the member's
`ACK`s against those marks — and its `COORD`, which says what it holds past a hole an `ACK`
cannot pass. The oldest mark not covered is how far behind the member is. Past **5 s** it
is *behind*: routed no new request, though still asked for its status and still serving
the conversations it holds, until it is back within **1 s**. The placement log names it
`passed over (behind)`, and the member's row on the status page says `behind`.

It is a measure of time, not of count: a member a few hundred records behind a busy writer
applies them in milliseconds, and a count (`SYNC_SLACK`) would take it off the routing for
as long as the other member writes. And it holds only while another member serves: the
last one serving is routed what it can answer, late, rather than nothing.

### 6.5 Applying a remote record

The member's cluster client applies `EVENT`s itself, in batches, under the substrate
write lock. That is how the persistence thread installs tiers today
(`persistence/thread/mod.rs`), so the scheduler is not involved. A projection that reads
the substrate sees each batch whole or not at all.

**As they arrive, with no reorder buffer.** The applied set is a version vector *with
gaps* (§6.2). An event that overtook a lower one is recorded exactly, and the lower one
is still taken when it arrives.

**The requirement: arrival order must not matter.** Once a member has received a set of
events, its substrate must be the same whatever order they arrived in. Tombstones are
the exception by design: they remove what they name.

Replaying a record twice is harmless today, but applying two records in the opposite
order is not, because nearly every apply overwrites (§1.3). Members receive one origin's
events in different orders, and several origins' events in different interleavings, so
every apply must be **order-independent**.

The open walk needs the same thing. A member's log is in *arrival* order now, so
replaying it at the next start meets records in an order no writer chose.

**The rules.** Each applies at runtime and in the walk alike, through one code path.

| Records | Rule |
|---|---|
| Keyed values: `StreamDecl`, `Chunk` and `Tokens` locations, `Snapshot` (an empty payload is a value meaning *retracted*), `BranchCheckpoint`, `ConvState`, `TreeMetadata`, `DebugId`, `CustomObject`, `Npc`, `Distilled`, `ProjectionEvents`, `WideQSig`, `TurnIndexPage` | **Greatest version stamp wins** (§6.2). The substrate keeps each value's stamp beside it, and a record replaces the value only if its stamp is greater. The result is a max, so it is the same in any order. |
| `Label` | Per field: each of `conv_id`, `label` and every `custom` key keeps the value with the greatest stamp. |
| `Commit` | `committed_through = max(…)`, never overwrite. |
| conversation order (`conv_order`, `substrate/apply_records.rs`) | Taken from the `hlc` of the record that first named the `conv_id`, not from a counter that counts arrivals. |
| `TurnCoupling`, VFS kills, applied-set gaps | Set inserts, which commute already. |
| **Turn streams** (`Chunk`, `Tokens`, `WideQSig`, `TurnIndexPage` under a turn's stream id) | **Indexed per writer.** The index keys a turn stream `(stream_id, origin)`, so two writers' turn *N*, which share `turn_stream_id(timeline, N)`, never overwrite each other's entries. A lookup by stream id, which is all any caller does, resolves to the turn that holds that index in the timeline's stamp order (§6.6). That is decided by the stamps, not by which arrived last. |
| **Records that need a parent**: `TreeMetadata`, `DebugId`, `TurnCoupling`, `Label`, `ConvState`, and every timeline-scoped value | **Wait for the parent.** A record whose timeline is not registered yet is held, with its identity, in a pending map keyed by timeline (`substrate/pending.rs`), and applied by the decl that registers it. Nothing is dropped for arriving early. A stream's own records (`Chunk`, `Tokens`, `WideQSig`, `TurnIndexPage`, `ProjectionEvents`, `Commit`) need no holding: they are indexed under their stream as they arrive, and a stream another origin wrote is not an orphan for want of a decl (§6.8). |
| **Timeline `Tombstone`** | **Dominates.** It is a fact about the timeline, not a value. Every record for that timeline, earlier or later, is dead at read: no projection, listing or gather sees it, and every rewrite drops it. A remote record it dominates is not written at all (below). `register_timeline` registers it **dead** rather than refusing it: a refused registration would turn the next append of a writer that has not heard of the deletion into a fault, while a dead one is filtered at every read. Its `Snapshot` stream is **retired**: the tail goes, and a snapshot arriving after the tombstone, however late and whatever its stamp, is not installed (`Substrate::retire_snapshot_stream`; a `Distilled` marker retires it the same way). Compaction **keeps** timeline tombstones as resident records, because a record replicated late, say by a member that was cut off, must still find the tombstone and die. A tombstone **expires** once a complete compaction has run since it and it is more than *N* days old (§6.8). |
| Turn `Tombstone` | Dominates its turn the same way. It names the turn as its writer wrote it — the index the writer gave it and the writer's origin (`turn_writer`) — because a turn's index is its position in the timeline's stamp order, which another writer's turn can move (§6.6). It commutes with the timeline tombstone, which subsumes it. |
| **Section generations** | A section's **generation** is named by the writer of the `StreamDecl::PromptSection` that started it and that decl's `oseq`. Every record of the section carries the generation's `oseq` in its header's `epoch` (`Minter::mint_for`; the minter knows the generation of each section it is writing, and recovers it at open from its own records). A `SectionTombstone` names the generation it ends, `{writer, oseq}`, and that generation is ended for good: its decl is refused and every record that carries it is dropped, before or after the tombstone (`substrate/ended_sections.rs`). A decl that is installed drops whatever its writer's stream still held of an earlier generation. The live generation is the decl with the greatest stamp that no tombstone names. Two members that prefilled one section each hold a generation of it, so a retire for a rebuild writes one tombstone for **every** generation that stands; ending only the live one left the other member's older seal live in its place. A caller that decided on the retire earlier names the generations it saw (`Substrate::section_generations`, `retire_section_generations`), and one started since is untouched; a stream none of whose generations stands is retired already, and nothing is written for it. A tombstone written before generations names none, and keeps the append-order rule every unstamped record has: it ends the unstamped stream as the log stands, and an unstamped decl after it starts it again. |

**Deciding whether to write.** In order:

0. **Unknown type:** the record's type tag is not one this build decodes. This happens
   while builds are mixed (§3.5, §3.11). Writing it would gain nothing: the walker skips
   an unknown tag (`persistence/walker.rs`), and compaction keeps only what substrate state
   holds, so the record would be appended unread and later deleted. Marking it applied
   would be worse, because no catch-up would ever fetch it again, even after this member
   is upgraded.
   - So the record is not written and not marked applied. Its `(origin, oseq)` and its
     type, as its header names it, go in a **deferred** set, kept in `Replica` beside
     the applied set (§6.2). The name, not a numeric tag: a header names its type, and
     a build that does not know the type has no tag for it either.
   - A catch-up does not ask for a deferred `oseq`, so the record is not fetched over
     and over on a build that cannot read it.
   - When a build that knows the tag opens the substrate, it moves those entries back to
     wanted, and its first catch-up fetches them from a member that holds them. The
     origin always does.
1. **Duplicate:** `(origin, oseq)` is already in the applied set. Skip without writing.
2. **Dominated:** a tombstone covers the record's timeline or turn, or its section
   generation has ended, here (`Substrate::dominates`). Skip it, and mark it applied.
   - **A turn's declaration is the exception: it is written, dead at read.** It is the
     one record of a turn that names the timeline; a turn stream's own records name
     only their stream. Written, it makes every record of the stream arriving after it
     dominated too. Skipped, those records would arrive as records of no timeline and
     be kept for a declaration that never comes (§6.8).
   - A stream's own record arriving *ahead of* its declaration cannot be judged, and is
     written. The declaration's arrival makes it dead at read like the rest.
3. **Superseded:** the value the record sets is held here under a greater stamp
   (`Substrate::outranks`). It would lose on arrival and be dropped by the next
   rewrite, so skip it and mark it applied. The test is the stamp, never the `digest`:
   two copies of the same bytes under different stamps are two values, and every member
   must hold the greater. A third record ranked between them wins against one and loses
   against the other, so members that kept different stamps for one value would
   diverge on it. A `Label` merges field by field and a `Commit` takes the greatest
   mark, so neither is ever superseded whole; a set insert never is.
4. **Otherwise** verify the `digest`, and the golden or CRC (`persistence/record/crc.rs`), then
   append it locally as `Remote`, with padding added back and every header field kept.
   That gives it a local location. A record that fails verification is refused and
   fetched again.

A record is also refused, never written and never applied, when it carries no identity,
when it is a type that never leaves its writer (§6.1: `HeaderIndex`, `ModelKey`,
`Tokenizer`, `Template`, `BranchCheckpoint`, `Replica`, `Deleted`), or when it is this
member's own record past every `oseq` it issued — another member holding what this one
lost. The member's clock observes every record it applies or skips, so what it writes
next ranks above it (`persistence/remote/`).

**A type that never leaves its writer is never fetched either.** A catch-up's answerer
lists such a record gone (`persistence/listing.rs`), and a requester counts any it is
listed gone too (`Store::travels`, whatever the answerer runs): the requester marks the
`oseq` applied, and its applied set has no hole there. Listed as a record, it was
fetched, refused and fetched again on every try of every catch-up — a member joining
`.5` on 2026-10-17 refused 164 of them and caught up on nothing. **Nor is it sent
live:** its writer counts it written but never taps it (`track_identity`), so a peer
learns of the `oseq` from the writer's announced high water and a gap catch-up lists
it gone. Tapped, the template every restart writes was sent, refused and left a hole
on both members (2026-11-11).

**Taking the substrate lock.** Apply takes the substrate write lock once per batch and
never nests a read inside a held guard. Windows SRW locks deadlock on that
(`docs/shared_model_host.md`, `projection/resolver/log_reconstruct.rs` `recover_turn_chunks`).

**Applying it.**

- **Index state.** The record goes through `apply_walker_entry` (`substrate/loading.rs`),
  rewritten to the rules above. It already works on a live substrate.
- **Turns.** The batch adopts each turn it completed (`persistence/remote/adopt.rs`)
  once the turn is **complete**: its `StreamDecl`, its `Tokens`, and every `Chunk` the
  decl's block range calls for (`n_layers × (block_end − block_start)`, the count
  `persistence/resume/` checks), in any order of arrival. A `Commit` is not
  enough on its own. A turn whose declaration claims no K/V — a summary node — holds
  nothing more than its declaration, and a distilled timeline's turns were shed on
  purpose, so either is complete as declared (`persistence/remote/completeness.rs`).
  The `Distilled` marker can arrive after the turns it covers, so applying one makes
  every declared turn of its timeline a candidate for adoption, as a turn's own
  records do (`persistence/remote/apply.rs`). A transient timeline's K/V is never
  written, so the marker is the only thing that can complete its turns on another
  member.
  - The turn goes in the slot its stamp gives it in the timeline's order (§6.6). A
    position below it that holds nothing is a **gap**: an empty placeholder the
    substrate records as one (`substrate/turn_placement.rs`). Reconstruction fills a
    lost declaration's position with a gap too.
  - **A turn that completes later takes its gap in place.** Catch-up delivers a
    timeline's turns in any order, so turn *N + 1* is often adopted before turn *N*;
    filling *N*'s gap moves no index, and needs no reload. Only a turn ranked below a
    turn this member *holds* — one that moves it — does (§6.6): the declaration's
    placement reports the positions it moved turns off, and a held turn among them
    flags the batch for a reload, which then adopts nothing.
  - Its residence is created **cold**: the cold refs point at the local copies, and K/V
    loads on first use through the existing `elevate_to_hot`. Tree metadata, the gallery
    epoch and the summariser queue are touched as `restore_turn` touches them.
- **An incomplete remote turn is pending, never corrupt.** Today a turn with some of its
  chunks is `Corrupt`, and the layer's corrupt-turn policy can tombstone the timeline
  (`persistence/resume/`, `projection/resolver/`). For a remote
  turn whose pieces are still arriving that would be fatal, and the tombstone would
  replicate.
  - So a remote turn short of pieces, at runtime or at open, is *pending*: it is left
    out of the projection, its position holds a gap, and its missing `oseq`s are wanted
    by the next catch-up. A remote turn whose records are all here but unreadable is
    the same: this member's bytes are at fault, not the conversation, and a tombstone
    here would refuse the copy that repairs it.
  - Integrity repair tombstones stay what they are, a local judgement about this
    member's own turns. They are written `Housekeeping` — with no identity
    (`write_repair_tombstone`, `write_repair_turn_tombstone`), so no `oseq` is spent on
    them and no member is ever sent one — and a member repairs a corrupt remote turn by
    fetching it again.
- **Sections.** A remote section becomes a cold section residence the same way, under
  its live generation.

**Portability.** K/V bytes from another machine are valid here, though not identical to
what this machine would have written (§1.3). The model lock makes the weights the same
(§3.6), and each block's format is self-describing in its `ChunkPayload`
(`persistence/record/chunk.rs`). Per-machine calibration chooses which format a block gets, not
how it is read.

### 6.6 Two writers on one timeline

Affinity and leases make one member the writer of a timeline. Two cases can still
produce a turn at an index another member also wrote:

- a member partitioned past a move, which did not see it and kept writing;
- a member cut off from every cluster that served the conversation locally (§5.8).

**Two writers' turn *N* share a stream id, and the index keeps them apart.**
`turn_stream_id(timeline, turn_index)` (`persistence/content_hash.rs`) is
unchanged. It is derived at many call sites across the scheduler, the projection assembler
and cold load (§1.3), and the hot path stays as it is.

Instead, the substrate's stream index keys a turn stream `(stream_id, origin)`: each
record carries its origin in its header (§6.2), so the index always knows whose it is.
Two writers' `Chunk`, `Tokens` and index-page records never overwrite each other's
entries; without that their K/V would interleave under one key, which would be
corruption, not a conflict.

**A timeline's turns are ordered by stamp.** Nothing is chosen and nothing is lost:

- Every committed turn of a timeline is in it, ordered by its decl's version stamp
  `(gen, epoch, hlc, origin)` (§6.2).
- The turn at index *N* is the *N*-th in that order, counting the gaps below. The order
  is the same whatever order the decls arrived in.
- A lookup by `turn_stream_id(timeline, N)` resolves, through the index, to the
  `(stream_id, origin)` entries of that *N*-th turn. The index keeps that map beside
  itself, so callers stay as they are (`substrate/stream_index.rs`).
- **A turn never sits below the index its writer gave it.** A declaration lost in a crash
  leaves a gap, and the turns above it stay where they were written. So each turn's
  position is `max(previous + 1, its own index)` down the stamp order: for one writer
  exactly the indices it wrote, for two the interleaving the stamps give. Reload fills a
  gap with an empty placeholder (`projection/resolver/turn_log.rs` `fill_turn_gap`). A writer's
  next turn therefore always takes an index no stream of its own holds.
- A declared turn is reached only through its position. An id whose position holds no
  turn names nothing, even when another writer's turn further up was written under it.
- **Sections are indexed per writer too.** Two members' prefills of one section share its
  content-addressed id and differ in their bytes. Both are kept, and the id resolves to
  the declaration with the greatest stamp.
- Everything keyed by a stream's own records is keyed by the writer as well: the
  dead-byte accounting, the metadata locations, maintenance's carry and its relocation
  watch. Neither writer's record supersedes the other's.

For a single writer this is the order it wrote in: its stamps rise with every turn. Two
writers' turns interleave by stamp:

- **A writer that kept going past a handover** sorts before its successor, because the
  successor's claim epoch is greater (§5.4). That holds within one generation. A
  generation changes only at a rejoin (§6.7), and a turn written after a later rejoin
  sorts after, whatever its epoch.
- **A member cut off from every cluster** sorts after everything the group wrote
  meanwhile, because its generation is fixed above all of it when it rejoins (§6.7).

The turns keep the K/V they were written with. A turn written while cut off was
generated against the conversation as that member last saw it, and is placed after what
the group wrote meanwhile. The projection reads it from there as it reads any turn,
placing it by provenance, not by its original position.

**A turn can arrive ranked below a turn already held.** Most arrivals append, but two
do not:

- **At a rejoin.** The cut-off member's catch-up brings the group's turns in, ranked
  below its own detached ones (§6.7).
- **After a takeover across gateways.** The gateways are independent (§4.3). A member
  connected only to gateway Y does not see a holder connected only to gateway X, so it
  may take over a conversation that holder is still writing (§5.4). When the two sides
  meet again, the former holder's turns rank below its successor's by epoch, and land
  below turns the successor's side already holds.

Either way, the member that receives the turn **reloads**. A turn's index is what the
hot path's `turn_stream_id` derives from (§1.3), so the indices of a live timeline must
not move under it.

1. The member stops taking work, as `drain` does (§12.4). It hands back its claims and
   the gateways route nothing to it. A rejoining member is not serving yet anyway.
2. It runs the reload a compaction already uses (`engine.reload_substrate()`,
   `candle-conversation/src/engine/services.rs`; the `ReconstructSubstrate` request on the scheduler thread). No
   new hot-path code is involved.
3. It becomes ready again.

**The reload rebuilds the whole substrate**, not one timeline. It costs what loading the
substrate costs at startup, so a rejoin or a cross-gateway takeover costs that member
one load. It runs on a live substrate, so every turn is put at the position the log
gives it, not appended (`Substrate::reload_turn`): a turn the log puts where it already
is stays there with its resident K/V; one the log does not hold yet stays as it is; one a
rerank displaced takes a fresh residence, and the displaced K/V is released once no
working set holds it. Appending instead duplicated every timeline's turns at indices no
chunk is keyed by (`.5`, 2026-10-20). The second case needs the gateways to disagree about which members are
connected, and it is rare. The status page counts reloads and their cause (§12.2).

VFS events are keyed by origin (§6.2) and follow the same order.

### 6.7 Writing while cut off: generations

A member cut off from every cluster for an app (§5.8) keeps writing. When it rejoins,
**every event the group wrote before its rejoin is placed before every event it wrote
while cut off**, on every member, in any arrival order. "The group" is every member that
was joined when it wrote. Within the cut-off period, the group's events and the member's
own never interleave. Members cut off at the same time are placed in the order they
rejoin. The invariant rests on one number, and on one Paxos decision per rejoin.

**The generation.** Every event carries `gen`, the first field of its version stamp
(§6.2).

- **Generations are minted only by the group.** Generation *k* exists once the Paxos
  decision `gen/<k>` (§5.9) is made, naming the member that rejoined with it. The
  decided generations are 1, 2, 3 and on, with no gaps: a member only ever proposes
  one above the greatest it knows to be decided, and that one was decided only after
  every lower one.
- A member's current generation is the greatest decided generation it knows, from a
  decision record or from the `gen` of an event it applied. It is persisted in its
  `Replica`. A new group starts at 0.
- A joined member stamps its own events with its current generation.

**While cut off, events are *detached*.**

- A member with no admitted socket for the app writes its events with the provisional
  generation ⊤, which sorts above every number.
- In its own substrate they therefore come after everything it holds. That is simply
  true, because nothing external arrives while it is cut off.
- Detached events stay *unsent* (§6.3).

**Rejoining, in this order:**

1. **Catch up first** (§7.2). Every external event that arrives ranks below ⊤, and so
   before the member's detached events, in its own substrate.
   The member asks by what it holds, its own detached events among it: a peer may
   hold some of them, and what the member may not send yet is not what it lacks.
2. **Take a generation.** Once the catch-up is complete, the member proposes
   `gen/<k>` with itself as the value, for *k* one above the greatest decided
   generation it knows. If `gen/<k>` is already decided for another member, it learns
   that decision, which raises its current generation, and proposes `gen/<k + 1>`. When
   its own proposal is decided, its detached events take `gen = k`.
   - The assignment is persisted as a `Rebase { origin, oseq range, gen }` entry in the
     `Rebase` record (tag 30) of the member's own log, which holds every entry and is
     carried whole by every rewrite (`persistence/rebase.rs`). It is housekeeping, never
     replicated: the member applies it when reading its own records back, at open and
     when it sends or answers a fetch (`read_event`). The records themselves keep the
     header they were written with.
   - At open the walk meets the `Rebase` record after the records it fixes, so it holds
     this member's own detached records back until it has read the whole log, then
     applies them under their fixed generation: nothing reaches the substrate, or any
     index, unfixed. A detached record no entry covers means the member was cut off
     when it stopped, and it reopens cut off still.
   - A member that wrote nothing while cut off has nothing to place, and takes no
     generation.
   - The decision comes through the `MintGeneration` trait
     (`persistence/identity/generations.rs`): the cluster's consensus decides `gen/<k>`
     (`cluster/src/replicate/consensus.rs`) and hands the substrate the decided
     generation (`Conversation::rejoin_at`), and an in-process `LocalGenerations` serves
     a single process and the tests.
   - A record carrying ⊤ is never sent, so one that arrives is refused.
   - **Why this is exact.** An event a joined member wrote before `gen/<k>` was decided
     carries a generation that had been decided by then, which is below *k*. So it
     sorts before the detached events on every member, whether or not this member had
     caught up on it. Within one generation, the rest of the stamp, `(epoch, hlc,
     origin)`, orders events the same way on every member.
3. **Send the detached events**, each carrying its fixed generation in its header. Every
   other member then places them after everything the group wrote during the cut-off.
   Because the generation is inside each event, that happens in any arrival order.
4. **Resume.** The member's current generation is now *k*, and its listener forwards up
   again (§5.8). Every member raises its current generation to *k* when it learns the
   decision or applies a detached event, so the group's later events carry *k* or more.

**A rejoin needs a quorum.** A member that rejoins into a partition without a majority
of `max_members` (§5.9) cannot take a generation. In a group of two the voting
gateway's promise is that other vote, so one member still rejoins while the other is
down. Without a quorum it stays as it was while cut off:
- it keeps serving its own listener locally, and writes more detached events;
- it keeps applying what its catch-up brings, all of which ranks below its ⊤ events;
- the gateways route nothing to it, and it sends nothing it wrote while cut off.

It takes its generation as soon as a quorum is reachable.

**Two members cut off at the same time** rejoin one after the other. The first to have
its generation decided gets *k*, the second *k + 1*, so the second's offline writes
sort after the first's on every member. That is the rejoin order. Neither member's
offline writes count as the group's for the other, because neither was joined when it
wrote them.

**What this means for each kind of record:**

- **Turns** written while cut off are appended after the group's turns of the same
  period (§6.6). In zend, what a user typed while cut off continues the conversation
  after what others added, and nothing is lost.
- **Keyed values** (§6.5) written while cut off win over the group's writes to the same
  key in that period, because they are later. A label renamed offline keeps the new
  name.
- **Tombstones** still dominate. A conversation the group deleted while a member was
  cut off stays deleted, and that member's writes to it die (§6.5). That holds however
  long the member was away: within 30 days the tombstone is still held, and past them
  the member drops what the cluster no longer holds before it offers anything (§7.8).
- **npcd** keeps its characters living while cut off, in a local world (§9.4).
  - **World state is not a detached event at all.** In disconnected mode it is never
    persisted, and on rejoin it is scrapped for the authoritative state.
  - **The characters' turns, beliefs and journals are detached events** like any other.
    They are written under NPC leases this member holds and nobody re-lends while it is
    away (§9.3), so they are appended after the group's records with no other writer to
    meet.

### 6.8 Compaction

Each member compacts its own log (`persistence/maintenance/mod.rs`). Once appended, a
replicated record is an ordinary record.

- **It is dropped by §6.5's rules.** Those rules are deterministic, so what one member
  drops as superseded every member drops. A record loses to a greater stamp, a
  tombstone, or a generation's end.
- **Its identity survives.** `(origin, oseq)` and the version stamp survive every
  rewrite. A record compaction drops has its `oseq` marked *gone* in the applied set, so
  the member can say so when a catch-up asks (§7.2).
- **What was seen is remembered.** The `Replica` vector says what has been seen even
  after the record that carried it is gone.
- **Exceptions** are kept that today's compaction would drop:
  - timeline tombstones, kept resident until they expire (below);
  - every committed turn, whatever its place in the order: two writers' turns at one
    index are both the conversation's turns (§6.6), never one superseding the other;
  - a stream **another origin** wrote whose declaration has not arrived yet. A
    declaration is written before its stream's records, so a decl-less stream this
    member wrote — or one whose records carry no identity — lost its decl and is an
    orphan, dropped as before; but another origin's records can arrive ahead of their
    decl, and dropping them would lose them for good, since they are already applied
    (`StreamRuntime::is_orphan`);
  - records held for a timeline not registered yet (§6.5), for the same reason;
  - a snapshot **retraction** that is a stream's current record. It is a value: dropping
    it would let an older snapshot arriving later become the tail again.
- **A label is carried as the records that hold it.** Each field keeps the greatest
  record that set it (§6.5), so a rewrite writes one `Label` per winning identity,
  holding the fields it won, plus the least record that named the conversation's
  `conv_id`, which is its place in creation order.

**When a tombstone expires.** A tombstone record, 4 KiB with its padding, is compacted
away only when **both** of these hold:

1. **A complete compaction has run since it.** That compaction is the one that removed
   every record of the timeline the member held. The member records which tombstones a
   full `compact()` has finished end to end after (*swept*), in its `Deleted` record
   (`persistence/deleted.rs`, tag 31): one resident record of local housekeeping,
   rewritten whole by every compaction, never replicated, with no identity. It is the
   first of the two conditions, which a compaction can only know from the compaction
   before it.
2. **The tombstone is older than 30 days**, by its `hlc` (§6.2) against this member's
   clock (`--tombstone-retention`, `persistence/tombstone_expiry.rs`).

**An expired tombstone is forgotten.** Its record leaves the log and nothing takes its
place, so a deletion is carried for 30 days and no longer. What makes that safe is the
rule for a member away longer than that window allows (§7.8): no member applies a record
it did not write itself after more than 20 days away without first dropping everything
it did not author and syncing afresh, and past 30 days it also drops what it authored
before it left and the cluster no longer holds. Every member that could still carry a
record a deletion named has, by then, either received the tombstone or dropped the
record.

Members need not agree on the retention for any result: a record a tombstone named is
dead on every member that has it, and a member that rejoins after the tombstone expired
follows §7.8.

### 6.9 Why arrival order does not matter

**The property:** once a member has received a set of events, its substrate is the same
whatever order they arrived in, tombstones removing what they name. That holds because:

1. **Every apply is idempotent and order-independent** (§6.5):
   - keyed values are a max over a total order;
   - sets are unions;
   - tombstones dominate;
   - an early child waits for its parent;
   - a timeline's turns are ordered by stamp, which is the same in any order (§6.6);
   - what a member wrote while cut off carries a generation the group decided at its
     rejoin, above every generation in use before, inside each event, so every member
     places it the same way (§6.7).
2. **Compaction removes nothing the order could have kept.** It drops a record only
   when §6.5 makes it dead in any order. A catch-up records an `oseq` as gone only when
   the answerer's coverage says so (§7.2).

   Tombstone expiry removes a tombstone after 30 days (§6.8). An event arriving later
   could only come from a member away longer than that, and such a member drops what
   it did not author and what the cluster no longer holds before it applies or offers
   anything (§7.8).
3. **Ids cannot collide.**
   - Records are keyed by `(origin, oseq)`.
   - Turn streams and VFS events are indexed by origin.
   - Timeline ids are either content-addressed or carry 20 random bits under a
     millisecond.
   - A copied substrate re-mints its node (§3.7).

**Getting every event there is the rest of the design, and is separate.** The sender
re-sends what no `RECEIPT` covered (§6.3). A member that was away fetches what it lacks
(§7.2). A gap, even one at an origin's tail, is seen through `high_water` and fetched from
the origin (§7.1). A restarted member offers what only it holds (§7.5). None of that has
to deliver in order, because of points 1–3.

The unit tests assert point 1 directly: every permutation of a set of events applies to
the same substrate (§14.1).

---

