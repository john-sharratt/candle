*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 9. NPC worlds: state, leases and partitions

### 9.1 World state is persisted; transient events are broadcast

**Before this design**, a hosted world's live state was RAM on one machine (`Sim`,
`npcd/src/world/mod.rs`, `npcd/src/sim/mod.rs`): bodies and positions, the lift,
benches, missions and operations. A 500 ms metronome checkpointed three whole-world
CustomObjects — `missions/<world>`, `benches/<world>` and `command-table` — and a
character's place was kept on its `Npc` record (`NpcPayload.at`). Everything else was
lost on restart. A world kept that way is taken in once, from those objects and those
places, and its old objects are tombstoned once it has written its own records
(`npcd/src/world_state/legacy.rs`, §15.1).

**In this design the world is split into two kinds of thing**, and only one of them is
persisted:

| Kind | Examples | Persisted | Travels as |
|---|---|---|---|
| **State**: what the world *is* | each body's place (area and node), the station it holds and the rest of the journey it is on; the lift car's floor, doors and stops, and who is aboard it and waiting for it; everything the world's `Sim` holds — each bench's working set, each mission and operation, each body's pack, each device, each phone thread, each posting, the command table; who holds each NPC lease (§9.3) | **yes**, one keyed record per entity: `world/<wid>/<entity>` | `EVENT`, replicated, caught up and compacted like any record (§6) |
| **Transient**: what the world is *doing* | the arrivals and departures a walk makes; the lift's doors and passings as they happen; a line spoken in a room; a passer-by perceived; the metronome's beat; what the world tells a character that runs elsewhere | **never** | `PULSE`, broadcast to the app's other members with no `oseq`, no retransmit and no catch-up |

**The records** (`npcd/src/world_state/`), named under `world/<wid>/`:

- `body/<body>` for each body: its place, the station it holds, and the journey it is on —
  where to, and the places still ahead. A body walking is written at the end of each leg,
  because a member that runs its character builds the turn it is given there from its own
  copy, and a copy that still had it standing where it set out offered it the rooms it had
  left. What these records and `lift` hold is `World::state` (`npc-map/src/state.rs`),
  which names every field of the world, its bodies, their holds and their walks without a
  `..`: a field added to any of them does not compile until it is declared shared or one
  copy's own.
- `lift`: the car's floor, doors and stops, and who is aboard it and who is waiting on a
  landing for it, each with the floor it is bound for. The riders are the world's state,
  not the authority's: a member that runs a world's characters without running the world
  offers each its turn from its own copy, and a rider that copy does not know is aboard is
  offered the rooms of its landing, walks off, and gives up the ride.
- `sim/<map>/<key>` for each entry of the `Sim`'s entity maps (`SIM_MAPS`: packs, the
  benches' working sets, devices, the field, the ledger's per-body cursors, missions,
  operations, the record's items, phone threads, postings), `sim/tower/clock` and
  `sim/tower/contact` for the two fields that change every beat (`SIM_FACETS`), and
  `sim/meta` for the rest of it.
- `npclease/<nid>` for each character's lease (§9.3).

What a machine keeps of its own is not in them — where its benches' documents live, and
the workflows its mind's operations run on — and a world taking its records in keeps
its own (`Sim::take_in`). A world with no records is as its map seeds it, its command
table open.

**Two pulses** (`npcd/src/authority/{pulse,told}.rs`):

- `events`: the world's events since the last pulse. A member following the world takes
  them into its own log, renumbered onto its clock, and its characters perceive them
  as they would its own (`World::witness`).
- `told`: what the authority hands a character that runs elsewhere — a message off a
  handset, a mission withdrawn, a standing task the table sets. The member running the
  character puts each into its inbox. Like any pulse it is lost if missed; the threads
  and missions it tells of are state, and the next turn reads them.

**The rules that keep the two apart:**

- **Only the world's authority writes state** (§9.2). Each beat it compares the world
  with what it last wrote, and writes the entities that changed, in one commit, at most
  once per entity per beat. The whole world is never re-checkpointed.
- **A transient never changes persisted state.** It is what a state change looks like
  while it happens. A member that misses a `PULSE` misses only that animation, and the
  next state record settles the world.
- **Staleness is a tombstone.** An entity that ceases gets a tombstone on its key: a body
  that leaves the world, a mission closed, a bench put away. Compaction can then drop
  its records, and the tombstone itself expires by §6.8's rule. A world that is removed
  is stopped, and every record under its `world/<wid>/` prefix is tombstoned in one
  commit, stamped above every epoch the world was written under, so no write from
  before it brings an entity back (`Runtime::remove_world`, `npcd/src/authority/beat.rs`).
- **State records are ordinary keyed values** (§6.5). The greatest stamp wins in any
  arrival order. Each carries the world lease's epoch (§9.2), so a former authority can
  never overwrite its successor.

### 9.2 The world lease

Each world has one **authority** at a time: the member holding its world lease. The
authority runs the world engine. That means the metronome and the world's share of the
mission generator (`npcd/src/engine/mission_gen/run.rs`). It applies every act that changes the
world, writes the state records, and broadcasts the transients.

**The world lease is a Paxos lease** (§5.9), with key `world/<wid>`:

- the npcd members are the acceptors and proposers;
- the quorum is a majority of npcd's `max_members`;
- the gateways carry the frames.

**Term.** The `ttl` is 30 s, renewed by the holder every 10 s. The holder treats its
lease as over 2 s before its own count ends. Its count runs from `PREPARE`, so it stops
before any acceptor lets another proposer in.

**What follows from a quorum of members:**

- **A partition's minority holds no world.** A member cut off from the rest cannot
  renew, so its world leases run out and its worlds go to disconnected mode (§9.4). It
  needs nothing but its own clock to know that.
- **The majority side keeps electing.** The proposer rendezvous names (§9.5) takes each
  world once the old term has run out at the acceptors.
- **Losing a gateway decides nothing.** Members joined to the other clusters still reach
  each other, and acceptor state is in their substrates, not in any gateway.

**The lease epoch** `(ms, node)` (§5.4) is set when a member first gains a world: its
clock, or one above every epoch the world's records carry if its clock is behind them.
It is stamped on every state record the authority writes. Paxos decides *who* holds a
world, and the epoch orders what successive holders wrote (§6.5). A daemon with no
cluster takes each world it hosts the same way.

**Gaining a world** (`npcd/src/authority/driver.rs`): the member reloads it from its
records — scrapping whatever its own copy became — sets its epoch, claims the world's
id so the world's routes come to it (§9.6), and from its next beat writes and pulses
the world and lends its cast. **Losing it** — its term run out unrenewed — it stops
writing at once, and runs the world locally if characters of it run there (§9.4).

### 9.3 NPC leases: lent by the world's authority, held where they are lent

**Each character runs on one machine, the holder of its NPC lease.** The holder runs the
character's autonomy loop (`npcd/src/engine/tick/mod.rs`, `character_loop` in
`runtime/turn.rs`) and writes its turns, beliefs and journal. One writer per character's
memory means its records are never contested.

**Every member embodies every character.** Each member hosts every world, and its copy
of each has a body for every character in it; only the minds of the characters it holds
think there (`npcd/src/authority/cast.rs`). The cast replicates as `Npc` records, and
every member reads it again every 2 s for characters made, changed or deleted on another
member, so each world's authority knows every character it lends.

**The world's authority lends NPC leases**, as state records:
`world/<wid>/npclease/<nid> = { holder, expires_ms, next, after }` —
`next` the member rendezvous names now, while the holder still has the character, and
`after` the writes of the member that handed it back, `{ origin, through }`, which its
new holder applies before it wakes the character there.

- It lends them across the npcd members by weighted rendezvous over `npc_id` (§9.5),
  from the start, not only when a cast outgrows one machine. Losing any one member,
  the authority included, removes only that member's share of the cast. A character that
  names a machine to run on is lent there instead while that machine can take it (§9.5).
- Characters lent away from the authority send their world-changing acts to it as
  requests (below). That is the price of the spread, and it is one request per act.
- It renews a lease while the holder is joined, once less than half its 60 s term is
  left. When membership changes and rendezvous names a new holder for a character, the
  lease names it as `next`, and moves only at that character's next turn boundary,
  after its current holder hands it back (`hand_back`, below). A character waiting for
  an engine is between turns.

**A lease is held until it expires *and* its holder reconnects.**

- If the holder drops out, its NPC leases run out, but they are **not lent again** until
  that holder rejoins. A character never runs in two places, so its memory never gains
  two pasts.
- The characters of a partitioned machine are therefore absent from the cluster's world
  while it is away. Their bodies' state stays as last persisted.
- When the holder rejoins, the authority renews its leases or lends them elsewhere.
- For a holder that will never return, an admin can free one with
  `POST /v1/pulse/npcleases/:nid/release`, which writes the release with a greater
  stamp.

**A character away from its world's authority** keeps a *replica* of the world: the
state records and the `PULSE`s, enough to perceive it. **Everything that writes the
world goes to the authority** as a request on the cluster, `POST /v1/world/:wid/op`
(`Owner(world)`), answered only over a cluster socket and only from a member — the
gateway stamps `x-tokera-from-member` on a request a member sends up, and strips it from
everyone else's — and only by the world's authority (`npcd/src/authority/{ops,perform,routes}.rs`):

| Op | What it writes |
|---|---|
| `begin` | a turn's opening: what the character's arrival signed off, the mission compass, what the table it stands at hands it |
| `act` | one act of a turn, as the call line it was made as, with the decision it was made in — where it stood and the company it was offered — so a line called after somebody who walked out is called after them there too |
| `message`, `enter_beside`, `leave`, `place` | a person messaging a character; standing beside it, leaving, and following it as it moves |
| `lodge`, `step`, `cancel` | a mission lodged or carried at once, a step ticked off or added, a mission called off |
| `channel`, `posting` | a person speaking on the world's open channel, or leaving words on something in it |
| `authorize`, `read_through`, `notice` | an authorizer's yes to a mission's critical step; a thread read through with no line said; something a character is told happened to it |
| `reshape`, `amend_device` | an operator's edit to the walkable map; notes or credentials set on a device part |
| `guild`, `mirrored`, `channel_message` | the world's Discord server set or taken away; what somebody wrote in a channel that mirrors a thread |
| `call_opened`, `call_line`, `call_ended` | a voice call's thread opened, a line heard on it, and its end |
| `hand_back`, `release` | a character handed back at its turn boundary, its holder's writes reaching `through`; an admin freeing a lease |

The authority makes each with the same code a member running the world makes it with in
place, and answers with what came of it — an act's line for the feed and for the
character, and whether it moved the character's mission. What changes only the
character's own mind — a reflection, a mood, a journal entry — stays where the character
is. A world that does not answer is told to the character as a refusal, and it tries
again. Leases change only at the authority: a member running the world cut off answers
neither a hand-back nor a release.

### 9.4 Disconnected mode

A member that loses every socket for the app, or whose world lease lapses, switches each
world it has characters in to **disconnected mode** (a world it has none in it only
follows, and stops writing):

- **It runs a local world engine** for that world, seeded from the last state records
  and pulses it holds.
- **Its characters carry on**: the ones whose NPC lease it holds. They walk, talk and
  work with each other in that local world.
- **Nothing about the world is persisted.** State changes stay in RAM, and no state
  record is written. Pulses go nowhere.
- **The characters' own records are persisted**, as detached events (§6.7): their turns,
  beliefs and journals. They are the characters' memories, written under leases this
  member holds, so nobody else writes them.
- **Work on the world is world state, and goes with it.** That means missions,
  operations, and the edits a step makes to its operation's store (§10.3). In
  disconnected mode those edits are kept as an overlay in RAM: no `VfsEvent` is written.
  Drafts written in disconnected mode are scrapped with the local world on reconnect,
  and the operation resumes from its last persisted step.
- **Publishing still works.** git is outside the cluster, so a partition from the
  gateways says nothing about whether `origin` is reachable. An operation finished in
  the local world takes its `publish` step at the merge table as it would anywhere, and
  its verified work reaches the record (§10.3). The push needs an agent the member can
  reach without a gateway, which is its own in-process one (`motherd --agent`, §11.5).
  With none, or with `origin` down, the step waits and is tried again 30 minutes later.
- **What was published stays published.** On reconnect the local world is scrapped as
  below, but git is not. The authoritative world's copy of the operation carries on. If
  it publishes too, git merges the two: identical text is a no-op, and different text is
  a conflict its publisher solves at the bench (§10.3).

**On reconnect:**

1. The member rejoins: catch-up first, then its detached events (§6.7).
2. It **scraps the local world state**.
3. It reloads the world from the authoritative state records.
4. It resumes as a replica, or as the authority if it wins the world's lease (§9.2). Its characters'
   bodies return to where the world remembers them.

It is back for a world once it is joined and caught up, and another member claims the
world (§9.6) — or once it takes the world itself, rendezvous naming it. Until then it
keeps the world it lived in.

**A network partition partitions the characters.** Each side carries on: the cluster in
the authoritative world, and each cut-off machine in a local world holding only its own
characters. Nothing gets corrupted:

- **World state** is persisted only by the world's Paxos-decided authority, and Paxos
  never lets two members hold one world.
- **A character's memory** is written only by its NPC-lease holder, and that lease is
  never lent again while its holder is away.

What a cut-off character lived through stays in its memory as something it experienced,
even though the world forgets the place it happened.

### 9.5 Rendezvous: where characters are lent, and who asks for a world

Rendezvous names where an authority lends a character (§9.3). For key `k` (an
`npc_id`), and the npcd members a member sees across all its clusters (the union of
their `MEMBERS` lists), each with weight `w`:

```
owner(k) = argmax over members m of   -w_m / ln(u(k, m))
           u(k, m) = (SHA-256(k ‖ m.node) as u64 + 1) / 2^64     ∈ (0, 1]
```

**Properties.**

- Every npcd computes the owner itself, with no gateway state. Members joined to the
  same clusters see the same members and agree.
- A member joining or leaving moves only the keys whose winner changed.
- Each member holds a share of the keys proportional to its power.
- `w` is the member's weight in the gateway's last `PLAN`
  (`docs/static_placement.md` §5): its machine's `characters` share while its card
  is free of live conversations, and nothing while it is busy and a free card can
  host. With no plan yet, `w` is the member's `weight` in `MEMBERS`.

**A character may name the machine it is to run on.** `runs_on` on its record is a host
name as a member joins the cluster under it, in any case, set when the character is made
or by an edit (`POST` and `PATCH` of `/v1/npc`) and cleared by null. While a member of
that host is ready and takes leases, the authority lends the character there, before
rendezvous (`npc_lease::preferred`); one that runs elsewhere is asked to move, and moves
at its next turn boundary like any other.

- **It is a preference, not a pin.** While that machine cannot take it, rendezvous names
  where the character runs, and it returns once the machine is ready again. A machine
  that left the group while holding the character keeps it, as §9.3 has it.
- **The plan does not move it.** The plan weighs a member nothing while its card is busy;
  a character that names that member stays, since it would otherwise change machines
  every time somebody held a conversation. Whether the member takes leases at all is
  read from its weight in `MEMBERS`.
- **Where the cast runs** (1 January 2027): Zen and the bots of the game on BlackWorld,
  the rest of the cast on WhiteWorld.

**Who asks for a world.** Not rendezvous: a world nobody holds is asked for by the
ready member admitted at the greatest `weight` in `MEMBERS`, then the lower node
(`npcd/src/authority/world_lease.rs`, `proposer`). It never takes a lease from its
holder, and a held world stays where it is (`docs/static_placement.md` §6).

**A member that takes no lease.** An npcd configured `characters: false`
(`--no-characters`) says `power` 0 in its `HELLO`, so it is listed at weight 0, and
**a member of weight 0 owns no key** — not even alone, with every other member away. A
leaseholder says at least 1, so a weight of 0 never means "not measured yet". The
member that takes none never proposes for a world — unless it hosts worlds, below —
so it is never a world's authority and never keeps a Makers' table, and no character
is lent to it. It refuses on its own
account too, so leases from before it was configured so do not run there: a world
lease it still holds it hands over at once, and a character lease still naming it is
held, and not run. **The authority moves that character itself** as soon as it names
where it goes next (`npc_lease::take_back`): the lease goes to `next` as the holder's
hand-back would send it, waiting for everything the holder wrote — its `high_water` in
`MEMBERS` — and every wait the lease already named. A member that runs nothing has no
turn boundary to wait for, and waiting on its own hand-back waited on its copy of the
world's records showing it the move: on 2026-11-11 BlackWorld, configured so, held six
characters WhiteWorld had asked to move, Zen among them, and handed none back. The
member it is judged by is the one `MEMBERS` lists at weight 0 — never one the plan
weighs 0, which still runs what it holds — and only while it is in the group: one away
keeps its characters until it returns, as any holder does. Everything else is as for any member: it replicates the
substrate, votes, applies the cast as records, and serves the routes the gateway places
by its live power and reach (§5.3) — draws among them. The setting needs a cluster: an
npcd with none is every world's authority, and is refused it.

**A member that hosts worlds without characters.** Configured `host_worlds: true`
(`--host-worlds`) beside `characters: false`, a member still says `power` 0 and is
lent no character, but it may be a world's authority: while no ready member takes
leases — the one that runs characters draining to install a build, or away — it
proposes for each world nobody holds (`world_lease::asker`), and keeps any it gains
as every holder does. The world's characters run on the members that run characters
and reach it as one request each, wherever it is. Without it, with every member that
takes leases away, the worlds wait for one to return: on 2026-11-21 WhiteWorld, the
only member running characters, drained to install a build and both worlds stood
still for five minutes beside a BlackWorld ready the whole time.

### 9.6 Moving a world and routing to it

**A world stays where its lease is** (`docs/static_placement.md` §6): its holder
renews it for as long as it runs, and no change of membership hands it over. It moves
only when its holder lets it go — a member that hosts no worlds hands each world it
holds over — or loses it:

1. The authority finishes the beat, writes every pending state record, and sends
   `RELEASE { key, ballot, through }` to every member (§5.9). `through` is its `oseq`
   after those writes, and each member, as acceptor, discards the accepted lease. It
   lets its claim on the world go, and follows the world from then on.
2. The new proposer — which has not asked while the holder was in the group (§5.9) —
   hears the release (`LeaseEvent::Released`) and waits until it has applied the old
   authority's records through `through`. It then runs a round (§9.2), gains a
   majority's acceptance, reloads the world from the state records, and starts lending
   NPC leases.

An authority that is partitioned away cannot renew, so its lease simply runs out
(§9.2). It switches to disconnected mode itself (§9.4). The proposer among the
remaining members then takes the world in the first round after the acceptors' timers
expire, and keeps it when the old authority returns.

**Routing.** Lease holders announce their leases as `CLAIM`s on every cluster, and
gateways route by them as they route `Sticky` (§5.4):

- a world's live routes go to its authority;
- a character's routes and its interactions go to its NPC-lease holder.

A character whose holder is partitioned away is answered `503`, naming the holder.

---

