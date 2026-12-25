*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 4. The socket

### 4.1 Frames

Each WebSocket binary message is one frame:

```
u8 kind | u8 flags | u32 stream (LE) | body…        (WebSocket supplies the length)
```

| Kind | Body | Lane |
|---|---|---|
| `HELLO` `CHALLENGE` `PROVE` `ADMIT` | §3.3 | control |
| `MEMBERS` | `{ epoch, members: [{node, host, app, build, weight, state, high_water}] }` — sent on every change and every 5 s; `high_water` is each member's own highest `oseq`, so any member can see that an origin has written something it does not hold (§7.1) | control |
| `CAPACITY` | `{ state, power, idle, slots_free, decodes, prefill_backlog, vram_free_mib, cores, load, …, prefill_tok_s, decode_step_next_us, decode_step_wide_us, prefill_tok_s_wide }` every 1 s or on change | control |
| `PING` / `PONG` | 8-byte nonce | control |
| `ROUTES` | the member's dispatch table (§5.2) | control |
| `CLAIM` / `UNCLAIM` | `{ key, epoch }` / `{ key, epoch, through }` — this member serves `key` (a sticky key or a lease), or has let it go through the key's own last state record at `through` (§5.4, §9). Only the holder's node sends either: a gateway relays them and never makes one up | control |
| `PREPARE` / `PROMISE` / `NACK` | `{ key, ballot }` / `{ key, ballot, accepted, from, reply_to }` / `{ key, promised, from, reply_to }` — Paxos phase 1 between members: a proposer asking, each member answering as an acceptor (§5.9). A request's sender is its ballot's node; a reply names its acceptor in `from`, so a quorum counts distinct acceptors however many clusters a reply came through | control |
| `PROPOSE` / `ACCEPTED` | `{ key, ballot, value }` / `{ key, ballot, from, reply_to }` — Paxos phase 2 | control |
| `RELEASE` | `{ key, ballot, through }` — a lease holder handing the lease back (§5.9, §9.6) | control |
| `BUILD_OFFER` / `BUILD_HAVE` | `{ build, artifacts: [{ kind, platform, size, sha256 }] }` — a candidate offering its build, and a member announcing what it runs, keeps or has verified (§3.9); the gateway also sends a member admitted below the floor the floor's `BUILD_OFFER` (§3.5) | control |
| `BUILD_FETCH` / `BUILD_CHUNK` | `{ artifact, offset, from_node, reply_to }` / `{ artifact, offset, reply_to, bytes ≤ 1 MiB }` — resumable artifact transfer from the member `from_node` names, or with `from_node` 0 from a holder the gateway picks; an empty `bytes` says the holder lacks it | control / catch-up |
| `VERDICT` | `{ build, result: pass \| fail \| no_opinion, figures }` — gateway → candidate: this gateway's certification verdict, sent again every 10 s until the group decides (§3.8) | control |
| `PULSE` | `{ world, kind, body }` — a transient world event: never persisted, no `oseq`, no retransmit (§9.1) | ordered, dropped first under pressure |
| `COORD` | the member's coordination state, for the status page: mode, generation, grants, leases, claims, catch-up, outbox, tombstones, clock (§12.1) | control |
| `COMPLETE` | `{ keys }` — member → gateway: keys another member let go that this member now holds complete, sent as each turns complete and whole again on every admission until each is claimed (`cooperative_admission.md` §2.2) | control |
| `PLAN` | `{ epoch, weights: [{node, weight}] }` — gateway → member: the weights the app's characters are lent by (`cooperative_admission.md` §4.4) | control |
| `OPEN` | `{ stream, target }` — open a virtual connection (§5.1) | ordered |
| `DATA` | ≤ 64 KiB of one stream's bytes | ordered |
| `WINDOW` | `{ stream, credit }` | control |
| `FIN` / `RESET` | end or abort one stream | ordered |
| `EVENT` | one substrate record (§6.3), fragmented above 1 MiB | ordered, or catch-up when `flags & CATCHUP` |
| `RECEIPT` | `{ through }` — gateway → member: every frame of this session up to sequence `through` has been taken in (§6.3) | control |
| `ACK` | `{ origin → applied_through }` — what this member has applied, its own origin at its highest `oseq` it may send among them; sent on admission and at most once a second as either changes | control |
| `CATCHUP` | `{ request, reply_to, to?, since: origin → applied_through }` — a member asking what exists after what it holds; `to` names the member to ask, or is absent for the gateway to pick (§7.2, §7.5) | control |
| `HEADERS` | `{ request, reply_to, answerer, origin, from, to, gone, records: [(oseq, type, stream_id, chunk_index, len, digest)] }` — what the answerer holds of one origin's range `from..=to`, a range it covers completely; `gone` lists the `oseq`s in it the answerer knows no longer exist, each one that was an expired tombstone carrying its deleted-set entry (§6.8, §7.2) | catch-up |
| `FETCH` | `{ request, reply_to, from_node, origin, oseqs }` — ask one member for the records themselves | control |
| `EVENT` with `flags & ADDRESSED` | a fetched record, carrying `reply_to` | catch-up |
| `DONE` | `{ request, reply_to }` — the last `HEADERS` of an answer, or the last record of a `FETCH` | catch-up |
| `LOST` | `{ request, reply_to }` — gateway → requester: catch-up or fetch `request` will get no answer, because no member can answer it yet or its answerer left (§7.2) | control |
| `HAVE` | `{ request, reply_to, applied set }` — a restarted member's offer (§7.5) | catch-up |
| `PEER_HELLO`, `ACME_CHALLENGE`, `ACME_ACK`, `ACME_CLEAR`, `ACME_CERT`, `ACME_LEDGER`, `ACME_INVENTORY`, `ACME_ORDERING`, `ACME_DONE`, `ACME_ACCOUNT` | between peer gateways only, never on a member's socket (§13.4) | control |

Bodies are little-endian binary with `u32`-length blobs, in the style of the persistence
codec (`persistence/record/`); a record inside `EVENT` is carried as the record's own
encoded header line and payload, unpadded. The codec lives in the new `cluster` crate (no
CUDA): the gateway never decodes a record — `web` cannot link `candle-conversation`
without becoming a CUDA build — so the record bytes stay opaque to it.

**Frame bodies, exactly** (`cluster/src/frame/`). Primitives: integers little-endian;
`blob` = `u32` length + bytes; `str` = a blob of UTF-8; `list<T>` = `u32` count + items;
`opt<T>` = `u8` 0, or 1 and the value; `bool` = `u8` 0 or 1. Anything else — a short body,
a byte past the end, a `bool` of 2, an unknown kind, a stream id on a kind that takes
none (or none on one that does), a flag a kind does not take (`EVENT` takes two, and
`PROMISE`, `NACK` and `ACCEPTED` the tie-break flag) — is refused, never
misread, and on an admitted socket closes it 4400.

| Kind | Tag | Body |
|---|---|---|
| `HELLO` | 1 | `u16 proto` · `str app` · `u64 node` · `str host` · `u64 card` (the process's card, zero for none; protocol 7, `cooperative_admission.md` §4.2) · `build` · `bool rejected` (the group rejected this build, §3.11) · `opt<model>` · `u32 power` · `list<str> repos` · `u64 now_ms` · `[32] nonce` |
| `CHALLENGE` | 2 | `[32] nonce` · `[32] proof` |
| `PROVE` | 3 | `[32] proof` |
| `ADMIT` | 4 | `u64 session` · `list<member>` · `list<claim>` · `u32 floor_count` · `str floor_hash` · `bool routes_wanted` · `u64 own_applied_through` |
| `MEMBERS` | 10 | `u64 epoch` · `list<member>` |
| `CAPACITY` | 11 | `u8 state` · `u32 power` · `bool idle` · `u32 slots_free` · `u32 decodes` · `u32 prefill_backlog` · `u32 vram_free_mib` · `u16 cores` · `u32 load_milli` · `str os` · `u32 mem_free_mib` · `u32 jobs` · `list<str> toolchains` · `bool low_priority` · `u32 prefill_tok_s` · `u32 decode_step_next_us` (protocol 2) · `u32 decode_step_wide_us` (protocol 3) · `u32 prefill_tok_s_wide` (protocol 4) · `u32 prompt_tokens` · `u32 reply_tokens` · `u32 tokens_per_step_milli` (protocol 5) · `u32 guest_reach` (protocol 6) · `u32 bulk_backlog` (protocol 7) · `bool process_loading` (protocol 8; another tenant of its process still loading, `cooperative_admission.md` §4.4) |
| `PING` / `PONG` | 12 / 13 | `[8] nonce` |
| `ROUTES` | 14 | `blob table` (§5.2's encoding: each route's methods, path, dispatch, mirror and, from protocol 6, `u8 reach`) |
| `CLAIM` | 15 | `blob key` · `epoch` |
| `UNCLAIM` | 16 | `blob key` · `epoch` · `u64 through` (the key's own last state record's `oseq`, or the member's own `oseq` when the app names none for the key, protocol 4) |
| `COORD` | 17 | `blob state` (§12.1's encoding) |
| `COMPLETE` | 18 | `list<blob> keys` — keys let go that the member holds complete (protocol 4; `cooperative_admission.md` §2.2) |
| `PLAN` | 19 | `u64 epoch` · `list<u64 node · u32 weight>` — the weights the app's characters are lent by, gateway to member (protocol 7; `cooperative_admission.md` §4.4) |
| `PREPARE` | 20 | `blob key` · `ballot` |
| `PROMISE` | 21 | `blob key` · `ballot` · `opt<ballot · blob value>` accepted · `u64 from` · `u64 reply_to` |
| `NACK` | 22 | `blob key` · `ballot promised` · `u64 from` · `u64 reply_to` |
| `PROPOSE` | 23 | `blob key` · `ballot` · `blob value` |
| `ACCEPTED` | 24 | `blob key` · `ballot` · `u64 from` · `u64 reply_to` |
| `RELEASE` | 25 | `blob key` · `ballot` · `u64 through` |
| `BUILD_OFFER` / `BUILD_HAVE` | 30 / 31 | `build` · `list<str kind · str platform · u64 size · [32] sha256>` |
| `BUILD_FETCH` | 32 | `[32] artifact` · `u64 offset` · `u64 from_node` · `u64 reply_to` |
| `BUILD_CHUNK` | 33 | `[32] artifact` · `u64 offset` · `u64 reply_to` · `blob bytes` (≤ 1 MiB) |
| `VERDICT` | 34 | `build` · `u8 result` (0 pass, 1 fail, 2 no opinion) · `blob figures` |
| `PULSE` | 40 | `str world` · `str kind` · `blob body` |
| `OPEN` | 50 | `str target` |
| `DATA` | 51 | the bytes, unprefixed, 1 to 64 KiB |
| `WINDOW` | 52 | `u32 credit` (nonzero) |
| `FIN` / `RESET` | 53 / 54 | — |
| `EVENT` | 60 | `u64 origin` · `u64 oseq` · `u32 total` · `u32 offset` · [`u64 reply_to` when `ADDRESSED`] · the fragment's bytes, 1 B to 1 MiB, never past `total` |
| `RECEIPT` | 61 | `u64 through` |
| `ACK` | 62 | `list<u64 origin · u64 applied_through>` |
| `CATCHUP` | 63 | `u64 request` · `u64 reply_to` · `opt<u64> to` · `applied` since |
| `HEADERS` | 64 | `u64 request` · `u64 reply_to` · `u64 answerer` · `u64 origin` · `u64 from` · `u64 to` · `list<u64 oseq · opt<blob> deleted_entry>` gone · `list<record header>`; every `oseq` within `from..=to`. `answerer` is the member that holds the records, whom the requester's `FETCH` names |
| `FETCH` | 65 | `u64 request` · `u64 reply_to` · `u64 from_node` · `u64 origin` · `list<u64> oseqs` |
| `DONE` | 66 | `u64 request` · `u64 reply_to` |
| `HAVE` | 67 | `u64 request` · `u64 reply_to` · `applied` |
| `LOST` | 68 | `u64 request` · `u64 reply_to` |
| `PEER_HELLO` | 70 | `u64 node` · `build` · `[32] session_key` · `[32] oauth_client` |
| `ACME_CHALLENGE` | 71 | `str site` · `str token` · `str answer` · `u64 expires_ms` |
| `ACME_ACK` / `ACME_CLEAR` | 72 / 73 | `str token` |
| `ACME_CERT` | 74 | `str site` · `str chain_pem` · `str key_pem` · `u64 not_after` |
| `ACME_LEDGER` | 75 | `blob ledger` (JSON) |
| `ACME_INVENTORY` | 76 | `list<str site · u64 not_after · [32] digest>` |
| `ACME_ORDERING` / `ACME_DONE` | 77 / 78 | `str site` |
| `ACME_ACCOUNT` | 79 | `blob account` (JSON) |

where `build` = `u32 count · str hash · str local`; `model` = `str arch · [32] weights ·
[32] tokenizer · str rope · str describe`; `member` = `u64 node · str host · str app ·
build · u32 weight · u8 state · u64 high_water`, the state 0 loading, 1 ready,
2 upgrading, 3 fault, 4 draining; `claim` = `blob key · epoch`; `epoch` = `u64 ms ·
u64 node`; `ballot` = `u64 round · u64 node`; a record header = `u64 oseq · u8 type ·
u64 stream_id · u64 chunk_index · u32 len · [16] digest` (45 bytes); and `applied` is
§7.5's packing. `EVENT`'s flags are `CATCHUP` = `0x01` and `ADDRESSED` = `0x02`; a
`PROMISE`, `NACK` or `ACCEPTED` from a gateway voting as the tie-break acceptor carries
`TIEBREAK` = `0x01` (§5.9). The
stream field is chosen by whoever opens the stream: odd ids for the gateway, even for a
member, so the two never pick the same one. A stream's reader returns credit in a
`WINDOW` once 64 KiB of it is consumed.

### 4.2 Interleaving

Every frame is bounded (`DATA` ≤ 64 KiB, an `EVENT` fragment ≤ 1 MiB), so no single
transfer holds the socket: a 63 MB snapshot is 63 fragments, between which every other
stream's frames and every control frame get through. The writer serves three lanes:

1. **control** — always first.
2. **ordered** — one FIFO holding stream frames and live substrate events, in the order
   they were produced. The order matters (§6.4).
3. **catch-up** — only when the ordered lane is empty *and* the socket's unsent bytes
   are below the low-water mark (§7.4).

Per-stream flow control: each virtual connection starts with 1 MiB of credit each way and
is topped up by `WINDOW` as the reader consumes, so a slow browser stalls only its own
stream.

### 4.3 What the gateway relays

| From a member | To |
|---|---|
| `EVENT` (live) | every *other* admitted member of the same app — never back to the sender, never to another app, and not to a member that is upgrading (§3.5) or lagging (§4.4); a member in fault mode still receives them, for the tombstones and the upgrade's decisions (§7.7) |
| anything carrying `reply_to` that answers a request — `HEADERS`, an addressed `EVENT`, `DONE`, `LOST` | **only** the member `reply_to` names, so catch-up traffic reaches the one member that asked for it |
| `CATCHUP` | the member `to` names; without `to`, one other ready member of the app, picked round robin (§7.2) |
| `FETCH` | the member `from_node` names |
| `HAVE` | every other admitted member of the same app (§7.5) |
| `BUILD_OFFER`, `BUILD_HAVE` | every other admitted member of every app, agents included, once per member: a `motherd` build carries the `tokera-agent` an agent takes (§3.9). The gateway keeps who holds what, for admitting members below the floor and for the Builds held list |
| `BUILD_FETCH` | the member `from_node` names; with `from_node` 0, the next member holding the artifact, round robin, never the requester. Its `BUILD_CHUNK`s go only to `reply_to`, on the catch-up lane |
| `PULSE` | every other admitted member of the same app; dropped, never queued, when a member's ordered lane is past half its cap (§4.4) |
| `PREPARE`, `PROPOSE`, `RELEASE` | every other admitted member of the same app, members in fault mode included, since they still vote (§7.7), and upgrading members excluded, since they do not (§3.5); the gateway carries them, and the gateway with the lowest node id also answers a `PREPARE` or `PROPOSE` on the socket it arrived on, as the tie-break acceptor (§5.9) |
| `PROMISE`, `NACK`, `ACCEPTED` | only the member `reply_to` names |
| `OPEN`/`DATA`/`FIN`/`RESET` | the other leg of that virtual connection (§5.1) |
| `CLAIM`, `UNCLAIM` | kept by the gateway for routing, and relayed to every other admitted member of the app (§5.4) |
| `CAPACITY`, `ROUTES`, `ACK`, `COORD` | kept by the gateway for routing and the status page; a candidate's `CAPACITY` turning ready starts its grace (§3.8), and the upgrade view in `COORD` carries the group's verdicts and rollouts the gateway follows (§3.5, §3.11) |

A WebSocket delivers in order, so frames need no sequence field: both ends count the
frames a member sends on a session, 1, 2, 3 and on. The gateway sends `RECEIPT` for the
count it has *relayed* every 100 ms, or every 1 MiB, whichever comes first. A frame
counts as relayed once it sits in every recipient's outbound queue, not merely when it
has been read off the socket. A gateway that dies between reading a frame and queuing
it has therefore not receipted it, and the sender sends it again.

A gateway that dies after queuing a frame but before writing it loses that frame for
its recipients. Each of them recovers it through its own catch-up, on the reconnect the
gateway's death forces (§7.1).

**An `EVENT` larger than one fragment is reassembled by the receiver**, keyed
`(origin, oseq, reply_to)`, from fragments relayed as they arrive. The `reply_to` is
part of the key because a socket carries a live lane and a catch-up lane: one record
can be in flight on both at once — live to every member, and as the answer to a member
catching up — with the two copies' fragments interleaved. Keyed by the record alone,
the answer's first fragment read as a restart of the live copy, and the gateway closed
the sender's socket. Fragments of an event whose relaying socket drops before the last
one are discarded. The sender re-sends the whole event (§6.3).

A copy of the same key that begins again — its first fragment, the same length — while
another is partly held replaces it, and the restart is logged with how much was
dropped: a sender only ever sends a record whole again, never from where it stopped,
so the earlier copy will not be continued. Closing the socket instead cut every request
riding it (WhiteWorld, 97 MiB held of a 113 MiB snapshot). The earlier copy carrying on
after all is an interleave, and still closes it.

A gateway relays only among the members connected to *it*. An event leaves its origin
through one cluster (§6.3), so a member joined to every cluster receives it once, from
that cluster. A member whose socket to that cluster was down misses it and gets it from
its catch-up (§7). Gateways never relay to each other: the members, joined to several
clusters, are what carries a record across them. That rests on **every member joining
every cluster** (`--cluster` for every gateway, §15.1). A member configured with fewer
never sees the others' members in `MEMBERS`, so no `high_water` tells it what they
wrote; their events reach it only through the catch-ups it runs for other reasons.

### 4.4 Gateway queues

Each member has an outbound queue per lane.

- **The ordered lane drops nothing it has queued, and stops taking live events from a
  member that cannot keep up.** When the lane passes 256 MiB unsent, the member becomes
  **lagging**:
  - the gateway queues no further live `EVENT`s for it, and counts what it skips;
  - it is never a catch-up's answerer and takes no request routed round robin: those
    need a member current on every origin;
  - **a conversation may still be placed on it — current enough is a conversation
    dimension, not a member one.** A new conversation has no history to be behind on;
    a released one goes only to members holding its last holder's records through the
    handover (`cooperative_admission.md` §2.2), which a lagging member fails exactly
    while it lacks them. Excluding the member as a whole kept WhiteWorld out of every
    burst that landed after a busy `.5` heavy-decode: its KV and snapshot writes pass
    the cap over a 1 Gbps link in seconds (run 26, 2026-10-20: all 48 of heavy-read's
    placements listed `.5` alone);
  - stream frames already queued are still delivered, so the requests it is serving
    finish rather than fail. Each stream's own flow control bounds them (§4.2).

  The member sees the gap through `high_water` and catches up (§7.1), at its link's
  pace. **Once it has drained the lane it receives live events again and is
  syncing** — the state of a member admitted beside one already serving: sent live
  events throughout, placed conversations as above, routed no other request until its
  `ACK`s cover what the members serving
  have applied of every origin, within 64 records (`SYNC_SLACK`), as the gateway judges
  from those `ACK`s — or, for an origin whose own coverage of itself has a hole, until
  its `COORD` says it holds up to what is served and misses no more of that origin than
  the origin does (`Registry::in_sync`): an `ACK` is gap-free, and a record nobody holds
  pinned WhiteWorld's zend syncing for good on 2026-11-01. Waiting instead for its
  catch-up to reach every origin's `high_water` before sending it live events waits
  for ever while any origin keeps writing — the catch-up trails the writes it is not
  sent — and so it did: WhiteWorld's zend, lagging behind `.5`'s ingest, was routed
  nothing for as long as `.5` ingested (2026-10-18). Closing the socket would instead
  fail every exchange on it (§5.6), for a member that is only slow.
- **The catch-up lane is capped at 1 GiB per member** (`CATCHUP_CAP`, twice the fetch
  window). The requester sets the pace: it
  keeps no more than 512 MiB of fetched records outstanding (`FETCH_WINDOW`, §7.2), so an answer stays
  under the cap. A catch-up moves one window per round trip — the answerer's reads, the
  gateway hop and the spare-capacity gate, about 170 ms on `.5` — so the window is the
  throughput: at 8 MiB it moved ~46 MB/s, and two members whose npcd each wrote faster
  than that kept 34 and 40 GB backlogs of each other's writes (2026-10-17). A frame that would pass the cap anyway is dropped and counted. The
  requester sees the missing records when its `FETCH` ends with `DONE` short of them,
  and fetches them again. **A record larger than the cap counts as the cap**: it is
  fetched alone (§7.2) and crosses an empty lane. The cap bounds the backlog, not
  what crosses it — weighed by its own length, a record over 16 MiB was dropped on
  every try and never arrived (npcd on `.5`, 2026-10-17: 6 of 192 records, 24 of
  21,290 MiB, in ten minutes).
- **A member that stops reporting is silent.** Every member sends `CAPACITY` each second
  (`member::CAPACITY_EVERY`), pausing only while the records it applies fill their budget.
  One that sends none for 15 s (`gateway::CAPACITY_SILENCE`) with its socket still open is
  **silent**: its process is not answering though its transport is. The gateway passes it
  over — round robin, `Best`, a declared route, a catch-up's answer, a canary's share,
  a pinned UI page — while any other member can take the request, and routes it as ever
  from its next `CAPACITY`. When every candidate is silent they are all still served, so
  the judgement never leaves an app answering nothing on its own. A key's holder keeps
  its keys: moving a conversation off a holder that may still be writing it would split
  it. Without this a deadlocked WhiteWorld (2026-11-02) stayed `ready` here for as long
  as it hung, and every request dealt to it — the MCP aggregator's tool listing among
  them — waited out its deadline.

---

